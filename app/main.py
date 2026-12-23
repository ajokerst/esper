"""Esper: a Blade Runner style photo enhancer you drive with your voice."""
from __future__ import annotations

import io
import json
import logging
import math
import os
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import commands, detect
from .engine import Engine, Job, Stale
from .models import DEFAULT_MODEL, DEFAULT_STRENGTH, ModelError, Registry
from .voice import Voice

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("esper")

DATA = Path(os.environ.get("ESPER_DATA", "/data"))
PHOTOS = DATA / "photos"
EXPORTS = DATA / "exports"
for d in (PHOTOS, EXPORTS):
    d.mkdir(parents=True, exist_ok=True)
STATIC = Path(__file__).parent / "static"
SAMPLE = Path(__file__).parent / "sample.jpg"
MAX_UPLOAD_MB = int(os.environ.get("ESPER_MAX_UPLOAD_MB", "60"))
MAX_SIDE = int(os.environ.get("ESPER_MAX_SIDE", "8000"))
EXPORT_MAX_MP = float(os.environ.get("ESPER_EXPORT_MAX_MP", "400"))
UPLOAD_MAX_MP = float(os.environ.get("ESPER_UPLOAD_MAX_MP", "300"))   # decoded size, not file size
MAX_BODY = (max(MAX_UPLOAD_MB, 10) + 1) * 1024 * 1024   # biggest request body: a photo or voice clip plus form overhead
KEEP_EXPORTS = 10
HARDCOPY_MAX_SIDE = 8000
AI_MIN_SCALE = 1.3   # below this the screen shows fewer pixels than the photo has
BYTES_PER_PIXEL = {"png": 1.4, "jpeg": 0.35}   # rough size of saved enlargements
Image.MAX_IMAGE_PIXELS = 1_000_000_000

registry = Registry()
engine = Engine(DATA, registry.device.type)
voice = Voice()


def _startup() -> None:
    def _warm_model():
        try:
            desc = registry.get(DEFAULT_MODEL, DEFAULT_STRENGTH)
            # Time one tile so the estimates are real from the first request,
            # and warm up the GPU kernels while we're at it.
            engine.benchmark(Registry.key(DEFAULT_MODEL, DEFAULT_STRENGTH), desc)
        except Exception as exc:
            registry.error = str(exc)
            log.exception("Default model failed to load")
    threading.Thread(target=_warm_model, daemon=True).start()
    if os.environ.get("WHISPER_PRELOAD", "1") == "1":
        def _warm_voice():
            try:
                voice.load()
            except Exception:
                pass
        threading.Thread(target=_warm_voice, daemon=True).start()
    threading.Thread(target=engine.prune, daemon=True).start()
    for old in EXPORTS.glob("*"):   # export links don't survive a restart, so neither do the files
        old.unlink(missing_ok=True)
    if SAMPLE.exists() and not any(_photo_records()):
        try:
            _store(SAMPLE.read_bytes(), "Sample — NASA astronaut portrait.jpg")
        except Exception:
            log.exception("Could not add the sample photo")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _startup()
    yield


app = FastAPI(title="Esper", docs_url=None, redoc_url=None, lifespan=lifespan)


class _Guard:
    """Refuses cross-site writes, and request bodies bigger than any upload we
    accept (before they are spooled to disk)."""

    def __init__(self, inner) -> None:
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS"):
            return await self.inner(scope, receive, send)
        headers = dict(scope["headers"])
        origin = headers.get(b"origin")
        if origin and urlsplit(origin.decode("latin-1")).netloc != headers.get(b"host", b"").decode("latin-1"):
            return await JSONResponse({"detail": "Cross-site request refused"}, 403)(scope, receive, send)
        too_big = f"Uploads up to {MAX_UPLOAD_MB} MB, please"
        length = headers.get(b"content-length", b"")
        if length.isdigit() and int(length) > MAX_BODY:
            return await JSONResponse({"detail": too_big}, 413)(scope, receive, send)
        seen = 0

        async def limited():
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > MAX_BODY:
                raise HTTPException(413, too_big)
            return message

        return await self.inner(scope, limited, send)


app.add_middleware(_Guard)


# ------------------------------------------------------------------ photos
_cache: "OrderedDict[str, Image.Image]" = OrderedDict()
_cache_lock = threading.Lock()


def _valid_id(pid: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{12}", pid or ""):
        raise HTTPException(404, "No such photo")
    return pid


def _meta(pid: str) -> dict:
    p = PHOTOS / f"{_valid_id(pid)}.json"
    if not p.exists():
        raise HTTPException(404, "No such photo")
    return json.loads(p.read_text())


def _image(pid: str) -> Image.Image:
    with _cache_lock:
        if pid in _cache:
            _cache.move_to_end(pid)
            return _cache[pid]
    _meta(pid)
    img = Image.open(PHOTOS / f"{pid}.png")
    img.load()
    with _cache_lock:
        _cache[pid] = img
        while len(_cache) > 4:
            _cache.popitem(last=False)
    return img


def _looks_gray(rgb: np.ndarray) -> bool:
    """A colour file that is gray in practice: in all but 0.1% of its pixels
    the three channels are within a few levels of each other. Counting pixels,
    not averaging, so a small patch of real colour is enough to keep colour."""
    spread = rgb.max(axis=2) - rgb.min(axis=2)
    return int(np.count_nonzero(spread > 6)) <= spread.size // 1000


def _store(raw: bytes, name: str, max_mp: float | None = None) -> dict:
    if max_mp:
        try:
            w, h = Image.open(io.BytesIO(raw)).size   # header only, nothing decoded yet
        except Exception:
            raise HTTPException(400, "That file isn't an image I can read")
        if w * h > max_mp * 1e6:
            raise HTTPException(413, f"Photos up to {max_mp:g} megapixels, please")
    try:
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img)
        exif = img.getexif()
        single_channel = img.mode in ("1", "L", "LA", "I", "I;16", "F")
        img = img.convert("RGB")
    except Exception:
        raise HTTPException(400, "That file isn't an image I can read")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    pid = uuid.uuid4().hex[:12]
    img.save(PHOTOS / f"{pid}.png", compress_level=3)
    if exif:
        exif.pop(0x0112, None)   # orientation: the pixels are already upright
        (PHOTOS / f"{pid}.exif").write_bytes(exif.tobytes())
    thumb = img.copy()
    thumb.thumbnail((320, 320), Image.LANCZOS)
    thumb.save(PHOTOS / f"{pid}.thumb.jpg", quality=82)
    gray = bool(single_channel or _looks_gray(np.asarray(img)))
    meta = {"id": pid, "name": (name or "photo")[:120], "width": img.width,
            "height": img.height, "added": int(time.time()), "gray": gray}
    (PHOTOS / f"{pid}.json").write_text(json.dumps(meta))
    return meta


def _photo_records():
    """The photo description files (<12 hex digits>.json) on disk."""
    return (p for p in PHOTOS.glob("*.json") if re.fullmatch(r"[a-f0-9]{12}", p.stem))


@app.get("/api/photos")
def list_photos() -> list[dict]:
    items = []
    for p in _photo_records():
        try:
            items.append(json.loads(p.read_text()))
        except Exception:
            continue
    return sorted(items, key=lambda m: m.get("added", 0), reverse=True)


@app.post("/api/photos")
async def upload_photo(file: UploadFile = File(...)) -> dict:
    raw = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Photos up to {MAX_UPLOAD_MB} MB, please")
    if not raw:
        raise HTTPException(400, "Empty file")
    return await run_in_threadpool(_store, raw, file.filename or "photo", UPLOAD_MAX_MP)


@app.get("/api/photos/{pid}/image")
def photo_image(pid: str) -> FileResponse:
    _meta(pid)
    return FileResponse(PHOTOS / f"{pid}.png", media_type="image/png",
                        headers={"Cache-Control": "private, max-age=31536000, immutable"})


@app.get("/api/photos/{pid}/thumb")
def photo_thumb(pid: str) -> FileResponse:
    _meta(pid)
    return FileResponse(PHOTOS / f"{pid}.thumb.jpg", media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=31536000, immutable"})


@app.delete("/api/photos/{pid}")
def delete_photo(pid: str) -> dict:
    _meta(pid)
    for p in PHOTOS.glob(f"{pid}.*"):
        p.unlink(missing_ok=True)
    engine.forget_photo(pid)
    for jid in [j for j, info in list(_jobs.items())
                if info["photo_id"] == pid and info["status"] in ("done", "error")]:
        _drop_export(jid)
    with _cache_lock:
        _cache.pop(pid, None)
    return {"deleted": pid}


# ----------------------------------------------------------------- settings
class Settings(BaseModel):
    """How to enhance: which model, its strength, second pass."""
    model: str | None = None
    strength: float | None = Field(default=None, ge=0, le=1)
    double: bool = False


def _job(pid: str, s: Settings, **kw) -> Job:
    meta = _meta(pid)
    try:
        model_id, strength = registry.normalise(s.model, s.strength)
        desc = registry.get(model_id, strength)
    except ModelError as exc:
        raise HTTPException(400, str(exc))
    model_key = Registry.key(model_id, strength)
    if meta.get("ai_baked") and not s.double:
        # A mirror view is already AI-enhanced. Without 2ND PASS it gets no
        # further AI.
        desc, model_key = registry.identity(), "baked"
    key = model_key
    gray = bool(meta.get("gray", False))
    if gray:
        key += "-gray"
    return Job(pid=pid, src=_image(pid), model=desc, key=key, model_key=model_key,
               gray=gray, **kw)


def _describe(s: Settings, scale: float | None = None) -> dict:
    """Provenance: exactly which model and settings produced an image."""
    model_id, strength = registry.normalise(s.model, s.strength)
    d = {"app": "Esper", "model": model_id, "strength": strength, "second_pass": s.double}
    if scale is not None:
        d["scale"] = scale
    return d


@app.get("/api/models")
def list_models() -> dict:
    return {"models": registry.list(),
            "default": {"model": DEFAULT_MODEL, "strength": DEFAULT_STRENGTH}}


# ------------------------------------------------------------------ view
_latest: dict[str, int] = {}
_latest_lock = threading.Lock()


class ViewRequest(Settings):
    photo_id: str
    x: float
    y: float
    w: float = Field(gt=0)
    h: float = Field(gt=0)
    target_w: int = Field(default=1200, ge=16, le=HARDCOPY_MAX_SIDE)
    native: bool = False            # full enhanced resolution (hard copy)
    format: Literal["jpeg", "png"] = "jpeg"
    client: str | None = Field(default=None, max_length=64)
    seq: int = 0


def _plan_view(req: ViewRequest, **kw):
    """Which level and pixels a view needs. Shared by /view and /estimate."""
    pid = _valid_id(req.photo_id)
    _meta(pid)
    job = _job(pid, req, **kw)
    s = job.scale
    W, H = job.src.size
    x0, y0 = max(0.0, req.x), max(0.0, req.y)
    x1, y1 = min(float(W), req.x + req.w), min(float(H), req.y + req.h)
    if x1 - x0 < 0.5 or y1 - y0 < 0.5:
        raise HTTPException(400, "Region is outside the photo")
    w = x1 - x0
    baked = bool(_meta(pid).get("ai_baked"))
    if req.native:
        level = 2 if req.double and not baked else 1
        target_w = round(w * s ** level)
    else:
        target_w = req.target_w
        need = target_w / w
        level = 2 if req.double and not baked and need > s * 1.25 else 1
        if need < AI_MIN_SCALE:
            level = 0
    if s == 1:
        level = 0                       # already-enhanced photo, nothing to add
    target_w = min(target_w, HARDCOPY_MAX_SIDE)
    target_h = max(1, round(target_w * (y1 - y0) / w))
    f = s ** level
    fbox = (x0 * f, y0 * f, x1 * f, y1 * f)
    ibox = (math.floor(fbox[0]), math.floor(fbox[1]), math.ceil(fbox[2]), math.ceil(fbox[3]))
    return job, level, fbox, ibox, (target_w, target_h), (x0, y0, x1, y1)


def _render(req: ViewRequest) -> tuple[bytes, dict]:
    def check() -> None:
        if req.client:
            with _latest_lock:
                if _latest.get(req.client, 0) > req.seq:
                    raise Stale()

    job, level, fbox, ibox, (tw, th), src_box = _plan_view(req, check=check)
    t0 = time.perf_counter()
    region = engine.region(job, level, ibox)
    out = region.resize((tw, th), Image.LANCZOS,
                        box=(fbox[0] - ibox[0], fbox[1] - ibox[1], fbox[2] - ibox[0], fbox[3] - ibox[1]))
    buf = io.BytesIO()
    if req.format == "png":
        _save(out, buf, "png", {**_describe(req), "level": level,
                                "region": [round(v, 2) for v in src_box]}, compress_level=3)
    else:
        out.save(buf, format="JPEG", quality=92)
    native = tw / (fbox[2] - fbox[0])
    info = {"level": level, "scale": job.scale, "tiles": job.computed,
            "ms": int((time.perf_counter() - t0) * 1000), "width": tw, "height": th,
            "native": round(native, 3)}
    return buf.getvalue(), info


@app.post("/api/view")
async def view(req: ViewRequest) -> Response:
    if req.client:
        with _latest_lock:
            _latest[req.client] = max(_latest.get(req.client, 0), req.seq)
    try:
        data, info = await run_in_threadpool(_render, req)
    except Stale:
        return JSONResponse({"stale": True}, status_code=409)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if info["tiles"]:
        log.info("view %s level %d: %d new tile(s) in %d ms", req.photo_id, info["level"],
                 info["tiles"], info["ms"])
    return Response(data, media_type=f"image/{req.format}", headers={
        "Cache-Control": "no-store", "X-Esper": json.dumps(info),
        "Access-Control-Expose-Headers": "X-Esper"})


# ------------------------------------------------------------------ export
class ExportRequest(Settings):
    photo_id: str
    scale: Literal[1, 2, 3, 4, 8, 16] = 4
    format: Literal["png", "jpeg"] = "png"


def _plan_export(req: ExportRequest) -> dict:
    meta = _meta(_valid_id(req.photo_id))
    try:
        model_id, strength = registry.normalise(req.model, req.strength)
        scale = registry.get(model_id, strength).scale
    except ModelError as exc:
        raise HTTPException(400, str(exc))
    if meta.get("ai_baked"):
        # Mirror view: already AI-enhanced. Plain resize up to 4x, or a real
        # second AI pass when 2ND PASS is on.
        eff = scale if req.double else 1
        if req.scale > 4 * eff:
            raise HTTPException(400, f"Mirror views go up to {4 * eff}× here" +
                                ("" if req.double else "; switch on 2ND PASS for more"))
        level, scale = 1, eff
        work_mp = meta["width"] * meta["height"] * eff ** 2 / 1e6
    else:
        if req.scale > scale and not req.double:
            raise HTTPException(400, f"{req.scale}× needs the second AI pass switched on")
        if req.scale > scale * scale:
            raise HTTPException(400, f"This model tops out at {scale * scale}× with two passes")
        level = 1 if req.scale <= scale else 2
        work_mp = meta["width"] * meta["height"] * (scale ** level) ** 2 / 1e6
    if work_mp > EXPORT_MAX_MP:
        raise HTTPException(413, f"That would be {work_mp:,.0f} megapixels to build; the limit is "
                                 f"{EXPORT_MAX_MP:,.0f}. Try a smaller scale or save a hard copy "
                                 "of just the part you need.")
    out_w, out_h = round(meta["width"] * req.scale), round(meta["height"] * req.scale)
    return {"meta": meta, "model_id": model_id, "strength": strength, "level": level, "scale": scale,
            "work_mp": work_mp, "out": (out_w, out_h)}


def _export_estimate(req: ExportRequest, plan: dict, job: Job) -> dict:
    W, H = engine.dims(job.src.size, job.scale, plan["level"])
    est = engine.estimate(job, plan["level"], (0, 0, W, H))
    out_mp = plan["out"][0] * plan["out"][1] / 1e6
    finish = plan["work_mp"] * engine.speed.save_rate("assemble") + out_mp * engine.speed.save_rate(req.format)
    if plan["out"] != (W, H):
        finish += plan["work_mp"] * engine.speed.save_rate("resize")
    return {**est, "finish_seconds": round(finish, 1), "seconds": round(est["seconds"] + finish, 1),
            "width": plan["out"][0], "height": plan["out"][1],
            "megabytes": round(out_mp * BYTES_PER_PIXEL[req.format], 1)}


_jobs: dict[str, dict] = {}


def _drop_export(jid: str) -> None:
    info = _jobs.pop(jid, None)
    if info and info.get("path"):
        Path(info["path"]).unlink(missing_ok=True)


def _prune_exports() -> None:
    """Keep the newest finished exports so the data volume can't fill up."""
    finished = [j for j, info in list(_jobs.items()) if info["status"] in ("done", "error")]
    for jid in finished[:-KEEP_EXPORTS]:
        _drop_export(jid)


def _run_export(jid: str, req: ExportRequest) -> None:
    info = _jobs[jid]
    started = time.perf_counter()
    times: list[float] = []

    def progress():
        times.append(time.perf_counter())
        info["done"] += 1
        # Live estimate: this job's own measured pace for the rest of the tiles.
        if len(times) >= 2:
            per = (times[-1] - times[0]) / (len(times) - 1)
        else:
            per = (times[-1] - started)
        left = max(0, info["total"] - info["done"])
        info["eta"] = round(left * per + info.get("finish_seconds", 0), 1)
        info["elapsed"] = round(time.perf_counter() - started, 1)

    try:
        info["status"] = "running"
        plan = _plan_export(req)
        job = _job(req.photo_id, req, progress=progress)
        est = _export_estimate(req, plan, job)
        info.update(total=max(1, est["tiles"]), eta=est["seconds"], finish_seconds=est["finish_seconds"])
        W, H = engine.dims(job.src.size, job.scale, plan["level"])
        t0 = time.perf_counter()
        full = engine.region(job, plan["level"], (0, 0, W, H))
        info["status"] = "finishing"
        info["eta"] = est["finish_seconds"]
        if full.size != plan["out"]:
            full = engine.outscale(full, plan["out"])          # official --outscale (LANCZOS4)
        path = EXPORTS / f"{jid}.{'png' if req.format == 'png' else 'jpg'}"
        kwargs = {}
        exif = PHOTOS / f"{req.photo_id}.exif"
        if exif.exists():
            kwargs["exif"] = exif.read_bytes()
        prov = {**_describe(req, req.scale), "source": plan["meta"]["name"]}
        if plan["meta"].get("mirror"):
            prov["mirror_view"] = plan["meta"]["mirror"]
        t1 = time.perf_counter()
        if req.format == "png":
            _save(full, path, "png", prov, compress_level=6, **kwargs)
        else:
            _save(full, path, "jpeg", prov, quality=95, subsampling=0, **kwargs)
        out_mp = full.width * full.height / 1e6
        engine.speed.record_save(req.format, time.perf_counter() - t1, out_mp)
        info.update(status="done", done=info["total"], path=str(path), width=full.width, height=full.height,
                    bytes=path.stat().st_size, eta=0, elapsed=round(time.perf_counter() - started, 1))
        log.info("export %s done: %dx%d in %.1fs (tiles %.1fs)", jid, full.width, full.height,
                 time.perf_counter() - started, t1 - t0)
    except HTTPException as exc:
        info.update(status="error", error=exc.detail)
    except Exception as exc:
        log.exception("export %s failed", jid)
        info.update(status="error", error=f"{type(exc).__name__}: {exc}")


@app.post("/api/export")
def start_export(req: ExportRequest) -> dict:
    plan = _plan_export(req)
    _prune_exports()
    jid = uuid.uuid4().hex[:12]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(plan["meta"]["name"]).stem).strip("-.")[:60] or "photo"
    name = f"{stem}_esper_{req.scale}x_{Registry.key(plan['model_id'], plan['strength'])}"
    _jobs[jid] = {"id": jid, "status": "queued", "done": 0, "total": 0, "photo_id": req.photo_id,
                  "name": name + (".png" if req.format == "png" else ".jpg"), "error": None,
                  "eta": None, "elapsed": 0}
    threading.Thread(target=_run_export, args=(jid, req), daemon=True).start()
    return _public(_jobs[jid])


def _public(info: dict) -> dict:
    return {k: v for k, v in info.items() if k != "path"}


@app.get("/api/export/{jid}")
def export_status(jid: str) -> dict:
    if jid not in _jobs:
        raise HTTPException(404, "No such export")
    return _public(_jobs[jid])


@app.get("/api/export/{jid}/file")
def export_file(jid: str) -> FileResponse:
    info = _jobs.get(jid)
    if not info or info.get("status") != "done":
        raise HTTPException(404, "Export isn't ready")
    return FileResponse(info["path"], filename=info["name"],
                        media_type="image/png" if info["name"].endswith(".png") else "image/jpeg")


# ------------------------------------------------------------------ find face
@app.post("/api/faces/find")
def find_faces(req: ViewRequest) -> dict:
    """Where the faces are in (and just around) what the screen shows, nearest
    the middle of the screen first. Boxes are in the photo's own pixels."""
    pid = _valid_id(req.photo_id)
    _meta(pid)
    src = _image(pid)
    W, H = src.size
    cx, cy = req.x + req.w / 2, req.y + req.h / 2
    # A little wider than the screen: the detector needs some surroundings.
    half_w, half_h = req.w * 0.75, req.h * 0.75
    x0, y0 = max(0, math.floor(cx - half_w)), max(0, math.floor(cy - half_h))
    x1, y1 = min(W, math.ceil(cx + half_w)), min(H, math.ceil(cy + half_h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise HTTPException(400, "Zoom out a little and try again")
    boxes = detect.find_faces(np.asarray(src.crop((x0, y0, x1, y1))))
    boxes = [(a + x0, b + y0, c + x0, d + y0) for a, b, c, d in boxes]
    boxes.sort(key=lambda b: math.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy))
    return {"found": len(boxes), "faces": [{"box": [round(v, 1) for v in b]} for b in boxes]}


# ------------------------------------------------------------------ mirror
class MirrorRequest(ViewRequest):
    fov: float = Field(default=70, ge=20, le=160)    # view angle of the flattened view
    flip: bool = False                               # True: as seen from the mirror, not in it
    circle: list[float] | None = Field(default=None, min_length=3, max_length=3)   # cx, cy, r (skip detection)
    replace: str | None = None                       # mirror view to replace (re-run with new angle)


MIRROR_MAX_SIDE = 4000


def _mirror(req: MirrorRequest) -> dict:
    """Look through a convex mirror: find it near the crosshair, AI-enhance it
    in the photo's own pixels, then trace it flat (in that order: measured
    closer to the truth than flattening first, for every model)."""
    import cv2
    from .mirror import find_mirror, native_size, unwarp
    pid = _valid_id(req.photo_id)
    meta = _meta(pid)
    if meta.get("mirror"):                     # re-running from a mirror view: go back to its photo
        parent = meta["mirror"]["from"]
        if req.circle is None:
            req.circle = meta["mirror"]["circle"]
        pid = _valid_id(parent)
        meta = _meta(pid)
    src = _image(pid)
    rgb = np.asarray(src)
    W, H = src.size
    guessed = False
    if req.circle:
        cx, cy, r = (float(v) for v in req.circle[:3])
    else:
        # Search the visible area (a little wider) for a round mirror,
        # preferring the one nearest the crosshair.
        vx, vy = req.x + req.w / 2, req.y + req.h / 2
        half = max(req.w, req.h) * 0.75
        x0, y0 = max(0, int(vx - half)), max(0, int(vy - half))
        x1, y1 = min(W, int(vx + half) + 1), min(H, int(vy + half) + 1)
        if x1 - x0 < 12 or y1 - y0 < 12:
            raise HTTPException(400, "Zoom out a little so the whole mirror is on screen")
        gray = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY)
        found = find_mirror(gray, hint=(vx - x0, vy - y0), min_r=max(5, min(x1 - x0, y1 - y0) * 0.05),
                            max_r=min(x1 - x0, y1 - y0) * 0.5)
        if found:
            cx, cy, r = found[0] + x0, found[1] + y0, found[2]
        else:
            # Nothing round found: assume the mirror fills the middle of the screen.
            cx, cy, r = vx, vy, min(req.w, req.h) * 0.45
            guessed = True
    if r < 4:
        raise HTTPException(400, "That mirror is too small to work with")

    # 1. AI-enhance the mirror where it sits in the photo (cached tiles).
    plain = Settings(**{**req.model_dump(include=set(Settings.model_fields)), "double": False})
    job = _job(pid, plain)
    s = job.scale
    m = int(math.ceil(r)) + 6
    bx0, by0 = max(0, int(cx) - m), max(0, int(cy) - m)
    bx1, by1 = min(W, int(cx) + m + 1), min(H, int(cy) + m + 1)
    enhanced = np.asarray(engine.region(job, 1, (bx0 * s, by0 * s, bx1 * s, by1 * s)))
    # 2. Trace it flat. Photo pixel p sits at (p + 0.5) * s - 0.5 in the enhanced crop.
    ecx, ecy = (cx - bx0 + 0.5) * s - 0.5, (cy - by0 + 0.5) * s - 0.5
    n = min(MIRROR_MAX_SIDE, native_size(r, req.fov) * s)
    flat = unwarp(enhanced, ecx, ecy, r * s, n, req.fov, req.flip, fill=(12, 12, 12))
    buf = io.BytesIO()
    Image.fromarray(flat).save(buf, "PNG")
    name = f"Mirror view {req.fov:.0f}°{' (true orientation)' if req.flip else ''} — {meta['name']}"
    new = _store(buf.getvalue(), name)
    new.update(gray=bool(meta.get("gray", False)),
               ai_baked={"model": job.model_key, "scale": s},
               mirror={"from": pid, "circle": [round(cx, 2), round(cy, 2), round(r, 2)],
                       "fov": req.fov, "flip": req.flip, "guessed": guessed})
    (PHOTOS / f"{new['id']}.json").write_text(json.dumps(new))
    if req.replace:
        try:
            old = _meta(_valid_id(req.replace))
            if old.get("mirror"):
                delete_photo(req.replace)
        except HTTPException:
            pass
    log.info("mirror view %s from %s: circle (%.1f, %.1f, r %.1f)%s, %d px, %s", new["id"], pid, cx, cy, r,
             " guessed" if guessed else "", n, job.model_key)
    return {"photo": new, "circle": [cx, cy, r], "guessed": guessed, "from": pid}


@app.post("/api/mirror")
async def mirror_view(req: MirrorRequest) -> dict:
    return await run_in_threadpool(_mirror, req)


# ---------------------------------------------------------------- estimates
class EstimateRequest(BaseModel):
    kind: Literal["view", "export"]
    view: ViewRequest | None = None
    export: ExportRequest | None = None


def _estimate(req: EstimateRequest) -> dict:
    if req.kind == "view":
        if req.view is None:
            raise HTTPException(400, "view settings missing")
        job, level, _, ibox, size, _ = _plan_view(req.view)
        if level == 0:
            return {"tiles": 0, "seconds": 0, "measured": True, "level": 0}
        return {**engine.estimate(job, level, ibox), "level": level, "width": size[0], "height": size[1]}
    if req.export is None:
        raise HTTPException(400, "export settings missing")
    plan = _plan_export(req.export)
    job = _job(req.export.photo_id, req.export)
    return {**_export_estimate(req.export, plan, job), "level": plan["level"]}


@app.post("/api/estimate")
async def estimate(req: EstimateRequest) -> dict:
    return await run_in_threadpool(_estimate, req)


# ---------------------------------------------------------------- saving
def _save(img: Image.Image, dest, fmt: str, provenance: dict, **kwargs) -> None:
    """Save with the settings that produced it written into the file."""
    text = json.dumps(provenance)
    if fmt == "png":
        from PIL.PngImagePlugin import PngInfo
        meta = PngInfo()
        meta.add_text("esper", text)
        meta.add_text("Software", "Esper (Real-ESRGAN)")
        img.save(dest, format="PNG", pnginfo=meta, **kwargs)
    else:
        img.save(dest, format="JPEG", comment=f"esper {text}".encode(), **kwargs)


# ---------------------------------------------------------------- commands
class CommandRequest(BaseModel):
    text: str = Field(max_length=500)


@app.post("/api/command")
def command(req: CommandRequest) -> dict:
    return {"text": req.text, "actions": commands.parse(req.text)}


@app.post("/api/voice")
async def voice_command(audio: UploadFile = File(...)) -> dict:
    raw = await audio.read(10 * 1024 * 1024 + 1)
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(413, "Voice clip too long")
    if len(raw) < 200:
        return {"text": "", "actions": [], "ms": 0}
    ctype = audio.content_type or ""
    suffix = ".ogg" if "ogg" in ctype else ".mp4" if "mp4" in ctype else ".wav" \
        if "wav" in ctype else ".webm"
    try:
        text, ms = await run_in_threadpool(voice.transcribe, raw, suffix)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    return {"text": text, "actions": commands.parse(text), "ms": ms}


@app.get("/api/status")
def status() -> dict:
    total, used, free = shutil.disk_usage(DATA)
    gpu = {}
    if registry.device.type == "cuda":
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            gpu = {"vram_free_gb": round(free_b / 1e9, 1), "vram_total_gb": round(total_b / 1e9, 1)}
        except Exception:
            pass
    rates = {k: round(v, 3) for k, v in engine.speed.data.get("model", {}).items()}
    return {"enhancer": {**registry.status(), **gpu, "loaded": bool(registry._loaded), "speeds": rates},
            "voice": voice.status(), "disk_free_gb": round(free / 1e9, 1)}


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
