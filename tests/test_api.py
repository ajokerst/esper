"""API tests. Needs the model weights; point ESPER_MODELS at them, e.g.
ESPER_MODELS=/path/to/weights pytest tests"""
import io
import json
import os
import tempfile
import time

os.environ.setdefault("ESPER_DATA", tempfile.mkdtemp())
os.environ.setdefault("WHISPER_PRELOAD", "0")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app import main  # noqa: E402

HAVE_MODELS = (main.registry.list()[0]["available"])
needs_models = pytest.mark.skipif(not HAVE_MODELS, reason="model weights not available")


def client():
    return TestClient(main.app)


def png(w=96, h=64):
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = ((x * 7) % 256, (y * 11) % 256, ((x + y) * 5) % 256)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def upload(c, w=96, h=64):
    return c.post("/api/photos", files={"file": ("a.png", png(w, h), "image/png")}).json()


def info(r):
    return json.loads(r.headers["X-Esper"])


def test_upload_list_delete():
    c = client()
    meta = upload(c)
    assert meta["width"] == 96 and meta["height"] == 64
    assert any(p["id"] == meta["id"] for p in c.get("/api/photos").json())
    assert c.get(f"/api/photos/{meta['id']}/image").status_code == 200
    assert c.delete(f"/api/photos/{meta['id']}").status_code == 200
    assert c.get(f"/api/photos/{meta['id']}/image").status_code == 404


def test_rejects_bad_input():
    c = client()
    assert c.post("/api/photos", files={"file": ("x.png", b"not an image", "image/png")}).status_code == 400
    assert c.get("/api/photos/zzz/image").status_code == 404
    meta = upload(c)
    r = c.post("/api/view", json={"photo_id": meta["id"], "x": 0, "y": 0, "w": 10, "h": 10, "model": "nope"})
    assert r.status_code == 400


@needs_models
def test_view_levels_and_cache():
    c = client()
    meta = upload(c)
    base = {"photo_id": meta["id"], "x": 0, "y": 0, "w": 96, "h": 64}
    # Zoomed out: no AI needed, served from the original.
    r = c.post("/api/view", json={**base, "target_w": 80})
    assert r.status_code == 200 and info(r)["level"] == 0
    # Zoomed in: one AI pass, tiles computed once then cached.
    r = c.post("/api/view", json={**base, "x": 10, "y": 10, "w": 40, "h": 20, "target_w": 160})
    i = info(r)
    assert i["level"] == 1 and i["tiles"] >= 1
    assert Image.open(io.BytesIO(r.content)).size == (160, 80)
    r = c.post("/api/view", json={**base, "x": 10, "y": 10, "w": 40, "h": 20, "target_w": 160})
    assert info(r)["tiles"] == 0
    # Native hard copy: real enhanced pixels at 4x, with provenance inside.
    r = c.post("/api/view", json={**base, "x": 10, "y": 10, "w": 40, "h": 20, "native": True, "format": "png"})
    img = Image.open(io.BytesIO(r.content))
    assert img.size == (160, 80)
    prov = json.loads(img.text["esper"])
    assert prov["model"] == "general" and prov["level"] == 1


@needs_models
def test_stale_requests_are_dropped():
    c = client()
    meta = upload(c, 300, 200)
    body = {"photo_id": meta["id"], "x": 0, "y": 0, "w": 300, "h": 200, "target_w": 1200,
            "client": "t1", "model": "esrnet"}
    assert c.post("/api/view", json={**body, "seq": 5, "w": 10, "h": 10, "target_w": 40}).status_code == 200
    r = c.post("/api/view", json={**body, "seq": 3})
    assert r.status_code == 409


@needs_models
def test_export_job_and_rules():
    c = client()
    meta = upload(c)
    r = c.post("/api/export", json={"photo_id": meta["id"], "scale": 16})
    assert r.status_code == 400 and "second AI pass" in r.json()["detail"]
    job = c.post("/api/export", json={"photo_id": meta["id"], "scale": 2, "format": "png"}).json()
    for _ in range(300):
        st = c.get(f"/api/export/{job['id']}").json()
        if st["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert st["status"] == "done", st
    f = c.get(f"/api/export/{job['id']}/file")
    img = Image.open(io.BytesIO(f.content))
    assert img.size == (192, 128)
    assert json.loads(img.text["esper"])["scale"] == 2


def test_voice_uses_parser(monkeypatch):
    monkeypatch.setattr(main.voice, "transcribe", lambda raw, suffix: ("Track 45 right.", 12))
    r = client().post("/api/voice", files={"audio": ("clip.wav", b"RIFF" + b"\0" * 400, "audio/wav")})
    d = r.json()
    assert d["text"] == "Track 45 right."
    assert d["actions"] == [{"action": "track", "dx": 1, "dy": 0, "amount": 45.0}]


def test_voice_unavailable_is_reported(monkeypatch):
    def boom(raw, suffix):
        raise RuntimeError("Speech recognition unavailable: no model")
    monkeypatch.setattr(main.voice, "transcribe", boom)
    r = client().post("/api/voice", files={"audio": ("clip.wav", b"RIFF" + b"\0" * 400, "audio/wav")})
    assert r.status_code == 503 and "unavailable" in r.json()["error"]


@needs_models
def test_same_tile_built_once_under_concurrency():
    import threading
    from app.engine import Job
    c = client()
    meta = upload(c)
    jobs = [main._job(meta["id"], main.Settings(model="general")) for _ in range(4)]
    errors = []

    def go(job):
        try:
            main.engine.region(job, 1, (0, 0, 96 * 4, 64 * 4))
        except Exception as exc:  # pragma: no cover - the test asserts none happen
            errors.append(exc)
    threads = [threading.Thread(target=go, args=(j,)) for j in jobs]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert sum(j.computed for j in jobs) == 1   # one tile, built exactly once


@needs_models
def test_estimates_view_and_export():
    c = client()
    meta = upload(c, 300, 200)
    view = {"photo_id": meta["id"], "x": 0, "y": 0, "w": 100, "h": 60, "target_w": 400}
    e = c.post("/api/estimate", json={"kind": "view", "view": view}).json()
    assert e["level"] == 1 and e["tiles"] >= 1 and e["seconds"] > 0
    c.post("/api/view", json=view)
    e2 = c.post("/api/estimate", json={"kind": "view", "view": view}).json()
    assert e2["tiles"] == 0 and e2["seconds"] == 0          # already cached
    ex = c.post("/api/estimate", json={"kind": "export", "export": {"photo_id": meta["id"], "scale": 2}}).json()
    assert ex["width"] == 600 and ex["height"] == 400 and ex["seconds"] > 0 and ex["megabytes"] > 0
    bad = c.post("/api/estimate", json={"kind": "export", "export": {"photo_id": meta["id"], "scale": 16}})
    assert bad.status_code == 400


@needs_models
def test_export_reports_eta():
    c = client()
    meta = upload(c, 64, 48)
    job = c.post("/api/export", json={"photo_id": meta["id"], "scale": 4}).json()
    seen_eta = False
    for _ in range(300):
        st = c.get(f"/api/export/{job['id']}").json()
        seen_eta |= st.get("eta") is not None
        if st["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert st["status"] == "done" and seen_eta and st["elapsed"] >= 0


@needs_models
def test_grayscale_photo_stays_gray():
    c = client()
    img = Image.new("L", (80, 60))
    img.putdata([(x * 3 + y * 2) % 256 for y in range(60) for x in range(80)])
    buf = io.BytesIO()
    img.save(buf, "PNG")
    meta = c.post("/api/photos", files={"file": ("g.png", buf.getvalue(), "image/png")}).json()
    assert meta["gray"] is True
    r = c.post("/api/view", json={"photo_id": meta["id"], "x": 0, "y": 0, "w": 40, "h": 30,
                                  "native": True, "format": "png"})
    arr = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")).astype(int)
    assert (arr[..., 0] == arr[..., 1]).all() and (arr[..., 1] == arr[..., 2]).all()


@needs_models
def test_outscale_is_official_lanczos4():
    import cv2
    a = (np.random.default_rng(0).random((40, 50, 3)) * 255).astype(np.uint8)
    mine = np.asarray(main.engine.outscale(Image.fromarray(a), (100, 80)))
    assert (mine == cv2.resize(a, (100, 80), interpolation=cv2.INTER_LANCZOS4)).all()


def test_find_face_on_sample():
    c = client()
    meta = c.post("/api/photos", files={"file": ("s.jpg", main.SAMPLE.read_bytes(), "image/jpeg")}).json()
    full = {"photo_id": meta["id"], "x": 0, "y": 0, "w": meta["width"], "h": meta["height"]}
    d = c.post("/api/faces/find", json=full).json()
    assert d["found"] == len(d["faces"]) >= 1
    x0, y0, x1, y1 = d["faces"][0]["box"]       # the astronaut's face, upper middle of the portrait
    assert 0.3 < (x0 + x1) / 2 / meta["width"] < 0.6 and 0.1 < (y0 + y1) / 2 / meta["height"] < 0.45
    assert x1 - x0 < meta["width"] / 2
    # zoomed in on the face, it is still found, in the same place
    near = {"photo_id": meta["id"], "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}
    n0, n1 = c.post("/api/faces/find", json=near).json()["faces"][0]["box"][:2]
    assert abs(n0 - x0) < (x1 - x0) * 0.15 and abs(n1 - y0) < (y1 - y0) * 0.15


def test_find_face_on_blank_photo():
    c = client()
    buf = io.BytesIO()
    Image.new("RGB", (200, 150), (90, 90, 90)).save(buf, "PNG")
    meta = c.post("/api/photos", files={"file": ("b.png", buf.getvalue(), "image/png")}).json()
    r = c.post("/api/faces/find", json={"photo_id": meta["id"], "x": 0, "y": 0, "w": 200, "h": 150})
    assert r.json() == {"found": 0, "faces": []}


@needs_models
def test_unrecognised_request_fields_are_ignored():
    c = client()
    meta = upload(c)
    body = {"photo_id": meta["id"], "x": 0, "y": 0, "w": 40, "h": 20, "target_w": 160,
            "some_old_setting": True, "another": "x"}
    r = c.post("/api/view", json=body)
    assert r.status_code == 200 and info(r)["level"] == 1


def test_small_patch_of_colour_keeps_colour():
    c = client()
    img = Image.new("RGB", (400, 300), (90, 90, 90))
    img.paste((200, 10, 10), (10, 10, 40, 40))        # under 1% of the pixels
    buf = io.BytesIO()
    img.save(buf, "PNG")
    assert c.post("/api/photos", files={"file": ("p.png", buf.getvalue(), "image/png")}).json()["gray"] is False


def test_flat_colour_is_not_gray():
    c = client()
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), (200, 10, 10)).save(buf, "PNG")
    assert c.post("/api/photos", files={"file": ("r.png", buf.getvalue(), "image/png")}).json()["gray"] is False
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), (90, 90, 90)).save(buf, "PNG")
    assert c.post("/api/photos", files={"file": ("g.png", buf.getvalue(), "image/png")}).json()["gray"] is True
