"""Tiled, cached enhancement — the same method as Real-ESRGAN's own tiling.

The photo is cut into fixed tiles (256 source pixels by default). Each tile
is upscaled with a margin of real neighbouring pixels around it, then the
margin is trimmed off, so tiles join without seams. Tiles are cached on
disk, so a given spot always looks the same, zooming and panning only
compute what's new, and exports reuse everything already done.

Rules taken from the official Real-ESRGAN inference code (RealESRGANer):
  * Input is RGB in [0, 1]; output is clamped and rounded (x*255).round().
  * Never shrink the input before the model; resize only the output.
  * Other scales (--outscale) = native model scale, then a Lanczos resize
    (cv2.INTER_LANCZOS4), done in `outscale()`.
  * Grayscale input is converted to RGB for the model and the result back
    to gray.
  * fp16 on the GPU by default.
A second AI pass is opt-in (Upscayl's "double upscayl") and runs on the
first pass's tiles, so it's cached and seamless too.

Levels: 0 is the original photo, 1 is one AI pass (x model scale),
2 is two passes.
"""
from __future__ import annotations

import json
import logging
import math
import os
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

log = logging.getLogger("esper.engine")

TILE = int(os.environ.get("ESPER_TILE", "256"))       # tile size in the previous level's pixels
PAD = int(os.environ.get("ESPER_TILE_PAD", "24"))     # real-pixel margin (official default is 10)
CACHE_GB = float(os.environ.get("ESPER_CACHE_GB", "20"))
MIN_SPLIT = 48                                        # smallest piece when splitting after out-of-memory

if torch.cuda.is_available():
    # Tiles are mostly the same size, so let cuDNN pick the fastest kernels.
    torch.backends.cudnn.benchmark = True


class Stale(Exception):
    """A newer view request from the same screen made this one pointless."""


@dataclass
class Job:
    """Everything needed to build tiles for one photo with one setting."""
    pid: str
    src: Image.Image
    model: object                    # spandrel ImageModelDescriptor
    key: str                         # cache folder name for this setting
    model_key: str = ""              # speed-tracking name for the upscaler setting
    gray: bool = False               # photo is grayscale: keep the output gray
    check: Callable[[], None] = lambda: None
    progress: Callable[[], None] = lambda: None
    computed: int = 0
    _src_np: np.ndarray | None = field(default=None, repr=False)

    @property
    def scale(self) -> int:
        return int(self.model.scale)

    @property
    def src_np(self) -> np.ndarray:
        if self._src_np is None:
            self._src_np = np.asarray(self.src.convert("RGB"))
        return self._src_np


# ---------------------------------------------------------------- speed
class Speed:
    """Measured speeds on this machine, for time estimates.

    Seconds per input megapixel for each upscaler setting, and seconds per
    output megapixel for resizing and
    saving. Exponential moving averages, saved to disk so estimates are
    right from the first request after a restart.
    """

    # Starting guesses until something is measured, per megapixel of model input.
    PRIOR_GPU = {"general": 0.5, "esrnet": 4.0, "x4plus": 4.0, "custom": 4.0}   # ~RTX 3060, fp16
    PRIOR_CPU = {"general": 18.0, "esrnet": 260.0, "x4plus": 260.0, "custom": 260.0}

    def __init__(self, path: Path, device: str) -> None:
        self.path = path
        self.device = device
        self.data: dict = {"device": device, "model": {}, "save": {}}
        self._lock = threading.Lock()
        try:
            d = json.loads(path.read_text())
            if d.get("device") == device:
                self.data.update(d)
        except Exception:
            pass

    def _ema(self, group: str, key: str, value: float, alpha: float = 0.3) -> None:
        with self._lock:
            old = self.data[group].get(key)
            self.data[group][key] = value if old is None else old * (1 - alpha) + value * alpha
            try:
                self.path.write_text(json.dumps(self.data))
            except Exception:
                pass

    def record_model(self, key: str, seconds: float, mpix: float) -> None:
        if mpix > 0.005:
            self._ema("model", key, seconds / mpix)

    def record_save(self, kind: str, seconds: float, mpix: float) -> None:
        if mpix > 0.05:
            self._ema("save", kind, seconds / mpix)

    def model_rate(self, key: str) -> tuple[float, bool]:
        """(seconds per input megapixel, measured?)"""
        if key == "baked":
            return 0.0, True             # already-enhanced photo: nothing to compute
        v = self.data["model"].get(key)
        if v is not None:
            return v, True
        base = key.split("-")[0]
        base = "custom" if base.startswith("c") and base not in self.PRIOR_GPU else base
        prior = self.PRIOR_GPU if self.device == "cuda" else self.PRIOR_CPU
        return prior.get(base, prior["custom"]), False

    def save_rate(self, kind: str) -> float:
        defaults = {"png": 0.12, "jpeg": 0.04, "resize": 0.05, "assemble": 0.01}
        return self.data["save"].get(kind, defaults.get(kind, 0.1))


class Engine:
    def __init__(self, data_dir: Path, device: str = "cpu") -> None:
        self.root = data_dir / "tiles"
        self.root.mkdir(parents=True, exist_ok=True)
        self.speed = Speed(data_dir / "speed.json", device)
        self.gpu = threading.Lock()
        self._mem: "OrderedDict[Path, Image.Image]" = OrderedDict()
        self._mem_lock = threading.Lock()
        self._writes = 0
        self._tile_locks: dict[Path, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # ------------------------------------------------------------ geometry
    @staticmethod
    def dims(src_size: tuple[int, int], scale: int, level: int) -> tuple[int, int]:
        f = scale ** level
        return src_size[0] * f, src_size[1] * f

    def tiles_for(self, job: Job, level: int, box: tuple[int, int, int, int]) -> list[tuple[int, int]]:
        """Indices of the level's tiles that cover `box` (in that level's pixels)."""
        span = TILE * job.scale
        x0, y0, x1, y1 = box
        return [(i, j) for j in range(y0 // span, (y1 - 1) // span + 1)
                for i in range(x0 // span, (x1 - 1) // span + 1)]

    def _prev_box(self, job: Job, level: int, i: int, j: int) -> tuple[int, int, int, int]:
        pw, ph = self.dims(job.src.size, job.scale, level - 1)
        x0, y0 = i * TILE, j * TILE
        x1, y1 = min(x0 + TILE, pw), min(y0 + TILE, ph)
        return max(0, x0 - PAD), max(0, y0 - PAD), min(pw, x1 + PAD), min(ph, y1 + PAD)

    def _path(self, job: Job, level: int, i: int, j: int) -> Path:
        return self.root / job.pid / job.key / f"L{level}" / f"{i}_{j}.png"

    def missing(self, job: Job, level: int, box) -> list[tuple[int, int, int, int]]:
        """Tiles that would have to be computed (level, i, j, input pixels),
        including any lower-level tiles they need."""
        out = []
        for i, j in self.tiles_for(job, level, box):
            if self._path(job, level, i, j).exists():
                continue
            px0, py0, px1, py1 = self._prev_box(job, level, i, j)
            out.append((level, i, j, (px1 - px0) * (py1 - py0)))
            if level > 1:
                out.extend(self.missing(job, level - 1, (px0, py0, px1, py1)))
        # A lower-level tile can be needed by several upper tiles; count it once.
        seen, uniq = set(), []
        for m in out:
            if m[:3] not in seen:
                seen.add(m[:3])
                uniq.append(m)
        return uniq

    def count_missing(self, job: Job, level: int, box) -> int:
        return len(self.missing(job, level, box))

    def estimate(self, job: Job, level: int, box) -> dict:
        """Seconds to compute everything `box` still needs on this machine."""
        todo = self.missing(job, level, box)
        rate, measured = self.speed.model_rate(job.model_key)
        mpix = sum(m[3] for m in todo) / 1e6
        seconds = mpix * rate
        return {"tiles": len(todo), "input_mpix": round(mpix, 3), "seconds": round(seconds, 1),
                "measured": measured}

    # ------------------------------------------------------------ public
    def region(self, job: Job, level: int, box: tuple[int, int, int, int]) -> Image.Image:
        """Pixels of `box` (x0, y0, x1, y1 in the level's own pixels)."""
        W, H = self.dims(job.src.size, job.scale, level)
        x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])
        if x1 <= x0 or y1 <= y0:
            raise ValueError("Region is outside the photo")
        if level == 0:
            return job.src.crop((x0, y0, x1, y1))
        span = TILE * job.scale
        canvas = Image.new("RGB", (x1 - x0, y1 - y0))
        for i, j in self.tiles_for(job, level, (x0, y0, x1, y1)):
            t = self.tile(job, level, i, j)
            canvas.paste(t, (i * span - x0, j * span - y0))
        return canvas

    def tile(self, job: Job, level: int, i: int, j: int) -> Image.Image:
        path = self._path(job, level, i, j)
        with self._mem_lock:
            if path in self._mem:
                self._mem.move_to_end(path)
                return self._mem[path]
        img = self._load(path)
        if img is not None:
            return img
        # One builder per tile: a second request for the same tile waits,
        # then reads the result instead of computing it again.
        with self._tile_lock(path):
            img = self._load(path)
            if img is not None:
                return img
            job.check()
            img = self._compute(job, level, i, j)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex[:8]}.tmp")
            img.save(tmp, format="PNG", compress_level=1)
            os.replace(tmp, path)
        job.computed += 1
        job.progress()
        self._writes += 1
        if self._writes % 200 == 0:
            threading.Thread(target=self.prune, daemon=True).start()
        return self._remember(path, img)

    def outscale(self, img: Image.Image, size: tuple[int, int]) -> Image.Image:
        """Official --outscale resize: cv2.INTER_LANCZOS4."""
        import cv2
        if img.size == size:
            return img
        t0 = time.perf_counter()
        out = cv2.resize(np.asarray(img), size, interpolation=cv2.INTER_LANCZOS4)
        self.speed.record_save("resize", time.perf_counter() - t0, size[0] * size[1] / 1e6)
        return Image.fromarray(out)

    # ------------------------------------------------------------ internals
    def _load(self, path: Path) -> Image.Image | None:
        if not path.exists():
            return None
        try:
            img = Image.open(path)
            img.load()
            return self._remember(path, img)
        except Exception:
            path.unlink(missing_ok=True)   # half-written or corrupt: rebuild it
            return None

    def _tile_lock(self, path: Path) -> threading.Lock:
        with self._locks_guard:
            lock = self._tile_locks.get(path)
            if lock is None:
                lock = self._tile_locks[path] = threading.Lock()
                if len(self._tile_locks) > 4096:
                    for p in list(self._tile_locks)[:2048]:
                        if not self._tile_locks[p].locked():
                            self._tile_locks.pop(p, None)
            return lock

    def _remember(self, path: Path, img: Image.Image) -> Image.Image:
        with self._mem_lock:
            self._mem[path] = img
            while len(self._mem) > 96:
                self._mem.popitem(last=False)
        return img

    def _compute(self, job: Job, level: int, i: int, j: int) -> Image.Image:
        s = job.scale
        pw, ph = self.dims(job.src.size, s, level - 1)
        x0, y0 = i * TILE, j * TILE
        x1, y1 = min(x0 + TILE, pw), min(y0 + TILE, ph)
        px0, py0, px1, py1 = self._prev_box(job, level, i, j)
        padded = self.region(job, level - 1, (px0, py0, px1, py1))
        t0 = time.perf_counter()
        out = self.run(job.model, np.asarray(padded))
        self.speed.record_model(job.model_key, time.perf_counter() - t0,
                                (px1 - px0) * (py1 - py0) / 1e6)
        lx, ly = (x0 - px0) * s, (y0 - py0) * s
        out = out[ly:ly + (y1 - y0) * s, lx:lx + (x1 - x0) * s]
        if job.gray:
            import cv2
            out = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        return Image.fromarray(np.ascontiguousarray(out))

    def run(self, desc, rgb: np.ndarray) -> np.ndarray:
        """Upscale one RGB uint8 array with the model; returns uint8.

        If the GPU runs out of memory, the piece is split into quarters (each
        with its own real-pixel margin) and done one at a time.
        """
        try:
            return self._run(desc, rgb)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            h, w = rgb.shape[:2]
            if min(h, w) < MIN_SPLIT * 2:
                raise
            log.warning("Out of GPU memory on a %dx%d piece; splitting it", w, h)
            s = int(desc.scale)
            out = np.zeros((h * s, w * s, 3), np.uint8)
            hy, hx = h // 2, w // 2
            for ys, ye in ((0, hy), (hy, h)):
                for xs, xe in ((0, hx), (hx, w)):
                    a0, b0 = max(0, xs - PAD), max(0, ys - PAD)
                    a1, b1 = min(w, xe + PAD), min(h, ye + PAD)
                    piece = self.run(desc, rgb[b0:b1, a0:a1])
                    out[ys * s:ye * s, xs * s:xe * s] = piece[(ys - b0) * s:(ye - b0) * s,
                                                              (xs - a0) * s:(xe - a0) * s]
            return out

    def _run(self, desc, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        param = next(desc.model.parameters())
        # Satisfy the model's size rules (some need multiples of 2 or 4).
        req = desc.size_requirements
        need_w = max(req.minimum, math.ceil(w / req.multiple_of) * req.multiple_of)
        need_h = max(req.minimum, math.ceil(h / req.multiple_of) * req.multiple_of)
        if req.square:
            need_w = need_h = max(need_w, need_h)
        pad_w, pad_h = need_w - w, need_h - h
        s = int(desc.scale)
        with self.gpu, torch.inference_mode():
            t = torch.from_numpy(np.array(rgb, dtype=np.uint8, copy=True)).to(param.device)
            t = t.permute(2, 0, 1).unsqueeze(0).to(param.dtype).div_(255)
            if pad_w or pad_h:
                mode = "reflect" if pad_w < w and pad_h < h else "replicate"
                t = F.pad(t, (0, pad_w, 0, pad_h), mode=mode)
            if getattr(desc, "_esper_cl", False):
                t = t.contiguous(memory_format=torch.channels_last)
            y = desc(t)[:, :, :h * s, :w * s]
            return y[0].float().clamp_(0, 1).mul_(255).round_().byte().permute(1, 2, 0).cpu().numpy()

    # ------------------------------------------------------------ housekeeping
    def benchmark(self, key: str, desc) -> None:
        """Time one tile-sized run so estimates are real from the start
        (also warms up the GPU kernels)."""
        side = TILE + 2 * PAD
        rgb = (np.random.default_rng(0).random((side, side, 3)) * 255).astype(np.uint8)
        self.run(desc, rgb[:64, :64])          # warm-up
        t0 = time.perf_counter()
        self.run(desc, rgb)
        self.speed.record_model(key, time.perf_counter() - t0, side * side / 1e6)

    def forget_photo(self, pid: str) -> None:
        shutil.rmtree(self.root / pid, ignore_errors=True)
        with self._mem_lock:
            for p in [p for p in self._mem if p.is_relative_to(self.root / pid)]:
                self._mem.pop(p, None)

    def prune(self) -> None:
        """Keep the tile cache under ESPER_CACHE_GB by dropping the least
        recently used photo/setting folders."""
        limit = CACHE_GB * 1e9
        folders = []
        for photo in self.root.iterdir() if self.root.exists() else []:
            for setting in photo.iterdir() if photo.is_dir() else []:
                files = list(setting.rglob("*.png"))
                size = sum(f.stat().st_size for f in files)
                last = max((f.stat().st_mtime for f in files), default=0)
                folders.append((last, size, setting))
        total = sum(s for _, s, _ in folders)
        for last, size, setting in sorted(folders):
            if total <= limit:
                break
            if time.time() - last < 120:      # in use right now
                continue
            shutil.rmtree(setting, ignore_errors=True)
            total -= size
            log.info("Pruned %s (%.1f MB) from the tile cache", setting, size / 1e6)
        with self._mem_lock:
            self._mem.clear()
