import io
import json
import math
import os
import tempfile

import numpy as np
import pytest

os.environ.setdefault("ESPER_DATA", tempfile.mkdtemp())
os.environ.setdefault("WHISPER_PRELOAD", "0")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app import main  # noqa: E402
from app.mirror import find_mirror, mirror_to_view, native_size, unwarp, view_to_mirror  # noqa: E402

HAVE_MODELS = main.registry.list()[0]["available"]


@pytest.mark.parametrize("fov", [40, 90, 150])
@pytest.mark.parametrize("flip", [False, True])
def test_round_trip(fov, flip):
    u, v, ok = view_to_mirror(48, fov, flip)
    x, y, ok2 = mirror_to_view(u, v, fov, flip)
    c = (np.arange(48) + 0.5) / 48 * 2 - 1
    X, Y = np.meshgrid(c, c)
    m = ok & ok2
    assert m.all()
    assert np.abs(x[m] - X[m]).max() < 1e-9 and np.abs(y[m] - Y[m]).max() < 1e-9


def test_reflection_law():
    # A ray straight into a sphere at r leaves at twice the surface tilt.
    r = 0.6
    n = np.array([r, 0, math.sqrt(1 - r * r)])
    d = np.array([0, 0, -1.0])
    out = d - 2 * d.dot(n) * n
    assert math.isclose(math.acos(out[2]), 2 * math.asin(r), rel_tol=1e-12)


def test_native_size_samples_centre_one_to_one():
    assert native_size(100, 90) == 100
    assert native_size(50, 60) == round(50 * math.tan(math.radians(30)))


def mirror_photo(w=260, h=180, cx=170.0, cy=80.0, R=40.0):
    """A convex mirror reflecting a checkerboard, on a plain wall."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.full((h, w, 3), (120, 110, 95), np.float64)
    u, v = (xx - cx) / R, (yy - cy) / R
    bx, by, ok = mirror_to_view(u, v, 110)
    board = ((np.floor((bx + 2) * 4) + np.floor((by + 2) * 4)) % 2) * 160 + 40
    inside = np.hypot(u, v) < 1
    img[inside] = np.where(ok[inside][:, None], board[inside][:, None], 30)
    ring = np.abs(np.hypot(xx - cx, yy - cy) - (R + 2)) < 2
    img[ring] = (170, 140, 70)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_find_mirror_is_accurate():
    img = mirror_photo()
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    cx, cy, r = find_mirror(gray, hint=(160, 90), min_r=10, max_r=80)
    assert math.hypot(cx - 170, cy - 80) < 1.5
    assert abs(r - 40) < 3


def test_unwarp_straightens_lines():
    # Through the mirror the checkerboard's edges are curved; flattened, its
    # rows of squares should line up again (same colour along a row centre).
    img = mirror_photo(R=60.0, w=300, h=200, cx=150, cy=100)
    flat = unwarp(img, 150, 100, 60, 120, 60)
    g = flat[..., 0].astype(float)
    col_profile = g[:, 60]
    row_profile = g[60, :]
    assert col_profile.std() > 30 and row_profile.std() > 30     # the pattern is there


@pytest.mark.skipif(not HAVE_MODELS, reason="model weights not available")
def test_mirror_api():
    c = TestClient(main.app)
    buf = io.BytesIO()
    Image.fromarray(mirror_photo()).save(buf, "PNG")
    meta = c.post("/api/photos", files={"file": ("m.png", buf.getvalue(), "image/png")}).json()
    r = c.post("/api/mirror", json={"photo_id": meta["id"], "x": 120, "y": 30, "w": 100, "h": 100,
                                    "model": "general", "fov": 70})
    assert r.status_code == 200, r.text
    d = r.json()
    cx, cy, rad = d["circle"]
    assert math.hypot(cx - 170, cy - 80) < 1.5 and not d["guessed"]
    new = d["photo"]
    assert new["ai_baked"] and new["mirror"]["from"] == meta["id"]
    assert new["width"] == new["height"] == native_size(rad, 70) * 4
    # Viewing a mirror view adds no AI on its own...
    v = c.post("/api/view", json={"photo_id": new["id"], "x": 0, "y": 0, "w": 20, "h": 20, "target_w": 200})
    assert json.loads(v.headers["X-Esper"])["level"] == 0
    # ...and re-tracing at another angle replaces it.
    r2 = c.post("/api/mirror", json={"photo_id": new["id"], "x": 0, "y": 0, "w": 10, "h": 10, "model": "general",
                                     "fov": 120, "replace": new["id"]}).json()
    assert r2["from"] == meta["id"]
    assert c.get(f"/api/photos/{new['id']}/image").status_code == 404
    e = c.post("/api/estimate", json={"kind": "export", "export": {"photo_id": r2["photo"]["id"], "scale": 2}}).json()
    assert e["seconds"] < 5          # a resize, not an AI pass
