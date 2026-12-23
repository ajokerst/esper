"""Upload limits and cross-site protection. Needs no model weights."""
import io
import os
import tempfile

os.environ.setdefault("ESPER_DATA", tempfile.mkdtemp())
os.environ.setdefault("WHISPER_PRELOAD", "0")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app import main  # noqa: E402


def png(w=16, h=16):
    buf = io.BytesIO()
    Image.new("RGB", (w, h)).save(buf, "PNG")
    return buf.getvalue()


def send(c, data, **kw):
    return c.post("/api/photos", files={"file": ("a.png", data, "image/png")}, **kw)


def test_cross_site_upload_is_refused():
    c = TestClient(main.app)
    assert send(c, png(), headers={"Origin": "http://evil.example"}).status_code == 403
    assert send(c, png(), headers={"Origin": "http://testserver"}).status_code == 200


def test_oversized_body_is_refused(monkeypatch):
    monkeypatch.setattr(main, "MAX_BODY", 1000)
    c = TestClient(main.app)
    assert send(c, b"x" * 5000).status_code == 413
    boundary = "b"

    def chunks():   # no Content-Length
        yield (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\n').encode()
        for _ in range(10):
            yield b"x" * 500
        yield f"\r\n--{boundary}--\r\n".encode()

    r = c.post("/api/photos", content=chunks(),
               headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    assert r.status_code == 413


def test_too_many_pixels_is_refused(monkeypatch):
    monkeypatch.setattr(main, "UPLOAD_MAX_MP", 0.001)
    assert send(TestClient(main.app), png(64, 64)).status_code == 413


def test_bad_mirror_circle_is_refused():
    c = TestClient(main.app)
    meta = send(c, png()).json()
    r = c.post("/api/mirror", json={"photo_id": meta["id"], "x": 0, "y": 0, "w": 16, "h": 16, "circle": [1]})
    assert r.status_code == 422


def test_old_exports_are_removed(tmp_path):
    main._jobs.clear()
    files = []
    for i in range(main.KEEP_EXPORTS + 3):
        f = tmp_path / f"{i}.png"
        f.write_bytes(b"x")
        files.append(f)
        main._jobs[str(i)] = {"status": "done", "path": str(f), "photo_id": "p"}
    main._prune_exports()
    assert sum(f.exists() for f in files) == main.KEEP_EXPORTS and not files[0].exists()
    main._jobs.clear()
