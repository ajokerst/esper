"""Speech-to-text for voice commands, using faster-whisper locally.

The model loads on the first voice command. "auto" tries the GPU first and
falls back to the CPU if CUDA libraries for the speech engine aren't usable
(command clips are short, so the CPU is quick enough).
"""
from __future__ import annotations

import logging
import os
import tempfile
import threading
import time

import numpy as np

log = logging.getLogger("esper.voice")

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base.en")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "auto").lower()
MODEL_DIR = os.environ.get("WHISPER_CACHE", "/models/whisper")

# Biases recognition toward the Esper vocabulary and digit output.
PROMPT = ("Enhance 224 to 176. Track 45 right. Track 20 left. Stop. Pull back. "
          "Center on 310 to 280. Wait a minute, go back. Give me a hard copy right there.")


class Voice:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()
        self.device: str | None = None
        self.error: str | None = None
        self.loading = False

    def _try_load(self, device: str):
        from faster_whisper import WhisperModel
        compute = "float16" if device == "cuda" else "int8"
        model = WhisperModel(WHISPER_MODEL, device=device, compute_type=compute,
                             download_root=MODEL_DIR)
        # Smoke test: CUDA library problems only show up when you run it.
        list(model.transcribe(np.zeros(8000, dtype=np.float32), language="en")[0])
        return model

    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            devices = [WHISPER_DEVICE] if WHISPER_DEVICE in ("cuda", "cpu") else ["cuda", "cpu"]
            last = None
            self.loading = True
            try:
                for dev in devices:
                    try:
                        self._model = self._try_load(dev)
                        self.device, self.error = dev, None
                        log.info("Whisper %s ready on %s", WHISPER_MODEL, dev)
                        return
                    except Exception as exc:
                        last = exc
                        log.warning("Whisper on %s unavailable: %s", dev, exc)
            finally:
                self.loading = False
            self.error = f"{type(last).__name__}: {last}"
            raise RuntimeError(f"Speech recognition unavailable: {self.error}")

    def status(self) -> dict:
        return {"model": WHISPER_MODEL, "loaded": self._model is not None,
                "loading": self.loading, "device": self.device, "error": self.error}

    def transcribe(self, audio: bytes, suffix: str = ".webm") -> tuple[str, int]:
        self.load()
        t0 = time.perf_counter()
        with tempfile.NamedTemporaryFile(suffix=suffix) as f:
            f.write(audio)
            f.flush()
            with self._lock:
                segments, _ = self._model.transcribe(
                    f.name, language="en", beam_size=5, initial_prompt=PROMPT,
                    condition_on_previous_text=False, vad_filter=False,
                    without_timestamps=True)
                text = " ".join(s.text.strip() for s in segments).strip()
        return text, int((time.perf_counter() - t0) * 1000)
