"""Upscaling models: the built-in Real-ESRGAN family plus any custom model files.

Built-ins (all from the official Real-ESRGAN releases):
  general  realesr-general-x4v3, with a strength dial. Like Real-ESRGAN's own
           --denoise_strength: the weights are blended (deep network
           interpolation) between the normal model and its "weak denoise"
           twin, so 0 keeps grain and fine texture and 1 cleans hardest.
  x4plus   RealESRGAN_x4plus: strongest cleanup, invents the most detail.
  esrnet   RealESRNet_x4plus: same network trained without the GAN critic,
           so it's softer but invents the least.

Drop extra .pth / .safetensors upscalers (e.g. from openmodeldb.info) into
/models/custom and they appear in the picker, the same idea as Upscayl's
custom models.
"""
from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path

import torch

log = logging.getLogger("esper.models")

MODELS_DIR = Path(os.environ.get("ESPER_MODELS", "/models"))
CUSTOM_DIR = Path(os.environ.get("ESPER_CUSTOM_MODELS", str(MODELS_DIR / "custom")))
CUSTOM_EXT = {".pth", ".safetensors", ".pt", ".ckpt"}

BUILTIN = {
    "general": {
        "name": "General v3",
        "desc": "Balanced and fast. Strength: low keeps grain and texture, high cleans harder (use 1.0 on noisy photos).",
        "files": ["realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth"],
        "strength": True,
    },
    "esrnet": {
        "name": "Faithful (ESRNet)",
        "desc": "Trained on pixel accuracy only (no GAN), so it invents the least. Measured most accurate on far-off, wrecked detail. Slower.",
        "files": ["RealESRNet_x4plus.pth"],
        "strength": False,
    },
    "x4plus": {
        "name": "Strong (ESRGAN x4plus)",
        "desc": "Sharpest look, invents the most. Per its paper it can twist straight lines in buildings and rooms, and skin can look plastic.",
        "files": ["RealESRGAN_x4plus.pth"],
        "strength": False,
    },
}
DEFAULT_MODEL = "general"
DEFAULT_STRENGTH = 0.5


def pick_device() -> torch.device:
    pref = os.environ.get("ESPER_DEVICE", "auto").lower()
    if pref != "cpu" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def quant(x: float, step: float = 0.05) -> float:
    return round(max(0.0, min(1.0, float(x))) / step) * step


class ModelError(Exception):
    pass


class _IdentityNet(torch.nn.Module):
    """Returns its input. Used for photos that are already AI-enhanced (a
    mirror view), so they can be exported or resized without a second,
    unasked-for AI pass."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("anchor", torch.zeros(1))
        self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x):
        return x


class IdentityModel:
    """Duck-types the few parts of a spandrel descriptor the engine uses."""
    scale = 1
    supports_half = True

    def __init__(self, device) -> None:
        from spandrel import SizeRequirements
        self.model = _IdentityNet().to(device).eval()
        self.size_requirements = SizeRequirements()

    def __call__(self, x):
        return x


class Registry:
    """Loads models on demand and keeps a few resident on the GPU."""

    def __init__(self, device: torch.device | None = None, keep: int = 4) -> None:
        self.device = device or pick_device()
        self.half = self.device.type == "cuda" and os.environ.get("ESPER_HALF", "1") == "1"
        self._loaded: "OrderedDict[str, object]" = OrderedDict()
        self._keep = keep
        self._lock = threading.Lock()
        self.error: str | None = None

    # ------------------------------------------------------------- listing
    def _custom_files(self) -> dict[str, Path]:
        if not CUSTOM_DIR.is_dir():
            return {}
        return {f"custom:{p.stem}": p for p in sorted(CUSTOM_DIR.iterdir())
                if p.suffix.lower() in CUSTOM_EXT and p.is_file()}

    def list(self) -> list[dict]:
        out = []
        for mid, m in BUILTIN.items():
            out.append({"id": mid, "name": m["name"], "desc": m["desc"], "strength": m["strength"],
                        "available": all((MODELS_DIR / f).exists() for f in m["files"])})
        for mid, path in self._custom_files().items():
            out.append({"id": mid, "name": path.stem, "desc": "Custom model from your models folder.",
                        "strength": False, "available": True})
        return out

    def normalise(self, model_id: str | None, strength: float | None) -> tuple[str, float | None]:
        mid = model_id or DEFAULT_MODEL
        if mid in BUILTIN:
            if BUILTIN[mid]["strength"]:
                return mid, quant(DEFAULT_STRENGTH if strength is None else strength)
            return mid, None
        if mid in self._custom_files():
            return mid, None
        raise ModelError(f"Unknown model “{mid}”")

    @staticmethod
    def key(model_id: str, strength: float | None) -> str:
        """Stable, filesystem-safe name for a model setting (used for the tile cache)."""
        base = model_id.replace("custom:", "c-").replace("/", "_")
        return f"{base}-s{strength:.2f}" if strength is not None else base

    # ------------------------------------------------------------- loading
    def get(self, model_id: str, strength: float | None = None):
        model_id, strength = self.normalise(model_id, strength)
        k = self.key(model_id, strength)
        with self._lock:
            if k in self._loaded:
                self._loaded.move_to_end(k)
                return self._loaded[k]
            desc = self._load(model_id, strength)
            self._loaded[k] = desc
            while len(self._loaded) > self._keep:
                self._loaded.popitem(last=False)
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            return desc

    def _load(self, model_id: str, strength: float | None):
        from spandrel import ImageModelDescriptor, ModelLoader
        loader = ModelLoader()
        try:
            if model_id in BUILTIN:
                files = [MODELS_DIR / f for f in BUILTIN[model_id]["files"]]
                missing = [f.name for f in files if not f.exists()]
                if missing:
                    raise ModelError(f"Model file missing: {', '.join(missing)}")
                if model_id == "general" and strength is not None and strength < 0.999:
                    # Deep network interpolation, exactly as Real-ESRGAN's
                    # inference script does for --denoise_strength.
                    a = torch.load(files[0], map_location="cpu", weights_only=True)
                    b = torch.load(files[1], map_location="cpu", weights_only=True)
                    ka = "params_ema" if "params_ema" in a else "params"
                    kb = "params_ema" if "params_ema" in b else "params"
                    mixed = {n: strength * a[ka][n] + (1 - strength) * b[kb][n] for n in a[ka]}
                    desc = loader.load_from_state_dict(mixed)
                else:
                    desc = loader.load_from_file(str(files[0]))
            else:
                desc = loader.load_from_file(str(self._custom_files()[model_id]))
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"Couldn't load {model_id}: {exc}") from exc

        if not isinstance(desc, ImageModelDescriptor) or desc.input_channels != 3 \
                or desc.output_channels != 3 or desc.scale not in (1, 2, 3, 4, 8):
            raise ModelError(f"{model_id} isn't an RGB upscaling model Esper can use")
        desc.model.eval()
        desc.to(self.device)
        if self.half and desc.supports_half:
            desc.half()
        desc._esper_cl = self._pick_layout(desc) if self.device.type == "cuda" else False
        log.info("Loaded %s (x%d, %s) on %s%s%s", model_id, desc.scale, desc.architecture.name,
                 self.device, " fp16" if self.half and desc.supports_half else "",
                 " channels-last" if desc._esper_cl else "")
        return desc

    @staticmethod
    def _pick_layout(desc) -> bool:
        """Time the model on one tile in both memory layouts on *this* GPU and
        keep the faster. Channels-last often suits tensor cores in fp16, but
        it depends on the card, so it's measured rather than assumed. Both
        give the same pixels (checked to within float rounding)."""
        import time
        param = next(desc.model.parameters())
        x = torch.rand(1, 3, 304, 304, device=param.device, dtype=param.dtype)

        def timed(cl: bool) -> float:
            m = desc.model.to(memory_format=torch.channels_last if cl else torch.contiguous_format)
            inp = x.contiguous(memory_format=torch.channels_last) if cl else x
            with torch.inference_mode():
                for _ in range(2):                       # warm-up (and cuDNN autotune)
                    m(inp)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(3):
                    m(inp)
                torch.cuda.synchronize()
            return (time.perf_counter() - t0) / 3
        try:
            plain, cl = timed(False), timed(True)
        except Exception as exc:                          # pragma: no cover - GPU only
            log.warning("Layout check failed (%s); using the default layout", exc)
            desc.model.to(memory_format=torch.contiguous_format)
            return False
        use_cl = cl < plain * 0.95
        desc.model.to(memory_format=torch.channels_last if use_cl else torch.contiguous_format)
        log.info("Layout check: default %.0f ms, channels-last %.0f ms per tile -> %s",
                 plain * 1000, cl * 1000, "channels-last" if use_cl else "default")
        torch.cuda.empty_cache()
        return use_cl

    def identity(self) -> IdentityModel:
        if not hasattr(self, "_identity"):
            self._identity = IdentityModel(self.device)
        return self._identity

    def status(self) -> dict:
        return {
            "device": self.device.type,
            "gpu": torch.cuda.get_device_name(0) if self.device.type == "cuda" else None,
            "half": self.half,
            "error": self.error,
        }
