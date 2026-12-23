FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# curl: downloads the model weights and runs the health check.
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

# PyTorch from PyPI ships with its own CUDA libraries, so no CUDA base image
# is needed: the NVIDIA driver on the host is enough.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Model weights, from the official Real-ESRGAN GitHub releases (about 150 MB).
#   Upscalers:  Real-ESRGAN general v3 (+ its weak-denoise twin for the
#               strength dial), Real-ESRNet x4plus, Real-ESRGAN x4plus
ARG RE=https://github.com/xinntao/Real-ESRGAN/releases/download
RUN mkdir -p /models/custom /models/whisper && cd /models \
 && curl -fsSL --retry 3 -O "$RE/v0.2.5.0/realesr-general-x4v3.pth" \
 && curl -fsSL --retry 3 -O "$RE/v0.2.5.0/realesr-general-wdn-x4v3.pth" \
 && curl -fsSL --retry 3 -O "$RE/v0.1.1/RealESRNet_x4plus.pth" \
 && curl -fsSL --retry 3 -O "$RE/v0.1.0/RealESRGAN_x4plus.pth"

COPY app ./app

ENV ESPER_DATA=/data \
    ESPER_MODELS=/models \
    WHISPER_CACHE=/models/whisper

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s \
  CMD curl -fs http://localhost:8000/healthz || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips=*"]
