# Third-party notices

Esper's licence (MIT) covers only the code written for Esper. It does not relicense anything below. Nothing from Blade Runner (images, audio, logos) is included.

## In this repository

### app/sample.jpg

Official NASA portrait of astronaut Eileen Collins (the "astronaut" sample image used by scikit-image, which records it as having no known copyright restrictions). NASA does not endorse this project.

### Code that follows Real-ESRGAN

`app/engine.py` and `app/models.py` reproduce processing steps from the Real-ESRGAN inference code (BSD 3-Clause, licence below). The weights Esper downloads come from the same project.

### Real-ESRGAN licence

```
BSD 3-Clause License

Copyright (c) 2021, Xintao Wang
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Downloaded when the image is built (not shipped here)

### Model weights

| File | From | Licence |
| --- | --- | --- |
| `realesr-general-x4v3.pth`, `realesr-general-wdn-x4v3.pth`, `RealESRNet_x4plus.pth`, `RealESRGAN_x4plus.pth` | official Real-ESRGAN GitHub releases | BSD 3-Clause (the project's licence). The terms of the photo sets used for training have not been checked. |

### Python packages

| Package | Licence |
| --- | --- |
| PyTorch, torchvision | BSD-style and others |
| spandrel | MIT. The network definitions bundled inside it each keep their own upstream licence; see below. |
| opencv-python-headless | Apache 2.0 (OpenCV); packaging MIT. The wheels bundle other libraries, including FFmpeg; see `LICENSE-3RD-PARTY.txt` in the package. |
| FastAPI | MIT |
| Uvicorn | BSD 3-Clause |
| python-multipart | Apache 2.0 |
| Pillow | MIT-CMU |
| NumPy | BSD 3-Clause and others |
| faster-whisper, CTranslate2, ONNX Runtime | MIT |
| PyAV (installed by faster-whisper) | BSD 3-Clause. Its wheels bundle FFmpeg builds that include the GPL-licensed x264 and x265 libraries. |

These bring in further packages, mostly under MIT, BSD or Apache 2.0; certifi and tqdm use MPL 2.0. On Linux, PyTorch also installs NVIDIA's CUDA libraries, which are proprietary and covered by NVIDIA's own licence. Run `pip show <name>` or read each package's metadata for its full terms. If you give a built container image to someone else, these terms come with it.

**spandrel's bundled networks.** spandrel describes its core package as containing only permissively licensed architectures. A few of the licence files in its source repository also list third-party components with more restrictive terms. Esper does not use those networks, but check them if you redistribute a built image: https://github.com/chaiNNer-org/spandrel

### Haar cascade

FIND FACE uses `haarcascade_frontalface_alt2.xml` (created by Rainer Lienhart), which ships inside opencv-python-headless under the Intel License Agreement for the Open Source Computer Vision Library, a BSD-style licence printed at the top of the file. Copyright (C) 2000, Intel Corporation.

## Downloaded at run time or by the browser

- Whisper speech models, converted for faster-whisper (MIT; not verified against the model pages).
- Share Tech Mono font (SIL Open Font License 1.1) from Google Fonts.
- The `cloudflare/cloudflared` image (Apache 2.0), only with the optional tunnel.

Blade Runner is the property of its rights holders. The name is used here only to describe the style that inspired this project.
