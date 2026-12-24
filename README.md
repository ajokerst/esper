# Esper

Esper is a voice-driven photo enhancer that runs in your browser: load a photo, say "enhance" or "track right", and an AI upscaler works on your own NVIDIA GPU. It is for people who want to explore and clean up their own photos locally, in the style of the photo-analysis scene in Blade Runner.

**This is an unofficial fan project. It is not affiliated with, endorsed by or connected to Blade Runner, its creators or its rights holders.** It ships no film images, audio or logos.

Upscaling uses Real-ESRGAN, and speech is recognised locally with Whisper. Photos stay on your computer unless you choose to open Esper through a tunnel.

![A cat photo enlarged six times, in the blue tint of the Esper screen](docs/screenshots/app.png)

*Photo: Chelsea the cat by Stefan van der Walt, CC0.*

## Requirements

- An NVIDIA GPU, RTX 20-series or newer (GTX 16-series also works). It was tuned on an RTX 3060 8 GB with 32 GB of RAM. See "Running without a GPU" below.
- A recent NVIDIA driver (580 or newer, for the CUDA 13 build of PyTorch).
- Docker: Docker Desktop with the WSL 2 backend on Windows, or Docker plus the NVIDIA Container Toolkit on Linux.
- About 10 GB of free disk for the image and models, plus room for the tile cache (20 GB by default).
- A current web browser, and a microphone for voice.

## Install and start

1. Install the NVIDIA driver and Docker. On Windows, start Docker Desktop and wait until it says it is running.
2. Get the code: on the repository page choose **Code > Download ZIP** and unzip it, or run `git clone` with the repository address.
3. Open a terminal in the project folder (the one with `docker-compose.yml`). On Windows, open the folder in File Explorer, click the address bar, type `cmd` and press Enter.
4. Optional: make a settings file with `copy .env.example .env` (Windows) or `cp .env.example .env` (Linux), then edit it.
5. Run `docker compose up -d --build`. The first build downloads several gigabytes, so it can take 10 to 20 minutes or more.
6. Open <http://localhost:8090>. The bottom of the right-hand panel should say **AI READY** followed by your GPU's name.
7. To stop it: `docker compose down`. To remove it along with loaded photos and caches: `docker compose down -v`.

On Windows you can double-click `start-esper.bat` instead of step 5. It expects the default port 8090 and writes `deploy.log` in the folder.

### Running without a GPU

Delete the `deploy:` block (its eight lines) from `docker-compose.yml`, then run step 5. Set `ESPER_DEVICE=cpu` in `.env`. Upscaling is many times slower on a CPU.

## Optional: reach it from elsewhere (Cloudflare Tunnel)

Esper has no sign-in. Never expose it without putting an access rule in front of it. You need a domain that uses Cloudflare.

1. In Cloudflare Zero Trust go to **Networks > Tunnels > Create a tunnel > Cloudflared**, name it `esper`, and copy the token from the install command (the long string after `--token`). Do not run the command.
2. On the tunnel, add a public hostname, for example `esper.example.com`, with service type **HTTP** and URL `esper:8000`.
3. Go to **Access > Applications > Add an application > Self-hosted**, use the same hostname, and add a policy that allows only your own email.
4. Put the token in `.env` after `CLOUDFLARE_TUNNEL_TOKEN=`.
5. Run `docker compose --profile tunnel up -d --build`.
6. To stop it, run `docker compose --profile tunnel down`.

## Time estimates

Esper times its own work on your machine and uses that to say how long
things will take:

- **While enhancing** a zoomed-in view, the status line counts down
  (“ENHANCING · ~4 s”).
- **Before saving a whole photo**, the panel shows the expected time,
  final size and file size (“~1 min 20 s · 4,096 × 4,096 · about 23 MB”).
- **While saving**, it shows tiles done, time left and time so far.

At start-up it times one tile of the default model, so estimates are real
from the first request. Other models use a conservative guess until
they've run once (the estimate says “rough until first run”). Anything
already enhanced is cached, so estimates drop to “ready now” for parts
you've already looked at.

## How the enhancement works

Esper follows the official Real-ESRGAN inference code, with its own tiling
and caching on top.

- **It enhances the photo, not the screen.** The photo is cut into fixed
  tiles, and each tile is upscaled with a margin of real neighbouring
  pixels, which is then trimmed so tiles join without seams.
- **Tiles are cached.** The same spot with the same settings always looks
  the same, panning only computes what's new, and exports reuse everything
  you've already looked at.
- **Nothing is thrown away first.** The model always sees full-resolution
  pixels; only its output is resized, with the same Lanczos filter as
  Real-ESRGAN's `--outscale`.
- **Past 4× it's honest resizing.** Deeper zooms enlarge the AI result
  (the status says “AI + RESIZE”) unless you switch on **2ND PASS**, which
  runs the AI again (up to 16×) and is labelled as invented detail.
- **Black-and-white photos stay black and white.**
- **On an 8 GB card** it uses half precision, lets cuDNN pick the fastest
  kernels for the fixed tile size, and splits a piece in four instead of
  failing if the GPU ever runs out of memory.

### Picking a model

| Model | What it's like |
| --- | --- |
| **General v3** (default) | Balanced and fast. **Strength** 0 keeps grain and fine texture; 1 cleans hardest. Start around 0.5. |
| **Faithful (ESRNet)** | Trained on pixel accuracy only (no GAN), so it invents the least. Measured most accurate on far-off, wrecked detail (see the distant mirror test below). Slower. |
| **Strong (ESRGAN x4plus)** | Sharpest look, invents the most. Its paper notes it can twist straight lines in buildings and rooms. |

Hold **BEFORE** (or the **C** key, or say “compare”) to flip to the
original at any time.

### Find the face

**FIND FACE IN VIEW** (or say “find the face”) looks for faces in and just
around what is on screen, boxes them, and moves to the one nearest the
crosshair. **Enhance** then upscales it like any other part of the photo.

It uses OpenCV's Haar cascade for frontal faces. It only locates a face; it
does not identify anyone or change the picture. It is good on clear faces
looking at the camera and often misses side-on, tilted, very small or
blurred ones. It can also occasionally box something that is not a face.

### Mirror mode: look through a convex mirror

Put the crosshair on a round mirror and press **LOOK THROUGH MIRROR** (or
say “look through the mirror”). Esper:

1. **Finds the mirror's edge** near the crosshair (circle detection, then
   a sub-pixel refinement), and briefly draws the circle it found.
2. **AI-enhances the mirror where it sits in the photo**, with the model
   you've chosen.
3. **Traces the reflection flat.** A convex mirror is part of a sphere,
   so each point on it shows the world at twice the surface's tilt. Esper
   runs that backwards and builds the view a flat camera at the mirror
   would have seen.

The result opens as a new photo, so zoom, hard copy, find face and
exports all work on it.

- **VIEW ANGLE**: 70° is a natural, close view of what's facing the
  mirror. Wider (up to 150°) shows more of the hidden room, with fewer
  pixels for each part of it.
- **TRUE ORIENTATION**: mirrors reverse left and right; this flips the
  view to how the room really is.
- Change either while looking at a mirror view and it re-traces in place.
- A mirror view is already AI-enhanced, so Esper doesn't run the AI on it
  again unless you switch on **2ND PASS**. Exports go up to 4× as a plain
  resize, or further with the second pass.

**Which order is best was measured, not assumed.** On physically
correct test photos (a person reflected in a convex mirror on the far
wall of a dim room, then blurred, downsampled, grainy and heavily JPEG'd),
each pipeline was scored against the true view (SSIM, higher is closer):

| Mirror pipeline (best model: ESRNet) | 240 px mirror | 160 px mirror |
| --- | --- | --- |
| Flatten only, no AI | 0.465 | 0.369 |
| Flatten, then AI | 0.580 | 0.482 |
| **AI first, then flatten** (what Esper does) | **0.585** | **0.513** |
| …the same, end to end with Esper finding the mirror itself | 0.563 | 0.509 |

AI first wins for every model: the models were trained to clean up
degradation in a photo's own pixels, and flattening first stretches the
noise and JPEG blocks into shapes they haven't seen. Esper found the
mirrors to within 0.3 px at the centre and under 1 px in radius.

Flattening rearranges pixels; it doesn't create them. A convex mirror
squeezes a whole room into a small circle, so a face in it is often only
a few pixels. Mirror mode makes it look right and gives the AI a fair
chance, but it can't see past what the mirror shows, or recover detail the
photo never captured.

### Saving

- **Give me a hard copy** saves exactly what's on screen at the enhanced
  resolution (real pixels, not a screenshot).
- **SAVE WHOLE PHOTO** builds the entire photo at 1× (clean-up only), 2×,
  3× or 4×, or 8×/16× with the second pass, in the background.

Every saved file records the model and settings that made it (PNG text
field `esper`, or the JPEG comment).

### Extra models

Drop other upscalers (`.pth` / `.safetensors`, for example from
openmodeldb.info) into the `custom-models` folder next to this README and
reload the page. They appear in the MODEL list. Only add model files from
sources you trust, and check each model's licence.

## How it was checked

The figures below were measured by the author on private test photos. The photos and scripts are not included, so you cannot reproduce them from this repository.

Esper was run side by side with the official code on the same photos, on
the CPU in full precision so runs are repeatable. Differences are in
8-bit levels (0–255); 50 dB and up is invisible.

| Check | Match to official | Biggest difference |
| --- | --- | --- |
| General v3 (strength 0.5), tiled vs official whole-image | 82.3 dB | 1 level |
| General v3 (strength 0.0) | 79.9 dB | 1 level |
| Faithful ESRNet | 61.3 dB | 11 levels on 0.12% of pixels |
| Strong x4plus | 57.7 dB | 17 levels on 0.37% of pixels |
| *Official tool's own tiled mode, for comparison (x4plus)* | *49.9 dB* | *42 levels on 2.2% of pixels* |
| 2× output (official `--outscale` Lanczos) | 78.4 dB | 2 levels |

Esper's tiles stay closer to the official whole-image result than the
official tool's own tiling, because each tile gets a wider margin of real
pixels (24 instead of 10).

One thing Esper does differently on purpose: 16-bit images are read as 8-bit
and transparency is dropped (the official upscaler keeps both).

### The distant mirror test

Three photos of a dim room with a small convex mirror on the far wall. A
face is visible only as a reflection in the mirror, and the whole shot is
soft, downsampled, grainy and crushed by heavy JPEG. The mirror is 60, 40
and 28 pixels across (the face about 20, 14 and 10 pixels tall). Each
result was scored against the real reflection; SSIM is structural
similarity, higher is closer.

| 4× zoom on the mirror | 60 px mirror | 40 px mirror | 28 px mirror |
| --- | --- | --- | --- |
| Plain bicubic enlargement | 0.455 | 0.372 | 0.284 |
| General v3, strength 0.0 | 0.458 | 0.394 | 0.289 |
| General v3, strength 0.5 | 0.518 | 0.431 | 0.305 |
| General v3, strength 1.0 | 0.542 | 0.457 | 0.328 |
| Strong x4plus | 0.539 | 0.453 | 0.343 |
| **Faithful ESRNet** | **0.561** | **0.466** | **0.348** |

At 16× (second pass) ESRNet is again best on all three (0.685, 0.612,
0.514). What that means in practice:

- **For pulling detail out of something far away or badly damaged, use
  Faithful (ESRNet).** It's the most accurate, at the cost of speed.
  General v3 at strength 1.0 is the quick second choice.
- Every AI model beats plain enlargement, but none brings back what isn't
  there: on the 28 px mirror, nothing gets close to the real face.

Odd inputs were also tested: 16-bit and transparent PNGs, true grayscale,
CMYK JPEG, rotated phone photos, animated GIFs, 1×1 images, panoramas,
8000-pixel photos, and corrupted, truncated or empty files.


## Using it

Hold **TALK** (or the **space bar**) and speak, then let go. Or switch on
**HANDS-FREE** and just talk, like Deckard. You can also type commands or
use the buttons.

Coordinates come from the grid on screen: 0 to 1000 across the photo,
with the same spacing going down. Read the numbers off the grid and say them.

| Say | What happens |
| --- | --- |
| Enhance | Zoom in 2× on the crosshair |
| Enhance 224 to 176 | Move to that grid point and zoom in 2× |
| Track 45 right (left, up, down) | Slide 45 grid units that way |
| Track right | Slide a quarter of the screen |
| Stop | Halt wherever it is |
| Center on 300 410 | Move there without zooming |
| Pull back | Zoom out 2× |
| Wait a minute, go back | Return to the previous view |
| Full frame | Show the whole photo |
| Compare / original / after | Toggle, show or hide the original |
| Find the face | Find a face on screen and move to it |
| Look through the mirror | Find the mirror at the crosshair and trace it flat |
| Give me a hard copy | Save what's on screen |

You can chain them: “Track 45 right. Stop. Enhance.”

**Mouse and touch:** click to center, double-click to enhance there, scroll
or pinch to zoom, drag to pan.

**Keys:** arrows track, `+` enhance, `-` pull back, `Esc` stop, `B` go back,
`F` full frame, hold `C` compare, `P` hard copy, `G` grid, `/` type a command.

## Settings (`.env`)

Run `docker compose up -d` after changing a value.

| Setting | Default | What it does |
| --- | --- | --- |
| `ESPER_PORT` | 8090 | Port on this computer. |
| `ESPER_DEVICE` | auto | `auto` uses the GPU when available; `cpu` forces the processor. |
| `ESPER_CACHE_GB` | 20 | Disk for cached tiles. The least recently used are cleared first. |
| `ESPER_EXPORT_MAX_MP` | 400 | Biggest whole-photo export, in megapixels of AI output. |
| `ESPER_MAX_UPLOAD_MB` | 60 | Biggest photo file you can load. |
| `ESPER_UPLOAD_MAX_MP` | 300 | Biggest photo you can load once decoded, in megapixels. |
| `WHISPER_MODEL` | base.en | `tiny.en`, `base.en` or `small.en`. |
| `WHISPER_DEVICE` | cpu | Where speech recognition runs. |
| `CLOUDFLARE_TUNNEL_TOKEN` | empty | Only for the optional tunnel. |

## Permissions, privacy and what is written

- The microphone is used only while you hold TALK or have HANDS-FREE on. The browser asks first. Audio goes to your Esper server, not to a speech service.
- The `esper-data` Docker volume holds every photo you load (converted to PNG, with its EXIF data, which can include location, kept beside it), thumbnails, cached tiles and exports. Deleting a photo in the app removes these.
- Exports keep the source photo's EXIF data, so check for location data before you share one.
- Only the newest finished exports are kept, and all are removed when Esper restarts. Download them when they finish.
- Downloads: PyTorch, Python packages and model files when the image is built; the Whisper speech model on first use; the page loads one font from Google Fonts.

## Safety notes

- The port is published on `127.0.0.1` only. Anyone who can reach Esper can see and delete every loaded photo.
- Cross-site write requests and oversized uploads are refused. There is no protection against DNS rebinding, so do not leave Esper running on a machine used to browse sites you do not trust if the photos are sensitive.
- The container runs as root.
- These models do not recover detail the camera never captured. They draw what is likely to be there. Treat strong settings and the second pass as guesses, never as evidence, and never use them to identify a person.

## Known limitations

- One user at a time is the intended use. Several large exports at once can run out of memory.
- 16-bit images are read as 8-bit and transparency is dropped. Only the first frame of an animation is used.
- Voice recognition is English only.
- Face restoration is not included, because the well-known face-restoration models and their helper code carry licence terms that restrict commercial use, which does not fit an MIT project.
- FIND FACE is a simple frontal-face detector and misses many faces.
- The automated tests that need model weights are skipped unless `ESPER_MODELS` points at them.

## Troubleshooting

- **`could not select device driver` when starting.** Docker cannot see an NVIDIA GPU. Install the driver (and on Linux the NVIDIA Container Toolkit), or follow "Running without a GPU".
- **Says CPU ONLY.** Run `docker exec esper python -c "import torch; print(torch.cuda.is_available())"`. If it prints `False`, update the NVIDIA driver and, on Windows, check that Docker Desktop uses WSL 2. Then run `docker compose up -d` again.
- **Voice does nothing.** The microphone works only on a secure page: `http://localhost:8090` or an `https://` address. Allow the microphone when the browser asks.
- **The first voice command is slow.** The speech model (about 150 MB) downloads the first time and is then kept.
- **Upload refused.** The file is over `ESPER_MAX_UPLOAD_MB` or `ESPER_UPLOAD_MAX_MP`.
- **Logs:** `docker compose logs -f esper`

## Tests

With Python 3.13: `pip install -r requirements.txt pytest httpx`, then `python -m pytest -q tests`. To run the model tests too, set `ESPER_MODELS` to a folder holding the files the `Dockerfile` downloads.

## Licence

The code is MIT, see [LICENSE](LICENSE). Third-party components keep their own licences; see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
