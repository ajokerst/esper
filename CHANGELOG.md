# Changelog

## 1.0.1 - 2026-12-24

- "Enhance thirty and forty" is now heard as two coordinates instead of one number.
- Coordinates written with a thousands comma ("enhance 500 to 1,200") are read correctly.
- "Wait a minute, go back" goes back one view instead of two.

## 1.0.0 - 2026-12-23 - First public version

Fixes:

- Very large upload requests are now refused before they are written to disk.
- A small file that decodes to an enormous image is now refused instead of exhausting memory.
- Other web pages can no longer send uploads to a running Esper from your browser.
- Finished exports no longer pile up forever: old ones are removed, and deleting a photo removes its exports.
- A malformed mirror circle now gets a clear error instead of a server error.
- `docker compose up` no longer requires a Cloudflare token; the tunnel is an optional profile.
