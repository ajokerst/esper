"""Where is the face? OpenCV's bundled Haar cascade for frontal faces.

It only reports a box, so the screen can go there. It needs no model download:
the cascade file ships inside the opencv-python-headless package. It is made
for faces looking at the camera and misses many side-on, tilted, tiny or
badly blurred ones.
"""
from __future__ import annotations

import cv2
import numpy as np

CASCADE = "haarcascade_frontalface_alt2.xml"
SEARCH_SIDE = 1600      # the longer side of the image the detector looks at
MAX_ENLARGE = 4.0       # small views are enlarged this much at most


def find_faces(rgb: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Boxes (x0, y0, x1, y1), in `rgb`'s own pixels, around the faces found."""
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + CASCADE)
    if cascade.empty():
        raise RuntimeError(f"OpenCV's {CASCADE} is missing")
    gray = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    scale = min(MAX_ENLARGE, SEARCH_SIDE / max(gray.shape))
    if scale != 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    found = cascade.detectMultiScale(cv2.equalizeHist(gray), scaleFactor=1.1, minNeighbors=5,
                                     minSize=(30, 30))
    return [(x / scale, y / scale, (x + w) / scale, (y + h) / scale)
            for x, y, w, h in (map(float, f) for f in found)]
