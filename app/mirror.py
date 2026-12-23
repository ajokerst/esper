"""Convex-mirror unwarp: trace the rays back off the mirror.

A convex mirror is a piece of a sphere. Seen from a distance (rays from the
camera roughly parallel), a point on the mirror at distance r from its
centre, as a fraction of the mirror's radius, has a surface normal tilted
by alpha, where sin(alpha) = r. The law of reflection turns the incoming
ray by twice that angle, so that point shows the world in a direction
theta = 2 * alpha away from straight back, at the same angle around the
centre.

Unwarping inverts this: for each pixel of a virtual flat camera sitting at
the mirror and looking back out at the room, take its direction (theta,
phi), and read the photo at r = sin(theta / 2) along phi. The result is
what a flat mirror (or, flipped, a camera at the mirror) would have seen.

Unwarping only rearranges pixels. It makes the reflection look normal again,
so faces and shapes are easier to recognise and to enhance, but it can't
add detail the photo doesn't hold.
"""
from __future__ import annotations

import math

import numpy as np


def view_to_mirror(n: int, fov_deg: float, flip: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For an n x n virtual view with the given field of view, return each
    pixel's position on the mirror (u, v as fractions of the radius,
    v pointing down) plus a validity mask (directions the mirror shows)."""
    t = math.tan(math.radians(fov_deg) / 2)
    c = (np.arange(n, dtype=np.float64) + 0.5) / n * 2 - 1      # pixel centres in [-1, 1]
    x, y = np.meshgrid(c * t, c * t)
    if flip:
        x = -x
    theta = np.arctan(np.hypot(x, y))                            # angle from straight back
    phi = np.arctan2(y, x)
    r = np.sin(theta / 2)                                        # sin(alpha), alpha = theta / 2
    return r * np.cos(phi), r * np.sin(phi), r < 1.0


def mirror_to_view(u: np.ndarray, v: np.ndarray, fov_deg: float, flip: bool = False):
    """Forward model (used to make test photos): for mirror positions u, v
    (fractions of the radius), the matching position in the virtual view,
    as fractions of the view's half-width, and a mask of what it can show."""
    r = np.hypot(u, v)
    inside = r < 1.0
    theta = 2 * np.arcsin(np.clip(r, 0, 1))
    phi = np.arctan2(v, u)
    front = theta < math.pi / 2 - 1e-6                           # reflected ray still points back at the room
    rad = np.where(front, np.tan(np.where(front, theta, 0)), np.inf)
    t = math.tan(math.radians(fov_deg) / 2)
    x = rad * np.cos(phi) / t
    y = rad * np.sin(phi) / t
    if flip:
        x = -x
    return x, y, inside & front


def native_size(radius_px: float, fov_deg: float) -> int:
    """Output size whose centre samples the mirror 1:1 (no wasted pixels, no
    loss at the centre, where a convex mirror holds the most detail)."""
    # Near the centre, the mirror's r changes by R/2 per radian of view angle;
    # the view has (n/2)/tan(fov/2) pixels per radian there.
    return max(16, int(round(radius_px * math.tan(math.radians(fov_deg) / 2))))


def unwarp(img: np.ndarray, cx: float, cy: float, radius: float, n: int, fov_deg: float,
           flip: bool = False, fill: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """Unwarp the mirror (centre cx, cy and radius in img pixels, pixel
    centres at integers) into an n x n view. Lanczos sampling."""
    import cv2
    u, v, ok = view_to_mirror(n, fov_deg, flip)
    mx = (cx + u * radius).astype(np.float32)
    my = (cy + v * radius).astype(np.float32)
    out = cv2.remap(img, mx, my, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    out[~ok] = fill
    return out


def find_mirror(gray: np.ndarray, hint: tuple[float, float] | None = None,
                min_r: float = 6, max_r: float | None = None) -> tuple[float, float, float] | None:
    """Look for a round mirror (circle) in a grayscale crop. Returns
    (cx, cy, r) or None. Prefers the strongest circle nearest `hint`."""
    import cv2
    h, w = gray.shape[:2]
    if max_r is None:
        max_r = min(h, w) / 2
    g = cv2.GaussianBlur(gray, (0, 0), max(1.0, min(h, w) / 300))
    best = None
    for param2 in (30, 22, 16):                                  # strict first, then looser
        circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=max(4, min_r),
                                   param1=90, param2=param2, minRadius=int(min_r), maxRadius=int(max_r))
        if circles is None:
            continue
        cand = circles[0]
        if hint is not None:
            d = np.hypot(cand[:, 0] - hint[0], cand[:, 1] - hint[1])
            # Votes are ordered strongest first; trade a little strength for closeness.
            order = np.argsort(d / max(h, w) + np.arange(len(cand)) * 0.02)
            cand = cand[order]
        best = tuple(float(x) for x in cand[0])
        break
    if best is None:
        return None
    return refine_circle(g, *best)


def refine_circle(gray: np.ndarray, cx: float, cy: float, r: float, reach: float = 3.0) -> tuple[float, float, float]:
    """Nudge a circle to sit exactly on the strongest edge. Hough voting works
    on a whole-pixel grid; this searches nearby centres and radii in half-pixel
    steps and keeps the one with the strongest edge along its outline."""
    import cv2
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    angles = np.linspace(0, 2 * np.pi, max(64, int(2 * np.pi * r)), endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)

    def strength(x, y, rr):
        px = (x + rr * ca).astype(np.float32)
        py = (y + rr * sa).astype(np.float32)
        sx = cv2.remap(gx, px[None], py[None], cv2.INTER_LINEAR)[0]
        sy = cv2.remap(gy, px[None], py[None], cv2.INTER_LINEAR)[0]
        # Median, not mean: a real rim is an edge all the way round, while
        # strong edges inside the picture only line up with part of a circle.
        return float(np.median(np.abs(sx * ca + sy * sa)))

    best = (strength(cx, cy, r), cx, cy, r)
    step = 0.5
    for _ in range(2):                                         # coarse, then fine around the winner
        _, bx, by, br = best
        for dx in np.arange(-reach, reach + 1e-6, step):
            for dy in np.arange(-reach, reach + 1e-6, step):
                for dr in np.arange(-reach, reach + 1e-6, step):
                    s = strength(bx + dx, by + dy, br + dr)
                    if s > best[0]:
                        best = (s, bx + dx, by + dy, br + dr)
        reach, step = step, 0.25
    return best[1], best[2], best[3]
