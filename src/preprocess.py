# Field-of-view (dark vignette) detection and shading correction, our addition.
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


def shading_correction(img_rgb: np.ndarray, fov: np.ndarray, cfg) -> np.ndarray:
    """Divide out a quadratic brightness surface fitted to the outer skin band."""
    if not cfg.USE_SHADING_CORRECTION:
        return img_rgb
    h, w = img_rgb.shape[:2]
    dist = ndimage.distance_transform_edt(np.pad(fov, 1, constant_values=False))[1:-1, 1:-1]
    band = fov & (dist <= cfg.SHADING_BAND_FRAC * min(h, w))
    if band.sum() < 50:
        return img_rgb
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    xn, yn = xx / w - 0.5, yy / h - 0.5
    A_full = np.stack([np.ones_like(xn), xn, yn, xn * xn, yn * yn, xn * yn], -1)
    A = A_full[band]
    img = img_rgb.astype(np.float64)
    out = np.empty_like(img)
    for c in range(3):
        b = img[..., c][band]
        keep = np.ones(len(b), dtype=bool)
        for _ in range(2):                       # Drop dark outliers
            coef, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
            res = b - A @ coef
            keep = res > -2.0 * res[keep].std()
        surf = np.maximum(A_full @ coef, 1.0)
        out[..., c] = img[..., c] / surf * np.median(b[keep])
    return np.clip(out, 0, 255).astype(np.uint8)


def fov_mask(img_rgb: np.ndarray, cfg, valid: np.ndarray | None = None) -> np.ndarray:
    """Field-of-view mask: a circle fitted to the dark vignette boundary."""
    h, w = img_rgb.shape[:2]
    full = np.ones((h, w), dtype=bool) if valid is None else valid.astype(bool).copy()
    if not cfg.USE_FOV_MASK:
        return full
    v = cv2.GaussianBlur(img_rgb.max(axis=2), (0, 0), 2)
    ref = v if valid is None else v[valid]
    skin_level = float(np.percentile(ref, 90))          # Bright skin reference
    dark = v < cfg.FOV_REL_THRESH * skin_level
    if valid is not None:
        dark |= ~valid                                  # Warped canvas counts as outside
    lab, n = ndimage.label(dark)
    if n == 0:
        return full
    frame = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    frame = frame[frame > 0]
    vignette = np.isin(lab, frame)
    vig_area = vignette if valid is None else (vignette & valid)
    if vig_area.mean() < 0.005:                         # No vignette
        return full

    # Vignette boundary points, excluding the image frame
    edge = vignette & ~ndimage.binary_erosion(vignette)
    edge[[0, -1], :] = False
    edge[:, [0, -1]] = False
    if valid is not None:
        edge &= ~ndimage.binary_dilation(~valid, iterations=3)
    ys, xs = np.nonzero(edge)
    if len(xs) < 20:
        return full
    pts = np.stack([xs, ys], 1).astype(np.float64)
    keep = np.ones(len(pts), dtype=bool)
    cx = cy = r = None
    for _ in range(6):                                  # Circle fit, drop inward outliers
        P = pts[keep]
        A = np.column_stack([2 * P[:, 0], 2 * P[:, 1], np.ones(len(P))])
        b = (P ** 2).sum(1)
        (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
        r = np.sqrt(max(c + cx * cx + cy * cy, 1.0))
        rad = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        res = rad - r
        tol = max(2.0, 1.5 * np.median(np.abs(res[keep])))
        new_keep = res > -tol                           # Points intruding inward are dropped
        if new_keep.sum() < 20 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    if r is None or not np.isfinite(r) or r < 0.3 * min(h, w):
        return full
    yy, xx = np.mgrid[0:h, 0:w]
    fov = np.hypot(xx - cx, yy - cy) <= r - cfg.FOV_ERODE_PX   # Drop the dim rim
    if valid is not None:
        fov &= valid
    if fov.sum() < cfg.FOV_MIN_FRACTION * full.sum():
        return full
    return fov
