# Synthetic second captures (scale, light, orientation, viewpoint) with known homography.
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

TYPES = ("scale", "light", "orientation", "viewpoint")


def warp_full(img: np.ndarray, H: np.ndarray, fill=255, nearest: bool = False
              ) -> Tuple[np.ndarray, np.ndarray]:
    """Warp onto a canvas that fits the whole image; returns (warped, adjusted H)."""
    h, w = img.shape[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    hom = np.c_[corners, np.ones(4)] @ H.T
    pts = hom[:, :2] / hom[:, 2:3]
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)
    Ha = T @ H
    size = (int(x1 - x0), int(y1 - y0))
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    if img.dtype == bool:
        out = cv2.warpPerspective(img.astype(np.uint8) * 255, Ha, size, flags=interp,
                                  borderValue=0) > 127
    else:
        bv = (fill,) * 3 if img.ndim == 3 else fill
        out = cv2.warpPerspective(img, Ha, size, flags=interp, borderValue=bv)
    return out, Ha


def light_change(img: np.ndarray, rng, cfg) -> np.ndarray:
    """Gain, gamma and vignetting change."""
    gain = rng.uniform(*cfg.LIGHT_GAIN_RANGE)
    gamma = rng.uniform(*cfg.LIGHT_GAMMA_RANGE)
    vig = rng.uniform(*cfg.LIGHT_VIGNETTE_RANGE)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    fall = np.clip(1.0 - vig * r2 / 2.0, 0.3, 1.0)[..., None]
    out = 255.0 * (img.astype(np.float64) / 255.0) ** gamma * gain * fall
    out[..., 2] *= 1.05                                  # Slight colour cast
    return np.clip(out, 0, 255).astype(np.uint8)


def _scale_H(img, rng, cfg):
    lo, hi = cfg.SCALE_DOWN_RANGE if rng.random() < 0.5 else cfg.SCALE_UP_RANGE
    s = rng.uniform(lo, hi)
    return np.diag([s, s, 1.0])


def _rotation_H(img, rng, cfg):
    h, w = img.shape[:2]
    ang = rng.uniform(*cfg.ROTATION_RANGE_DEG)
    R = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return np.vstack([R, [0, 0, 1]])


def _viewpoint_H(img, rng, cfg):
    h, w = img.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    f = cfg.VIEWPOINT_MAX_FRAC
    jitter = rng.uniform(-f, f, size=(4, 2)) * np.array([w, h])
    # Shear plus random corner jitter
    shear = rng.uniform(0.3, 0.6) * w * rng.choice([-1, 1])
    dst = src + jitter.astype(np.float32)
    dst[0, 0] += shear
    dst[1, 0] += shear
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32)).astype(np.float64)


def generate(img: np.ndarray, kind: str, rng, cfg):
    """Returns (modified image, H from original to modified)."""
    if kind == "light":
        return light_change(img, rng, cfg), np.eye(3)
    if kind == "scale":
        H = _scale_H(img, rng, cfg)
    elif kind == "orientation":
        H = _rotation_H(img, rng, cfg)
    elif kind == "viewpoint":
        H = _viewpoint_H(img, rng, cfg)
    else:
        raise ValueError(f"unknown distortion {kind!r}")
    out, Ha = warp_full(img, H, cfg.FILL_VALUE)
    return out, Ha
