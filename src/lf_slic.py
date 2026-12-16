# LF-SLIC: SLIC with seeds placed around SIFT keypoints, plus a sparse background grid.
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .slic import grid_seeds, slic_from_seeds


def to_gray(img_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)


def detect_sift(gray: np.ndarray, n_features: int = 0, mask: np.ndarray | None = None):
    """SIFT keypoints, optionally inside a mask."""
    sift = cv2.SIFT_create(nfeatures=int(n_features))
    m = None
    if mask is not None and not mask.all():
        m = cv2.erode(mask.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    return list(sift.detect(gray, m))


def _thin_seeds(points: np.ndarray, min_dist: float, n_fixed: int) -> np.ndarray:
    """Keep the first n_fixed points; drop later points closer than min_dist."""
    if len(points) == 0:
        return points
    kept = list(points[:n_fixed])
    tree = cKDTree(np.array(kept)) if kept else None
    extra = []
    for p in points[n_fixed:]:
        if tree is not None and tree.query(p)[0] < min_dist:
            continue
        if extra and np.min(np.hypot(*(np.array(extra) - p).T)) < min_dist:
            continue
        extra.append(p)
    pts = np.array(kept + extra) if (kept or extra) else np.zeros((0, 2))
    return pts.reshape(-1, 2)


def lf_seeds(shape_hw: Tuple[int, int], keypoints, cfg, rng: np.random.Generator):
    """Returns (seeds (y, x), spacings, anchors, number of grid seeds)."""
    h, w = shape_hw
    grid, S_grid = grid_seeds(shape_hw, cfg.LF_BG_GRID_SUPERPIXELS)
    anchors = np.array([[kp.pt[1], kp.pt[0]] for kp in keypoints], dtype=np.float64).reshape(-1, 2)
    if len(anchors):
        # Gaussian samples around the keypoints
        sigma = cfg.LF_SIGMA_FRAC * float(np.hypot(h, w))
        idx = rng.integers(0, len(anchors), size=int(cfg.LF_N_SEEDS))
        gauss = anchors[idx] + rng.normal(0.0, sigma, size=(len(idx), 2))
        gauss[:, 0] = np.clip(gauss[:, 0], 0, h - 1)
        gauss[:, 1] = np.clip(gauss[:, 1], 0, w - 1)
    else:
        gauss = np.zeros((0, 2))

    # Remove grid seeds inside the dense feature area
    if len(gauss):
        d_grid, _ = cKDTree(gauss).query(grid)
        grid = grid[d_grid > S_grid / 2]
    seeds = _thin_seeds(np.concatenate([grid, gauss]), cfg.LF_MIN_SEED_DIST, len(grid))

    # Local spacing = distance to nearest other seed
    if len(seeds) > 1:
        d, _ = cKDTree(seeds).query(seeds, k=2)
        S = np.clip(d[:, 1], cfg.LF_S_MIN, S_grid)
    else:
        S = np.full(len(seeds), S_grid)
    return seeds, S, anchors, len(grid)


def lf_slic(img_rgb: np.ndarray, cfg, rng: np.random.Generator | None = None,
            keypoints=None, fov: np.ndarray | None = None) -> Tuple[np.ndarray, Dict]:
    """LF-SLIC superpixels; returns (labels, info)."""
    if rng is None:
        rng = np.random.default_rng(cfg.SEED)
    gray = to_gray(img_rgb)
    if keypoints is None:
        keypoints = detect_sift(gray, cfg.SIFT_N_FEATURES, fov)
    seeds, S, anchors, n_grid = lf_seeds(gray.shape, keypoints, cfg, rng)
    labels = slic_from_seeds(img_rgb, seeds, S, cfg.SLIC_COMPACTNESS,
                             cfg.SLIC_MAX_ITER, cfg.SLIC_MIN_SIZE)
    info = {"seeds": seeds, "spacings": S, "anchors": anchors,
            "n_grid_seeds": n_grid, "keypoints": keypoints_to_array(keypoints),
            "n_superpixels": int(labels.max()) + 1}
    return labels, info


def keypoints_to_array(keypoints) -> np.ndarray:
    """KeyPoint list to an N x 6 array (picklable)."""
    return np.array([[k.pt[0], k.pt[1], k.size, k.angle, k.response, k.octave]
                     for k in keypoints], dtype=np.float64).reshape(-1, 6)


def array_to_keypoints(arr: np.ndarray):
    return [cv2.KeyPoint(float(x), float(y), float(s), float(a), float(r), int(o))
            for x, y, s, a, r, o in np.asarray(arr).reshape(-1, 6)]


def grid_slic(img_rgb: np.ndarray, cfg) -> Tuple[np.ndarray, Dict]:
    """Regular-grid SLIC baseline."""
    seeds, S = grid_seeds(img_rgb.shape[:2], cfg.GRID_N_SUPERPIXELS)
    labels = slic_from_seeds(img_rgb, seeds, S, cfg.SLIC_COMPACTNESS,
                             cfg.SLIC_MAX_ITER, cfg.SLIC_MIN_SIZE)
    info = {"seeds": seeds, "spacings": np.full(len(seeds), S), "anchors": np.zeros((0, 2)),
            "n_grid_seeds": len(seeds), "keypoints": np.zeros((0, 6)),
            "n_superpixels": int(labels.max()) + 1}
    return labels, info
