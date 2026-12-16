# SLIC superpixels with custom seeds; each seed has its own spacing S_k.
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.color import rgb2lab
from skimage.measure import label as cc_label


# Seeds
def grid_seeds(shape_hw: Tuple[int, int], n_superpixels: int) -> Tuple[np.ndarray, float]:
    """Regular grid seeds (y, x) and spacing S."""
    h, w = shape_hw
    S = max(2.0, float(np.sqrt(h * w / max(1, n_superpixels))))
    ys = np.arange(S / 2, h, S)
    xs = np.arange(S / 2, w, S)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([yy.ravel(), xx.ravel()], axis=1).astype(np.float64), S


def gradient_magnitude(lab: np.ndarray) -> np.ndarray:
    """SLIC gradient on CIELAB."""
    p = np.pad(lab, ((1, 1), (1, 1), (0, 0)), mode="edge")
    gx = p[1:-1, 2:] - p[1:-1, :-2]
    gy = p[2:, 1:-1] - p[:-2, 1:-1]
    return (gx ** 2).sum(-1) + (gy ** 2).sum(-1)


def perturb_seeds(seeds: np.ndarray, grad: np.ndarray) -> np.ndarray:
    """Move each seed to the lowest gradient in its 3x3 window."""
    h, w = grad.shape
    out = seeds.copy()
    for i, (y, x) in enumerate(seeds):
        yi, xi = int(round(y)), int(round(x))
        y0, y1 = max(0, yi - 1), min(h, yi + 2)
        x0, x1 = max(0, xi - 1), min(w, xi + 2)
        win = grad[y0:y1, x0:x1]
        dy, dx = np.unravel_index(np.argmin(win), win.shape)
        out[i] = (y0 + dy, x0 + dx)
    return out


# Connectivity
def enforce_connectivity(labels: np.ndarray, min_size: int) -> np.ndarray:
    """Make each superpixel connected; merge small fragments into neighbours."""
    comp = cc_label(labels + 1, connectivity=1, background=0)
    n_comp = int(comp.max())
    sizes = np.bincount(comp.ravel(), minlength=n_comp + 1)
    comp_lab = np.zeros(n_comp + 1, dtype=np.int64)
    comp_lab[comp.ravel()] = labels.ravel()

    # Keep the largest fragment of each label
    keep = np.zeros(n_comp + 1, dtype=bool)
    order = np.argsort(-sizes[1:]) + 1
    seen = set()
    for c in order:
        lab_c = int(comp_lab[c])
        if lab_c not in seen:
            seen.add(lab_c)
            keep[c] = sizes[c] >= min_size
    orphans = [c for c in range(1, n_comp + 1) if not keep[c]]
    if orphans:
        objs = ndimage.find_objects(comp)
        h, w = comp.shape
        struct = np.ones((3, 3), dtype=bool)
        for c in sorted(orphans, key=lambda c: sizes[c]):
            sl = objs[c - 1]
            if sl is None:
                continue
            y0, y1 = max(0, sl[0].start - 1), min(h, sl[0].stop + 1)
            x0, x1 = max(0, sl[1].start - 1), min(w, sl[1].stop + 1)
            sub = comp[y0:y1, x0:x1]
            me = sub == c
            if not me.any():
                continue   # Already merged
            ring = ndimage.binary_dilation(me, structure=struct) & ~me
            neigh = sub[ring]
            neigh = neigh[neigh != c]
            if neigh.size == 0:
                continue
            target = np.bincount(neigh).argmax()
            comp[comp == c] = target
    _, inv = np.unique(comp, return_inverse=True)
    return inv.reshape(labels.shape).astype(np.int32)


# SLIC with custom seeds
def slic_from_seeds(img_rgb: np.ndarray, seeds: np.ndarray, spacings,
                    compactness: float = 10.0, max_iter: int = 10,
                    min_size: int = 8, perturb: bool = True,
                    lab: np.ndarray | None = None) -> np.ndarray:
    """SLIC from (y, x) seeds and spacings; returns the label map."""
    if lab is None:
        lab = rgb2lab(img_rgb).astype(np.float32)
    h, w = lab.shape[:2]
    seeds = np.asarray(seeds, dtype=np.float64).reshape(-1, 2)
    if len(seeds) == 0:
        return np.zeros((h, w), dtype=np.int32)
    S = np.broadcast_to(np.asarray(spacings, dtype=np.float64), (len(seeds),)).copy()
    S = np.maximum(S, 1.0)
    if perturb:
        seeds = perturb_seeds(seeds, gradient_magnitude(lab))

    K = len(seeds)
    yi = np.clip(np.round(seeds[:, 0]).astype(int), 0, h - 1)
    xi = np.clip(np.round(seeds[:, 1]).astype(int), 0, w - 1)
    centers = np.concatenate([seeds, lab[yi, xi].astype(np.float64)], axis=1)  # Order: y, x, L, a, b
    m2 = float(compactness) ** 2
    flat_lab = lab.reshape(-1, 3).astype(np.float64)
    ys_all = np.repeat(np.arange(h), w).astype(np.float64)
    xs_all = np.tile(np.arange(w), h).astype(np.float64)

    labels = np.full((h, w), -1, dtype=np.int64)
    for _ in range(max_iter):
        dist = np.full((h, w), np.inf, dtype=np.float64)
        labels.fill(-1)
        for k in range(K):
            # Assign pixels in a 2S window to the closest centre
            cy, cx = centers[k, 0], centers[k, 1]
            r = int(np.ceil(2.0 * S[k]))
            y0, y1 = max(0, int(cy) - r), min(h, int(cy) + r + 1)
            x0, x1 = max(0, int(cx) - r), min(w, int(cx) + r + 1)
            if y0 >= y1 or x0 >= x1:
                continue
            patch = lab[y0:y1, x0:x1]
            dc2 = ((patch - centers[k, 2:].astype(np.float32)) ** 2).sum(-1)
            yy = (np.arange(y0, y1) - cy)[:, None] ** 2
            xx = (np.arange(x0, x1) - cx)[None, :] ** 2
            D = dc2 + (yy + xx) * (m2 / (S[k] * S[k]))
            sub_d = dist[y0:y1, x0:x1]
            better = D < sub_d
            sub_d[better] = D[better]
            labels[y0:y1, x0:x1][better] = k

        # Unassigned pixels go to the nearest centre
        un = labels < 0
        if un.any():
            tree = cKDTree(centers[:, :2])
            _, nn = tree.query(np.argwhere(un))
            labels[un] = nn

        # Update centres
        flat = labels.ravel()
        cnt = np.bincount(flat, minlength=K).astype(np.float64)
        valid = cnt > 0
        new = centers.copy()
        new[valid, 0] = np.bincount(flat, ys_all, K)[valid] / cnt[valid]
        new[valid, 1] = np.bincount(flat, xs_all, K)[valid] / cnt[valid]
        for c in range(3):
            new[valid, 2 + c] = np.bincount(flat, flat_lab[:, c], K)[valid] / cnt[valid]
        shift = np.abs(new[:, :2] - centers[:, :2]).max() if K else 0.0
        centers = new
        if shift < 0.25:
            break

    return enforce_connectivity(labels.astype(np.int32), int(min_size))


def grid_slic(img_rgb: np.ndarray, n_superpixels: int, compactness: float = 10.0,
              max_iter: int = 10, min_size: int = 8):
    """Original grid SLIC; returns (labels, seeds, S)."""
    seeds, S = grid_seeds(img_rgb.shape[:2], n_superpixels)
    labels = slic_from_seeds(img_rgb, seeds, S, compactness, max_iter, min_size)
    return labels, seeds, S


def superpixel_stats(labels: np.ndarray, img_rgb: np.ndarray):
    """Centroid (y, x), mean RGB and size of each superpixel."""
    n = int(labels.max()) + 1
    flat = labels.ravel()
    h, w = labels.shape
    cnt = np.bincount(flat, minlength=n).astype(np.float64)
    cnt_safe = np.maximum(cnt, 1)
    ys = np.repeat(np.arange(h), w).astype(np.float64)
    xs = np.tile(np.arange(w), h).astype(np.float64)
    cy = np.bincount(flat, ys, n) / cnt_safe
    cx = np.bincount(flat, xs, n) / cnt_safe
    rgb = img_rgb.reshape(-1, 3).astype(np.float64)
    col = np.stack([np.bincount(flat, rgb[:, c], n) / cnt_safe for c in range(3)], axis=1)
    return np.stack([cy, cx], axis=1), col, cnt
