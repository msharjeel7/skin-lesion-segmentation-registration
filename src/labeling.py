# Superpixel labelling: N0 = border superpixels, then mean shift + Grubbs' test moves skin from L to N.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
from scipy import ndimage, stats

from .slic import superpixel_stats


@dataclass
class SuperpixelGraph:
    labels: np.ndarray          # H x W superpixel map
    n: int                      # Number of superpixels
    centroids: np.ndarray       # J x 2 (y, x)
    colors: np.ndarray          # J x 3 mean RGB
    sizes: np.ndarray           # Pixels per superpixel
    features: np.ndarray        # J x 5 (x, y, R, G, B)
    neighbors: List[np.ndarray] # 8-connected neighbours
    pairs: np.ndarray           # Unique neighbour pairs
    bw: float                   # Largest 5-D distance between neighbours
    border: np.ndarray          # Touches image or FOV border (N0)
    vignette: np.ndarray        # Outside the field of view
    extra: Dict = field(default_factory=dict)


def adjacency_pairs(labels: np.ndarray) -> np.ndarray:
    """Unique (a, b) pairs of 8-connected superpixels, a < b."""
    a = [labels[:, :-1], labels[:-1, :], labels[:-1, :-1], labels[:-1, 1:]]
    b = [labels[:, 1:], labels[1:, :], labels[1:, 1:], labels[1:, :-1]]
    p = np.concatenate([np.stack([x.ravel(), y.ravel()], 1) for x, y in zip(a, b)])
    p = p[p[:, 0] != p[:, 1]]
    p.sort(axis=1)
    return np.unique(p, axis=0)


def build_graph(labels: np.ndarray, img_rgb: np.ndarray, fov: np.ndarray | None = None,
                vignette_fraction: float = 0.5, spatial_weight: float = 1.0) -> SuperpixelGraph:
    """Superpixel features, neighbours, bandwidth and border set."""
    n = int(labels.max()) + 1
    cen, col, size = superpixel_stats(labels, img_rgb)
    feats = np.concatenate([cen[:, ::-1] * spatial_weight, col], axis=1)   # Order: x, y, R, G, B
    pairs = adjacency_pairs(labels)
    neighbors: List[list] = [[] for _ in range(n)]
    for a, b in pairs:
        neighbors[a].append(b)
        neighbors[b].append(a)
    neighbors = [np.array(sorted(set(v)), dtype=np.int64) for v in neighbors]

    # Superpixels outside the field of view
    vignette = np.zeros(n, dtype=bool)
    if fov is not None and not fov.all():
        out_frac = np.bincount(labels.ravel(), (~fov).ravel().astype(np.float64), n) / np.maximum(size, 1)
        vignette = out_frac >= vignette_fraction

    # N0: superpixels touching the image frame or the FOV border
    frame = np.zeros(n, dtype=bool)
    frame[np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))] = True
    border = frame & ~vignette
    for a, b in pairs:
        if vignette[a] and not vignette[b]:
            border[b] = True
        elif vignette[b] and not vignette[a]:
            border[a] = True

    valid_pairs = pairs[~vignette[pairs[:, 0]] & ~vignette[pairs[:, 1]]] if len(pairs) else pairs
    bw = float(np.linalg.norm(feats[valid_pairs[:, 0]] - feats[valid_pairs[:, 1]], axis=1).max()) \
        if len(valid_pairs) else 1.0
    return SuperpixelGraph(labels, n, cen, col, size, feats, neighbors, pairs, bw, border, vignette)


# Mean shift (flat kernel)
def mean_shift(X: np.ndarray, bandwidth: float, max_iter: int = 100) -> np.ndarray:
    """Cluster labels for the rows of X."""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if n == 1 or bandwidth <= 0:
        return np.arange(n)
    bw2 = bandwidth * bandwidth
    x2 = (X ** 2).sum(1)
    modes = X.copy()
    tol = 1e-3 * bandwidth
    for _ in range(max_iter):
        # Move each point to the mean of points within the bandwidth
        d2 = (modes ** 2).sum(1)[:, None] + x2[None, :] - 2.0 * modes @ X.T
        W = (d2 <= bw2).astype(np.float64)
        new = (W @ X) / np.maximum(W.sum(1, keepdims=True), 1.0)
        shift = np.sqrt(((new - modes) ** 2).sum(1)).max()
        modes = new
        if shift < tol:
            break
    # Merge modes closer than bandwidth / 2
    labels = np.full(n, -1, dtype=np.int64)
    c = 0
    merge2 = (bandwidth / 2.0) ** 2
    for i in range(n):
        if labels[i] >= 0:
            continue
        close = ((modes - modes[i]) ** 2).sum(1) <= merge2
        labels[close & (labels < 0)] = c
        c += 1
    return labels


# Grubbs' test
def merge_small_regions(X: np.ndarray, labels: np.ndarray, min_size: int) -> np.ndarray:
    """Merge regions smaller than min_size into the nearest region."""
    labels = labels.copy()
    if len(labels) < min_size:
        return np.zeros_like(labels)
    while True:
        ids, counts = np.unique(labels, return_counts=True)
        small = ids[counts < min_size]
        if len(small) == 0 or len(ids) == 1:
            break
        means = np.stack([X[labels == r].mean(0) for r in ids])
        r = small[np.argmin(counts[counts < min_size])]
        i = int(np.flatnonzero(ids == r)[0])
        d = np.linalg.norm(means - means[i], axis=1)
        d[i] = np.inf
        labels[labels == r] = ids[int(np.argmin(d))]
    _, inv = np.unique(labels, return_inverse=True)
    return inv


def grubbs_critical(M: int, alpha: float) -> float:
    """G_crit from the Student t-distribution (M >= 3)."""
    if M < 3:
        return np.inf
    t = stats.t.ppf(1.0 - alpha / (2.0 * M), M - 2)
    return (M - 1) / np.sqrt(M) * np.sqrt(t * t / (M - 2 + t * t))


def grubbs_statistic(region_colors: np.ndarray, color: np.ndarray,
                     form: str = "standard", sigma_floor: float = 0.0) -> float:
    """G = distance to region mean / region std (squared form squares the distance)."""
    mu = region_colors.mean(0)
    M = len(region_colors)
    sigma = max(np.sqrt(((region_colors - mu) ** 2).sum(1).sum() / max(M - 1, 1)),
                sigma_floor, 1e-6)
    d = float(np.linalg.norm(mu - color))
    return d * d / sigma if form == "squared" else d / sigma


# Iterative labelling
def label_superpixels(graph: SuperpixelGraph, alpha: float, cfg,
                      record_history: bool = False):
    """Returns (is_lesion per superpixel, info with optional iteration history)."""
    n = graph.n
    in_N = graph.border | graph.vignette
    bw_ms = graph.bw * cfg.MS_BANDWIDTH_SCALE
    history = []
    region_of = np.full(n, -1, dtype=np.int64)

    def cluster():
        # Group N into regions; vignette superpixels are excluded
        region_of.fill(-1)
        idx = np.flatnonzero(in_N & ~graph.vignette)
        lab = mean_shift(graph.features[idx], bw_ms, cfg.MS_MAX_ITER)
        if cfg.MERGE_SMALL_REGIONS:
            lab = merge_small_regions(graph.features[idx], lab, cfg.GRUBBS_MIN_REGION)
        region_of[idx] = lab

    cluster()
    if record_history:
        history.append({"iter": 0, "in_N": in_N.copy(), "region_of": region_of.copy()})

    it = 0
    for it in range(1, cfg.LABEL_MAX_ITER + 1):
        if cfg.RECLUSTER_EACH_ITER and it > 1:
            cluster()
        # Region statistics
        regions = {}
        for r in np.unique(region_of[region_of >= 0]):
            members = np.flatnonzero(region_of == r)
            M = len(members)
            if M < cfg.GRUBBS_MIN_REGION:
                continue
            if cfg.REQUIRE_ANCHORED_REGIONS and not graph.border[members].any():
                continue          # Region has no border superpixel
            cols = graph.colors[members]
            regions[r] = (cols, cols.mean(0), grubbs_critical(M, alpha))

        # Test each L superpixel against its neighbouring regions
        moved = []
        assigned_region = {}
        for q in np.flatnonzero(~in_N):
            neigh = graph.neighbors[q]
            regs = [r for r in np.unique(region_of[neigh]) if r >= 0 and r in regions]
            if not regs:
                continue
            if cfg.TEST_NEAREST_REGION_ONLY:
                regs = [min(regs, key=lambda r: np.linalg.norm(regions[r][1] - graph.colors[q]))]
            for r in regs:
                cols, _, gcrit = regions[r]
                if grubbs_statistic(cols, graph.colors[q], cfg.GRUBBS_FORM,
                                    cfg.SIGMA_FLOOR) <= gcrit:
                    moved.append(q)
                    assigned_region[q] = r
                    break
        if not moved:
            break
        moved = np.array(moved)
        in_N[moved] = True
        if not cfg.RECLUSTER_EACH_ITER:
            for q in moved:
                region_of[q] = assigned_region[q]
        if record_history:
            snap_regions = region_of.copy()
            if cfg.RECLUSTER_EACH_ITER:
                for q in moved:
                    snap_regions[q] = assigned_region[q]
            history.append({"iter": it, "in_N": in_N.copy(), "region_of": snap_regions})

    if record_history:
        cluster()
        history.append({"iter": it + 1, "in_N": in_N.copy(), "region_of": region_of.copy()})
    info = {"iterations": it, "bw": graph.bw, "bw_ms": bw_ms,
            "n_regions_final": int(region_of.max()) + 1 if (region_of >= 0).any() else 0,
            "history": history}
    return ~in_N, info


# Masks
def mask_from_superpixels(labels: np.ndarray, sp_lesion: np.ndarray) -> np.ndarray:
    return sp_lesion[labels]


def postprocess(mask: np.ndarray, keep_largest: bool = True, fill_holes: bool = True) -> np.ndarray:
    """Keep the largest component and fill holes."""
    mask = mask.astype(bool)
    if keep_largest and mask.any():
        lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
        if n > 1:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            mask = lab == sizes.argmax()
    if fill_holes:
        mask = ndimage.binary_fill_holes(mask)
    return mask
