# Full segmentation: LF-SLIC, N0/L0, mean shift + Grubbs, Hough artifacts, post-processing.
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, Optional

import cv2
import numpy as np
from scipy import ndimage

from .artifacts import detect_artifacts, remove_artifact_superpixels
from .data import resize_image, resize_mask
from .labeling import (SuperpixelGraph, build_graph, label_superpixels,
                       mask_from_superpixels, postprocess)
from .lf_slic import grid_slic, lf_slic
from .preprocess import fov_mask, shading_correction


@dataclass
class Prepared:
    image: np.ndarray            # Working-scale RGB
    labels: np.ndarray           # Superpixel map
    graph: SuperpixelGraph
    sp_info: Dict
    artifacts: Optional[Dict]
    orig_shape: tuple
    scale: float
    mode: str
    extra: Dict = field(default_factory=dict)


def resolve_alpha(cfg) -> float:
    """Tuned alpha if available, else cfg.ALPHA."""
    if cfg.USE_TUNED_ALPHA and cfg.TUNED_ALPHA_FILE.exists():
        try:
            return float(json.loads(cfg.TUNED_ALPHA_FILE.read_text())["best_alpha"])
        except (KeyError, ValueError, json.JSONDecodeError):
            pass
    return float(cfg.ALPHA)


def prepare(img_rgb: np.ndarray, cfg, mode: str = "lf", rng=None,
            scale: Optional[float] = None, valid: Optional[np.ndarray] = None) -> Prepared:
    """Expensive steps done once: superpixels, graph, artifact detection."""
    scale = cfg.PROCESS_SCALE if scale is None else scale
    work = resize_image(img_rgb, scale)
    if rng is None:
        rng = np.random.default_rng(cfg.SEED)
    valid_w = None if valid is None else resize_mask(valid, work.shape[:2])
    fov = fov_mask(work, cfg, valid_w)
    corrected = shading_correction(work, fov, cfg)
    if mode == "lf":
        labels, info = lf_slic(corrected, cfg, rng, fov=fov)
    elif mode == "grid":
        labels, info = grid_slic(corrected, cfg)
    else:
        raise ValueError(f"unknown superpixel mode {mode!r}")
    graph = build_graph(labels, corrected, fov, cfg.VIGNETTE_SP_FRACTION, cfg.MS_SPATIAL_WEIGHT)
    arts = detect_artifacts(corrected, cfg) if cfg.REMOVE_ARTIFACTS else None
    return Prepared(work, labels, graph, info, arts, img_rgb.shape[:2], scale, mode,
                    extra={"fov": fov, "corrected": corrected})


def boundary_contrast(mask: np.ndarray, lab: np.ndarray, fov: np.ndarray, band: int) -> float:
    """Lab colour difference between inner and outer boundary bands."""
    k = np.ones((2 * band + 1, 2 * band + 1), np.uint8)
    m8 = mask.astype(np.uint8)
    inner = mask & ~(cv2.erode(m8, k) > 0)
    outer = (cv2.dilate(m8, k) > 0) & ~mask & fov
    if not inner.any() or not outer.any():
        return -np.inf
    return float(np.linalg.norm(lab[inner].mean(0) - lab[outer].mean(0)))


def select_iteration(prep: Prepared, history, cfg):
    """Earliest iteration whose boundary contrast reaches CONTRAST_SELECT_FRAC of the maximum."""
    fov = prep.extra["fov"]
    if "lab" not in prep.extra:
        prep.extra["lab"] = cv2.cvtColor(prep.extra["corrected"], cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = prep.extra["lab"]
    min_px = cfg.MIN_LESION_FRACTION * fov.sum()
    scores = []
    for h in history:
        m = postprocess(mask_from_superpixels(prep.labels, ~h["in_N"]) & fov,
                        cfg.KEEP_LARGEST_COMPONENT, cfg.FILL_HOLES)
        scores.append(boundary_contrast(m, lab, fov, cfg.CONTRAST_BAND_PX)
                      if m.sum() >= min_px else -np.inf)
    scores = np.array(scores)
    ok = np.isfinite(scores)
    if not ok.any():
        return len(history) - 1, scores
    # Later iterations keep only the dark core, so stop at the first one close to the best contrast
    good = ok & (scores >= cfg.CONTRAST_SELECT_FRAC * scores[ok].max())
    return int(np.flatnonzero(good)[0]), scores


def label_prepared(prep: Prepared, cfg, alpha: float, remove_artifacts: Optional[bool] = None,
                   record_history: bool = False):
    """Labelling and artifact removal; returns (working-scale mask, details)."""
    if remove_artifacts is None:
        remove_artifacts = cfg.REMOVE_ARTIFACTS
    use_contrast = cfg.STOP_CRITERION == "contrast"
    sp_lesion, info = label_superpixels(prep.graph, alpha, cfg, record_history or use_contrast)
    if use_contrast and info["history"]:
        t, scores = select_iteration(prep, info["history"], cfg)
        sp_lesion = ~info["history"][t]["in_N"]
        info["selected_iteration"] = t
        info["contrast_scores"] = scores
    if not record_history:
        info["history"] = []
    sp_before = sp_lesion.copy()
    removed = np.zeros(0, dtype=int)
    if remove_artifacts and prep.artifacts is not None:
        sp_lesion, removed = remove_artifact_superpixels(
            prep.labels, sp_lesion, prep.artifacts["mask"], cfg.ARTIFACT_MIN_FRACTION)
    raw = mask_from_superpixels(prep.labels, sp_lesion) & prep.extra["fov"]
    mask = postprocess(raw, cfg.KEEP_LARGEST_COMPONENT, cfg.FILL_HOLES)
    details = {"sp_lesion": sp_lesion, "sp_lesion_before_artifacts": sp_before,
               "artifact_superpixels": removed, "raw_mask": raw,
               "mask_before_artifacts": postprocess(mask_from_superpixels(prep.labels, sp_before),
                                                    cfg.KEEP_LARGEST_COMPONENT, cfg.FILL_HOLES),
               **info}
    return mask, details


def to_original(mask_work: np.ndarray, orig_shape) -> np.ndarray:
    return resize_mask(mask_work, orig_shape)


def segment_image(img_rgb: np.ndarray, cfg, alpha: Optional[float] = None, mode: str = "lf",
                  rng=None, remove_artifacts: Optional[bool] = None,
                  scale: Optional[float] = None, record_history: bool = False,
                  valid: Optional[np.ndarray] = None):
    """Full pipeline; returns (full-resolution mask, prep, details)."""
    alpha = resolve_alpha(cfg) if alpha is None else alpha
    prep = prepare(img_rgb, cfg, mode, rng, scale, valid)
    mask_w, details = label_prepared(prep, cfg, alpha, remove_artifacts, record_history)
    details["mask_work"] = mask_w
    return to_original(mask_w, prep.orig_shape), prep, details


# Otsu baseline
def otsu_segment(img_rgb: np.ndarray, cfg) -> np.ndarray:
    work = resize_image(img_rgb, cfg.PROCESS_SCALE)
    gray = cv2.GaussianBlur(cv2.cvtColor(work, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = th > 0
    lab, n = ndimage.label(mask)
    if n:
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        inner = mask & ~np.isin(lab, border[border > 0])
        if inner.sum() > 0.01 * mask.size:      # Lesion assumed inside the image
            mask = inner
    mask = postprocess(mask, True, True)
    return to_original(mask, img_rgb.shape[:2])
