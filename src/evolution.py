# Lesion change in mm on simulated follow-up pairs (grow lesion, re-capture, register, compare).
from __future__ import annotations

from typing import Dict

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from .distortions import warp_full
from .metrics import matching_precision_recall
from .registration import (keypoint_mask, register_pair, spsift_support, warp)
from .segment import segment_image

CATEGORIES = ("No change", "Short time", "Mid/large time")


# Diameter
def feret_diameter(mask: np.ndarray) -> float:
    """Maximum caliper diameter in pixels."""
    if mask is None or not mask.any():
        return 0.0
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.vstack([c.reshape(-1, 2) for c in cnts]).astype(np.float64)
    if len(pts) < 3:
        return float(np.sqrt(mask.sum() * 4 / np.pi))
    try:
        pts = pts[ConvexHull(pts).vertices]
    except QhullError:
        pass
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    return float(d.max()) + 1.0                     # +1 for pixel extent


def equivalent_diameter(mask: np.ndarray) -> float:
    return float(np.sqrt(4.0 * mask.sum() / np.pi))


def diameter_px(mask: np.ndarray, method: str = "feret") -> float:
    return feret_diameter(mask) if method == "feret" else equivalent_diameter(mask)


# Follow-up simulation
def simulate_growth(img: np.ndarray, mask: np.ndarray, growth_mm: float, cfg,
                    darken: float = 1.0):
    """Grow the lesion diameter by growth_mm; returns (image, mask)."""
    if growth_mm <= 0 and darken >= 1.0:
        return img.copy(), mask.copy()
    d_px = max(diameter_px(mask, cfg.DIAMETER_METHOD), 1.0)
    s = (d_px + growth_mm / cfg.MM_PER_PIXEL) / d_px
    cy, cx = ndimage.center_of_mass(mask)
    A = cv2.getRotationMatrix2D((float(cx), float(cy)), 0.0, float(s))
    h, w = mask.shape
    big = cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    big_mask = cv2.warpAffine(mask.astype(np.uint8) * 255, A, (w, h),
                              flags=cv2.INTER_NEAREST) > 127
    big = big.astype(np.float64)
    if darken < 1.0:
        big[big_mask] *= darken
    # Soft blend of grown lesion into the skin
    alpha = cv2.GaussianBlur(big_mask.astype(np.float64),
                             (0, 0), max(cfg.FEATHER_PX, 1) / 2.0)[..., None]
    alpha = np.maximum(alpha, big_mask[..., None].astype(np.float64))
    out = alpha * big + (1 - alpha) * img.astype(np.float64)
    return np.clip(out, 0, 255).astype(np.uint8), big_mask | mask


def capture_transform(shape_hw, rng, cfg) -> np.ndarray:
    """Random rotation, scale and shift."""
    h, w = shape_hw
    ang = rng.uniform(-cfg.EVO_ROT_DEG, cfg.EVO_ROT_DEG)
    s = rng.uniform(*cfg.EVO_SCALE_RANGE)
    A = cv2.getRotationMatrix2D((w / 2, h / 2), ang, s)
    A[:, 2] += rng.uniform(-cfg.EVO_SHIFT_FRAC, cfg.EVO_SHIFT_FRAC, 2) * np.array([w, h])
    return np.vstack([A, [0, 0, 1]])


def growth_for(category: str, rng, cfg):
    """Growth in mm and darkening factor for a category."""
    if category == "No change":
        return 0.0, 1.0
    if category == "Short time":
        return rng.uniform(*cfg.SHORT_GROWTH_MM), 1.0
    return rng.uniform(*cfg.LONG_GROWTH_MM), cfg.LONG_DARKEN


def make_pair(img: np.ndarray, gt: np.ndarray, category: str, rng, cfg) -> Dict:
    """Original image and simulated follow-up; H_gt maps I1 to I2."""
    growth, darken = growth_for(category, rng, cfg)
    grown, grown_mask = simulate_growth(img, gt, growth, cfg, darken)
    H = capture_transform(img.shape[:2], rng, cfg)
    img2, H_gt = warp_full(grown, H, cfg.FILL_VALUE)
    gain = rng.uniform(*cfg.EVO_LIGHT_GAIN_RANGE)
    valid2, _ = warp_full(np.ones(img.shape[:2], bool), H, nearest=True)
    img2 = np.clip(img2.astype(np.float64) * np.where(valid2[..., None], gain, 1.0),
                   0, 255).astype(np.uint8)
    mask2, _ = warp_full(grown_mask, H, nearest=True)
    m = cfg.DIAMETER_METHOD
    gt_change = (diameter_px(grown_mask, m) - diameter_px(gt, m)) * cfg.MM_PER_PIXEL
    return {"category": category, "img1": img, "gt1": gt, "gt1_grown": grown_mask,
            "img2": img2, "gt2": mask2,
            "valid2": valid2, "H_gt": H_gt, "growth_mm": growth, "gt_change_mm": gt_change}


# Pair evaluation
def evaluate_pair(pair: Dict, cfg, method: str = "sp-sift", rng=None,
                  keep_images: bool = False) -> Dict:
    """Segment both images, register I2 to I1, measure diameter change."""
    if rng is None:
        rng = np.random.default_rng(cfg.SEED)
    img1, img2 = pair["img1"], pair["img2"]
    m1, prep1, _ = segment_image(img1, cfg, rng=np.random.default_rng(cfg.SEED))
    m2, prep2, _ = segment_image(img2, cfg, rng=np.random.default_rng(cfg.SEED),
                                 valid=pair["valid2"])
    sup1 = spsift_support(img1, cfg, segmentation=(m1, prep1))
    sup2 = spsift_support(img2, cfg, valid=pair["valid2"], segmentation=(m2, prep2))
    reg = register_pair(img1, img2, cfg, method,
                        labels_fixed=sup1["regions"], labels_moving=sup2["regions"],
                        mask_fixed=keypoint_mask(sup1["fov"], None),
                        mask_moving=keypoint_mask(sup2["fov"], pair["valid2"]), rng=rng)
    meth = cfg.DIAMETER_METHOD
    mm = cfg.MM_PER_PIXEL
    d1 = diameter_px(m1, meth) * mm
    out = {"category": pair["category"], "gt_change_mm": pair["gt_change_mm"],
           "growth_mm": pair["growth_mm"], "n_matches": reg["n_matches"],
           "n_inliers": reg["n_inliers"], "model": reg["model"],
           "registered": reg["H"] is not None}

    # Correct matches under the known transform
    if reg["n_matches"]:
        p1 = np.array([k.pt for k in reg["kp_fixed"]])
        p2 = np.array([k.pt for k in reg["kp_moving"]])
        mt = reg["matches"][:, ::-1]                              # (fixed, moving)
        pr = matching_precision_recall(p1, p2, mt, pair["H_gt"], img2.shape[:2],
                                       cfg.MATCH_TOL_PX)
        out["n_correct_matches"] = pr["tp"]
    else:
        out["n_correct_matches"] = 0

    # Change with the estimated transform
    if reg["H"] is not None:
        m2_reg = warp(m2, reg["H"], img1.shape[:2], nearest=True)
        est = diameter_px(m2_reg, meth) * mm - d1
    else:
        m2_reg = None
        est = np.nan
    out["est_change_mm"] = est
    out["eps_mm"] = abs(est - pair["gt_change_mm"]) if np.isfinite(est) else np.nan

    # Change with the true transform (segmentation error only)
    m2_true = warp(m2, np.linalg.inv(pair["H_gt"]), img1.shape[:2], nearest=True)
    est_true = diameter_px(m2_true, meth) * mm - d1
    out["est_change_trueH_mm"] = est_true
    out["eps_trueH_mm"] = abs(est_true - pair["gt_change_mm"])

    # Change without registration
    est_noreg = diameter_px(m2, meth) * mm - d1
    out["est_change_noreg_mm"] = est_noreg
    out["eps_noreg_mm"] = abs(est_noreg - pair["gt_change_mm"])

    if keep_images:
        out.update({"mask1": m1, "mask2": m2, "mask2_registered": m2_reg, "reg": reg,
                    "img1": img1, "img2": img2, "gt1": pair["gt1"], "gt2": pair["gt2"]})
    return out
