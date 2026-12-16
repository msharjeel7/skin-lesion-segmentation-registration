# Segmentation metrics (Jaccard, Dice, accuracy) and matching precision / recall.
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.spatial import cKDTree


def confusion(pred: np.ndarray, gt: np.ndarray):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = np.count_nonzero(pred & gt)
    tn = np.count_nonzero(~pred & ~gt)
    fp = np.count_nonzero(pred & ~gt)
    fn = np.count_nonzero(~pred & gt)
    return tp, tn, fp, fn


def segmentation_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    tp, tn, fp, fn = confusion(pred, gt)
    union = tp + fp + fn
    return {
        "jaccard": tp / union if union else 1.0,
        "dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0,
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "sensitivity": tp / (tp + fn) if (tp + fn) else 1.0,
        "specificity": tn / (tn + fp) if (tn + fp) else 1.0,
    }


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a homography to N x 2 (x, y) points."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts
    hom = np.concatenate([pts, np.ones((len(pts), 1))], 1) @ H.T
    return hom[:, :2] / hom[:, 2:3]


def matching_precision_recall(pts1: np.ndarray, pts2: np.ndarray, matches: np.ndarray,
                              H_gt: np.ndarray, shape2_hw, tol: float) -> Dict[str, float]:
    """Match is correct if within tol px of the true projection."""
    pts1 = np.asarray(pts1, dtype=np.float64).reshape(-1, 2)
    pts2 = np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
    matches = np.asarray(matches, dtype=np.int64).reshape(-1, 2)
    h2, w2 = shape2_hw
    proj = project(H_gt, pts1)
    inside = (proj[:, 0] >= 0) & (proj[:, 0] < w2) & (proj[:, 1] >= 0) & (proj[:, 1] < h2)

    # Keypoints that have a true partner in image 2
    has_corr = np.zeros(len(pts1), dtype=bool)
    if len(pts2) and inside.any():
        d, _ = cKDTree(pts2).query(proj[inside])
        has_corr[np.flatnonzero(inside)] = d <= tol

    if len(matches):
        err = np.linalg.norm(proj[matches[:, 0]] - pts2[matches[:, 1]], axis=1)
        correct = err <= tol
    else:
        correct = np.zeros(0, dtype=bool)
    tp = int(len(np.unique(matches[correct, 0]))) if len(matches) else 0
    fp = int(len(matches) - correct.sum())
    n_corr = int(has_corr.sum())
    fn = max(n_corr - tp, 0)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "n_matches": int(len(matches)), "n_correspondences": n_corr,
        "precision": tp / (tp + fp) if (tp + fp) else np.nan,
        "recall": tp / (tp + fn) if (tp + fn) else np.nan,
    }


def corner_error(H_est, H_gt, shape1_hw) -> float:
    """Mean corner distance (px) between estimated and true H."""
    if H_est is None:
        return np.nan
    h, w = shape1_hw
    c = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    return float(np.linalg.norm(project(H_est, c) - project(H_gt, c), axis=1).mean())
