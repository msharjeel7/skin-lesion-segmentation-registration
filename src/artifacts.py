# Hair and bubble removal with the Hough transform (lines, circles, ellipses).
from __future__ import annotations

from typing import Dict

import cv2
import numpy as np


def _hair_map(gray: np.ndarray, cfg) -> np.ndarray:
    # Black-hat highlights thin dark structures (hair).
    k = int(cfg.HAIR_BLACKHAT_KERNEL) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    return ((bh > cfg.HAIR_BLACKHAT_THRESH) * 255).astype(np.uint8)


def detect_lines(gray: np.ndarray, cfg):
    """Hair as straight lines (probabilistic Hough)."""
    hair = _hair_map(gray, cfg)
    h, w = gray.shape
    min_len = max(5, int(cfg.HOUGH_LINE_MIN_LEN_FRAC * min(h, w)))
    lines = cv2.HoughLinesP(hair, 1, np.pi / 180, int(cfg.HOUGH_LINE_THRESHOLD),
                            minLineLength=min_len, maxLineGap=int(cfg.HOUGH_LINE_MAX_GAP))
    lines = np.zeros((0, 4), dtype=int) if lines is None else lines.reshape(-1, 4)
    mask = np.zeros_like(gray)
    for x1, y1, x2, y2 in lines:
        cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, int(cfg.LINE_THICKNESS))
    # Keep only real hair pixels on the line
    mask = cv2.bitwise_and(mask, cv2.dilate(hair, np.ones((3, 3), np.uint8)))
    return lines, mask > 0, hair > 0


def detect_circles(gray: np.ndarray, cfg):
    """Bubbles as circles (circular Hough)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 1.5)
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=cfg.HOUGH_CIRCLE_DP,
                               minDist=2 * cfg.CIRCLE_MIN_R, param1=cfg.HOUGH_CIRCLE_PARAM1,
                               param2=cfg.HOUGH_CIRCLE_PARAM2,
                               minRadius=int(cfg.CIRCLE_MIN_R), maxRadius=int(cfg.CIRCLE_MAX_R))
    circles = np.zeros((0, 3)) if circles is None else circles.reshape(-1, 3)
    mask = np.zeros_like(gray)
    for x, y, r in circles:
        cv2.circle(mask, (int(round(x)), int(round(y))), int(round(r)), 255, 3)
    return circles, mask > 0


def detect_ellipses(gray: np.ndarray, cfg):
    """Bubbles as ellipses (ellipse fit on closed edge contours)."""
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.5), 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    found = []
    mask = np.zeros_like(gray)
    for c in contours:
        if len(c) < 20:
            continue
        (cx, cy), (a, b), ang = cv2.fitEllipse(c)
        major, minor = max(a, b), min(a, b)
        if minor < cfg.ELLIPSE_MIN_AXIS or major > cfg.ELLIPSE_MAX_AXIS or minor <= 0:
            continue
        if major / minor > cfg.ELLIPSE_MAX_ASPECT:
            continue
        # Contour must be closed
        if np.hypot(*(c[0, 0] - c[-1, 0])) > 3:
            continue
        outline = np.zeros_like(gray)
        cv2.ellipse(outline, ((cx, cy), (a, b), ang), 255, 3)
        pts = c.reshape(-1, 2)
        on = outline[np.clip(pts[:, 1], 0, gray.shape[0] - 1),
                     np.clip(pts[:, 0], 0, gray.shape[1] - 1)] > 0
        if on.mean() >= cfg.ELLIPSE_FIT_FRACTION:
            found.append(((cx, cy), (a, b), ang))
            cv2.ellipse(mask, ((cx, cy), (a, b), ang), 255, 3)
    return found, mask > 0


def detect_artifacts(img_rgb: np.ndarray, cfg) -> Dict:
    """All artifact detections and their combined mask."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    lines, line_mask, hair_map = detect_lines(gray, cfg)
    if cfg.DETECT_CIRCLES:
        circles, circle_mask = detect_circles(gray, cfg)
    else:
        circles, circle_mask = np.zeros((0, 3)), np.zeros_like(line_mask)
    if cfg.DETECT_ELLIPSES:
        ellipses, ellipse_mask = detect_ellipses(gray, cfg)
    else:
        ellipses, ellipse_mask = [], np.zeros_like(line_mask)
    return {"lines": lines, "circles": circles, "ellipses": ellipses,
            "line_mask": line_mask, "circle_mask": circle_mask,
            "ellipse_mask": ellipse_mask, "hair_map": hair_map,
            "mask": line_mask | circle_mask | ellipse_mask}


def remove_artifact_superpixels(labels: np.ndarray, sp_lesion: np.ndarray,
                                artifact_mask: np.ndarray, min_fraction: float):
    """Move lesion superpixels with enough artifact pixels to N."""
    n = len(sp_lesion)
    flat = labels.ravel()
    total = np.bincount(flat, minlength=n).astype(np.float64)
    art = np.bincount(flat, artifact_mask.ravel().astype(np.float64), minlength=n)
    frac = art / np.maximum(total, 1)
    removed = sp_lesion & (frac >= min_fraction)
    return sp_lesion & ~removed, np.flatnonzero(removed)
