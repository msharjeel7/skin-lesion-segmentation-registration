# Registration: detect and describe (SIFT, SURF, SP-SIFT), match, RANSAC homography, warp.
from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .lf_slic import to_gray
from .sp_sift import sp_sift_descriptors


def _fallback_order(cfg):
    first = cfg.SURF_FALLBACK.upper()
    return [first] + [n for n in ("KAZE", "AKAZE", "ORB") if n != first]


def _make_fallback(name: str, cfg):
    if name == "KAZE" and hasattr(cv2, "KAZE_create"):
        return cv2.KAZE_create(threshold=getattr(cfg, "KAZE_THRESHOLD", 1e-3))
    if name == "AKAZE" and hasattr(cv2, "AKAZE_create"):
        return cv2.AKAZE_create()
    if name == "ORB" and hasattr(cv2, "ORB_create"):
        return cv2.ORB_create(nfeatures=cfg.REG_SIFT_N_FEATURES)
    return None


def _surf_or_fallback(cfg):
    """SURF if available, else KAZE; returns (detector, name)."""
    try:
        return cv2.xfeatures2d.SURF_create(cfg.SURF_HESSIAN), "SURF"
    except (AttributeError, cv2.error):
        pass
    for name in _fallback_order(cfg):
        det = _make_fallback(name, cfg)
        if det is not None:
            return det, f"SURF->{name}"
    raise RuntimeError("No SURF substitute (KAZE/AKAZE/ORB) available in this OpenCV build")


def surf_name(cfg) -> str:
    return _surf_or_fallback(cfg)[1]


def region_map(lesion_mask: np.ndarray, fov: Optional[np.ndarray] = None) -> np.ndarray:
    """SP-SIFT regions: 0 = skin, 1 = lesion, 2 = outside FOV."""
    reg = lesion_mask.astype(np.int32)
    if fov is not None:
        reg[~fov] = 2
    return reg


def keypoint_mask(fov: Optional[np.ndarray], valid: Optional[np.ndarray], erode: int = 7):
    """Area where keypoints may be detected."""
    m = None
    for x in (fov, valid):
        if x is not None:
            m = x.copy() if m is None else (m & x)
    if m is None:
        return None
    return cv2.erode(m.astype(np.uint8), np.ones((erode, erode), np.uint8)) > 0


def spsift_support(img_rgb: np.ndarray, cfg, valid: Optional[np.ndarray] = None, rng=None,
                   segmentation=None):
    """Regions, FOV and lesion mask needed by SP-SIFT."""
    from .segment import segment_image        # Local import avoids a circular import
    from .data import resize_mask
    if segmentation is None:
        mask, prep, _ = segment_image(img_rgb, cfg, rng=rng, valid=valid)
    else:
        mask, prep = segmentation
    fov = resize_mask(prep.extra["fov"], img_rgb.shape[:2])
    if cfg.SPSIFT_REGIONS == "superpixels":
        labels = cv2.resize(prep.labels.astype(np.int32), (img_rgb.shape[1], img_rgb.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
    else:
        labels = region_map(mask, fov)
    return {"regions": labels, "fov": fov, "lesion": mask, "prep": prep}


def detect_and_describe(img_rgb: np.ndarray, method: str, cfg,
                        sp_labels: Optional[np.ndarray] = None,
                        mask: Optional[np.ndarray] = None, rng=None):
    """Returns (keypoints, descriptors, norm type, regions used)."""
    gray = to_gray(img_rgb)
    m = None if mask is None else (mask.astype(np.uint8) * 255)
    method = method.lower()
    if method == "sift":
        sift = cv2.SIFT_create(nfeatures=cfg.REG_SIFT_N_FEATURES)
        kps, des = sift.detectAndCompute(gray, m)
        return list(kps), des, cv2.NORM_L2, None
    if method == "surf":
        det, _ = _surf_or_fallback(cfg)
        kps, des = det.detectAndCompute(gray, m)
        norm = cv2.NORM_HAMMING if (des is not None and des.dtype == np.uint8) else cv2.NORM_L2
        return list(kps), des, norm, None
    if method in ("sp-sift", "spsift", "sp_sift"):
        if sp_labels is None:
            sp_labels = spsift_support(img_rgb, cfg, rng=rng)["regions"]
        sift = cv2.SIFT_create(nfeatures=cfg.REG_SIFT_N_FEATURES)
        kps = list(sift.detect(gray, m))
        kps, des = sp_sift_descriptors(gray, kps, sp_labels, cfg.SPSIFT_FILL)
        return kps, des, cv2.NORM_L2, sp_labels
    raise ValueError(f"unknown method {method!r}")


def match_descriptors(d1, d2, norm=cv2.NORM_L2, ratio: float = 0.8) -> np.ndarray:
    """Nearest-neighbour matching with Lowe's ratio test."""
    if d1 is None or d2 is None or len(d1) == 0 or len(d2) < 2:
        return np.zeros((0, 2), dtype=np.int64)
    bf = cv2.BFMatcher(norm)
    knn = bf.knnMatch(d1, d2, k=2)
    out = [(m[0].queryIdx, m[0].trainIdx) for m in knn
           if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def estimate_transform(src_pts: np.ndarray, dst_pts: np.ndarray, cfg
                       ) -> Tuple[Optional[np.ndarray], np.ndarray, str]:
    """Homography with 4+ matches, affine with 3; returns (H, inliers, model)."""
    n = len(src_pts)
    src = np.asarray(src_pts, np.float32).reshape(-1, 1, 2)
    dst = np.asarray(dst_pts, np.float32).reshape(-1, 1, 2)
    if n >= 4:
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, cfg.RANSAC_REPROJ_THRESH)
        if H is not None:
            return H, inl.ravel().astype(bool), "homography"
    if n >= 3:
        A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
                                      ransacReprojThreshold=cfg.RANSAC_REPROJ_THRESH)
        if A is not None:
            return np.vstack([A, [0, 0, 1]]), inl.ravel().astype(bool), "affine"
    return None, np.zeros(n, dtype=bool), "none"


def warp(img: np.ndarray, H: np.ndarray, out_shape_hw, nearest: bool = False,
         border_value=0) -> np.ndarray:
    h, w = out_shape_hw
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    src = img.astype(np.uint8) * 255 if img.dtype == bool else img
    out = cv2.warpPerspective(src, H, (w, h), flags=interp, borderValue=border_value)
    return out > 127 if img.dtype == bool else out


def register_pair(img_fixed: np.ndarray, img_moving: np.ndarray, cfg, method: str = "sp-sift",
                  labels_fixed=None, labels_moving=None, mask_fixed=None, mask_moving=None,
                  rng=None) -> Dict:
    """Register moving onto fixed; H maps moving to fixed."""
    k1, d1, norm, l1 = detect_and_describe(img_fixed, method, cfg, labels_fixed, mask_fixed, rng)
    k2, d2, _, l2 = detect_and_describe(img_moving, method, cfg, labels_moving, mask_moving, rng)
    matches = match_descriptors(d2, d1, norm, cfg.MATCH_RATIO)        # Moving to fixed
    p_mov = np.array([k2[i].pt for i in matches[:, 0]]).reshape(-1, 2)
    p_fix = np.array([k1[j].pt for j in matches[:, 1]]).reshape(-1, 2)
    H, inliers, model = estimate_transform(p_mov, p_fix, cfg)
    return {"H": H, "model": model, "matches": matches, "inliers": inliers,
            "kp_fixed": k1, "kp_moving": k2, "n_matches": int(len(matches)),
            "n_inliers": int(inliers.sum()), "labels_fixed": l1, "labels_moving": l2}
