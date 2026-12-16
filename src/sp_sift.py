# SP-SIFT: SIFT descriptor computed only from the keypoint's own region.
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


def sp_sift_descriptors(gray: np.ndarray, keypoints, sp_labels: np.ndarray,
                        fill: str = "replicate"):
    """Returns (keypoints, N x 128 descriptors) in input order."""
    keypoints = list(keypoints)
    if len(keypoints) == 0:
        return [], np.zeros((0, 128), dtype=np.float32)
    sift = cv2.SIFT_create()
    h, w = gray.shape
    desc = np.zeros((len(keypoints), 128), dtype=np.float32)
    valid = np.zeros(len(keypoints), dtype=bool)
    pts = np.array([kp.pt for kp in keypoints])
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    owner = sp_labels[yi, xi]
    objs = ndimage.find_objects(sp_labels + 1)

    for s in np.unique(owner):
        idx = np.flatnonzero(owner == s)
        sl = objs[s] if s < len(objs) else None
        if sl is None:
            continue
        # Crop around the region and its keypoints
        max_size = max(keypoints[i].size for i in idx)
        margin = int(4 * max_size) + 8
        ys = [sl[0].start] + [int(pts[i, 1]) for i in idx]
        ye = [sl[0].stop] + [int(pts[i, 1]) + 1 for i in idx]
        xs = [sl[1].start] + [int(pts[i, 0]) for i in idx]
        xe = [sl[1].stop] + [int(pts[i, 0]) + 1 for i in idx]
        y0, y1 = max(0, min(ys) - margin), min(h, max(ye) + margin)
        x0, x1 = max(0, min(xs) - margin), min(w, max(xe) + margin)
        crop = gray[y0:y1, x0:x1]
        inside = sp_labels[y0:y1, x0:x1] == s
        # Fill pixels outside the region
        if fill == "mean":
            filled = np.where(inside, crop, np.uint8(round(float(crop[inside].mean()))))
        else:
            _, (iy, ix) = ndimage.distance_transform_edt(~inside, return_indices=True)
            filled = crop[iy, ix]
        filled = np.ascontiguousarray(filled, dtype=np.uint8)
        local = [cv2.KeyPoint(keypoints[i].pt[0] - x0, keypoints[i].pt[1] - y0,
                              keypoints[i].size, keypoints[i].angle, keypoints[i].response,
                              keypoints[i].octave, int(i)) for i in idx]
        try:
            kps_out, d = sift.compute(filled, local)
        except cv2.error:
            kps_out, d = None, None
        if d is None or kps_out is None:
            continue
        for kp, dd in zip(kps_out, d):
            j = int(kp.class_id)
            desc[j] = dd
            valid[j] = True

    # Fall back to plain SIFT where SP-SIFT failed
    if not valid.all():
        miss = [keypoints[i] for i in np.flatnonzero(~valid)]
        for kp, i in zip(miss, np.flatnonzero(~valid)):
            kp.class_id = int(i)
        kps_out, d = sift.compute(gray, miss)
        if d is not None:
            for kp, dd in zip(kps_out, d):
                desc[int(kp.class_id)] = dd
    return keypoints, desc
