# Experiment 3: SIFT vs SURF vs SP-SIFT matching under synthetic capture changes.
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from src import data, distortions, registration, visualize
from src.metrics import corner_error, matching_precision_recall

from .common import Timer, pmap, save_table

METHODS = {"SIFT": "sift", "SURF": "surf", "SP-SIFT": "sp-sift"}


def _second_capture(img, kind, cfg, image_id):
    """Returns (second image, true H, valid-pixel mask)."""
    rng = np.random.default_rng(data.image_seed(image_id + kind, cfg.SEED))
    img2, H = distortions.generate(img, kind, rng, cfg)
    if kind == "light":
        valid2 = np.ones(img2.shape[:2], bool)
    else:
        valid2 = registration.warp(np.ones(img.shape[:2], bool), H, img2.shape[:2], nearest=True)
    return img2, H, valid2


def _features(img, sup, kp_mask, cfg):
    # Keypoints and descriptors for every method
    out = {}
    for name, meth in METHODS.items():
        kps, des, norm, _ = registration.detect_and_describe(img, meth, cfg, sup["regions"],
                                                             kp_mask)
        out[name] = (kps, des, norm)
    return out


def _save_registered(img, img2, H_est, path):
    # Panels: original | second capture | second capture aligned back to the original
    h, w = img.shape[:2]
    try:
        H_inv = np.linalg.inv(H_est)
    except np.linalg.LinAlgError:
        return                                  # Degenerate estimate: nothing to align
    aligned = registration.warp(img2, H_inv, (h, w))
    second = cv2.resize(img2, (max(1, int(round(img2.shape[1] * h / img2.shape[0]))), h))
    panel = np.concatenate([img, second, aligned], axis=1)
    data.imwrite(path, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


def _register_image(args):
    image_id, cfg, save = args
    # Per-image cache, so an interrupted run resumes where it stopped
    cache = cfg.RESULTS_DIR / "cache" / "registration" / f"{image_id}.json"
    if cache.exists():
        try:
            return json.loads(cache.read_text())
        except (json.JSONDecodeError, OSError):
            pass                                # Broken file (e.g. power loss): recompute
    rows = _register_image_uncached(image_id, cfg, save)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    tmp.replace(cache)                          # Atomic: the cache file is never half-written
    return rows


def _register_image_uncached(image_id, cfg, save):
    img = data.load_image(cfg, image_id)
    sup1 = registration.spsift_support(img, cfg, rng=np.random.default_rng(cfg.SEED))
    f1 = _features(img, sup1, registration.keypoint_mask(sup1["fov"], None), cfg)
    rows = []
    for kind in cfg.DISTORTION_TYPES:
        img2, H, valid2 = _second_capture(img, kind, cfg, image_id)
        sup2 = registration.spsift_support(img2, cfg, valid=valid2,
                                           rng=np.random.default_rng(cfg.SEED))
        f2 = _features(img2, sup2, registration.keypoint_mask(sup2["fov"], valid2), cfg)
        for name in METHODS:
            k1, d1, norm = f1[name]
            k2, d2, _ = f2[name]
            mt = registration.match_descriptors(d1, d2, norm, cfg.MATCH_RATIO)
            p1 = np.array([k.pt for k in k1]).reshape(-1, 2)
            p2 = np.array([k.pt for k in k2]).reshape(-1, 2)
            pr = matching_precision_recall(p1, p2, mt, H, img2.shape[:2], cfg.MATCH_TOL_PX)
            H_est, inl, model = registration.estimate_transform(p1[mt[:, 0]], p2[mt[:, 1]], cfg)
            rows.append({"image_id": image_id, "distortion": kind, "method": name,
                         "n_kp1": len(k1), "n_kp2": len(k2), **pr,
                         "n_inliers": int(inl.sum()), "model": model,
                         "corner_error_px": corner_error(H_est, H, img.shape[:2]),
                         "registered_ok": bool(H_est is not None and
                                               corner_error(H_est, H, img.shape[:2]) < 10.0),
                         "H_est": json.dumps(None if H_est is None
                                             else np.round(H_est, 6).tolist())})
            if save and name == "SP-SIFT" and H_est is not None:
                _save_registered(img, img2, H_est, cfg.REG_DIR / f"{image_id}_{kind}.jpg")
    return rows


def _examples(cfg, show, save):
    """Example figures for one image."""
    iid = data.default_image_id(cfg)
    img = data.load_image(cfg, iid)
    ex = [(k, _second_capture(img, k, cfg, iid)[0]) for k in cfg.DISTORTION_TYPES]
    visualize.fig_distortions(img, ex, cfg.FIG_DIR / "fig6_distortions.png", show, save)

    kind = "viewpoint" if "viewpoint" in cfg.DISTORTION_TYPES else cfg.DISTORTION_TYPES[0]
    img2, H, valid2 = _second_capture(img, kind, cfg, iid)
    sup1 = registration.spsift_support(img, cfg, rng=np.random.default_rng(cfg.SEED))
    sup2 = registration.spsift_support(img2, cfg, valid=valid2,
                                       rng=np.random.default_rng(cfg.SEED))
    m1 = registration.keypoint_mask(sup1["fov"], None)
    m2 = registration.keypoint_mask(sup2["fov"], valid2)
    for name in ("SIFT", "SP-SIFT"):
        # H maps img2 to img1
        reg = registration.register_pair(img, img2, cfg, METHODS[name], sup1["regions"],
                                         sup2["regions"], m1, m2)
        mt = reg["matches"][:, ::-1]                       # (fixed, moving)
        visualize.fig_matches(img, img2, reg["kp_fixed"], reg["kp_moving"], mt,
                              reg["inliers"],
                              f"{name}: {reg['n_matches']} matches, {reg['n_inliers']} RANSAC "
                              f"inliers (green) - {kind} change, image {iid}",
                              path=cfg.FIG_DIR / f"fig4_matches_{name.lower()}.png",
                              show=show, save=save)
        if name == "SP-SIFT" and reg["H"] is not None:
            warped = registration.warp(img2, reg["H"], img.shape[:2])
            m2_reg = registration.warp(sup2["lesion"], reg["H"], img.shape[:2], nearest=True)
            visualize.fig_registration(img, img2, warped, sup1["lesion"], m2_reg,
                                       path=cfg.FIG_DIR / "registration_example.png",
                                       show=show, save=save)


def run(cfg, show: bool = False, save: bool = True) -> dict:
    with Timer("Experiment 3: registration"):
        cfg.make_dirs()
        ids = data.eval_ids(cfg)
        if cfg.N_REG_IMAGES:
            ids = ids[: cfg.N_REG_IMAGES]
        surf_label = registration.surf_name(cfg)
        print(f"{len(ids)} images x {len(cfg.DISTORTION_TYPES)} distortions; "
              f"SURF implementation: {surf_label}")
        res = pmap(_register_image, [(i, cfg, save) for i in ids], cfg.N_JOBS, "registration")
        per = pd.DataFrame([r for rr in res for r in rr])

        g = per.groupby(["distortion", "method"])
        summary = g[["precision", "recall", "corner_error_px", "n_matches", "n_inliers"]].mean()
        summary["registered_ok_rate"] = g["registered_ok"].mean()
        summary = summary.reindex(pd.MultiIndex.from_product(
            [list(cfg.DISTORTION_TYPES), list(METHODS)], names=["distortion", "method"]))
        summary["ref_precision"] = [cfg.REF_FIG7.get(k, {}).get(m, (np.nan,))[0]
                                      for k, m in summary.index]
        summary["ref_recall"] = [cfg.REF_FIG7.get(k, {}).get(m, (np.nan, np.nan))[1]
                                   for k, m in summary.index]
        overall = per.groupby("method")[["precision", "recall", "corner_error_px"]].mean() \
            .reindex(list(METHODS))
        print(summary.round(3).to_string())
        print("\nOverall:\n" + overall.round(3).to_string())
        if save:
            per.to_csv(cfg.TABLE_DIR / "reg_per_pair.csv", index=False)
            save_table(summary, cfg, "fig7_precision_recall")
            save_table(overall, cfg, "reg_overall")
        visualize.fig_precision_recall(summary, cfg.REF_FIG7, surf_label,
                                       cfg.FIG_DIR / "fig7_precision_recall.png", show, save)
        _examples(cfg, show, save)
        return {"per_pair": per, "summary": summary, "overall": overall,
                "surf_implementation": surf_label}
