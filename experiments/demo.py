# Demo: full pipeline on one image with figures for every step.
from __future__ import annotations

import importlib

import numpy as np

from src import data, registration, visualize
from src.lf_slic import grid_slic
from src.metrics import segmentation_metrics
from src.segment import resolve_alpha, segment_image

from .common import Timer

# Module name starts with a digit, so it is loaded with importlib
_second_capture = importlib.import_module(".03_registration", __package__)._second_capture


def run(cfg, image_id=None, show: bool = False, save: bool = True) -> dict:
    image_id = image_id or data.default_image_id(cfg)
    with Timer(f"Demo on {image_id}"):
        cfg.make_dirs()
        f = lambda name: cfg.FIG_DIR / f"demo_{image_id}_{name}.png"      # noqa: E731
        img = data.load_image(cfg, image_id)
        gt = data.load_mask(cfg, image_id)
        alpha = resolve_alpha(cfg)
        rng = np.random.default_rng(data.image_seed(image_id, cfg.SEED))
        mask, prep, details = segment_image(img, cfg, alpha, rng=rng, record_history=True)
        m = segmentation_metrics(mask, gt)
        print(f"alpha = {alpha:.2f}, {prep.sp_info['n_superpixels']} LF-SLIC superpixels, "
              f"{details['iterations']} labelling iterations, "
              f"{len(details['artifact_superpixels'])} artifact superpixels removed")
        print("Jaccard = {jaccard:.3f}  Dice = {dice:.3f}  Accuracy = {accuracy:.3f}".format(**m))

        # Segmentation figures
        work = prep.extra["corrected"]
        grid_labels, _ = grid_slic(work, cfg)
        visualize.fig_superpixels(work, grid_labels, prep.labels, prep.sp_info,
                                  f("fig2_superpixels"), show, save)
        visualize.fig_labeling_history(prep, details, 4, f("fig3_labelling"), show, save)
        if prep.artifacts is not None:
            visualize.fig_artifacts(prep, details, f("artifacts"), show, save)
        visualize.fig_segmentation(
            img, gt, mask,
            "J = {jaccard:.3f}, Dice = {dice:.3f}, Acc = {accuracy:.3f}".format(**m),
            f("segmentation"), show, save)

        # Registration of a synthetic viewpoint change
        img2, H, valid2 = _second_capture(img, "viewpoint", cfg, image_id)
        sup1 = registration.spsift_support(img, cfg, segmentation=(mask, prep))
        sup2 = registration.spsift_support(img2, cfg, valid=valid2,
                                           rng=np.random.default_rng(cfg.SEED))
        reg = registration.register_pair(img, img2, cfg, "sp-sift", sup1["regions"],
                                         sup2["regions"],
                                         registration.keypoint_mask(sup1["fov"], None),
                                         registration.keypoint_mask(sup2["fov"], valid2))
        print(f"SP-SIFT registration: {reg['n_matches']} matches, "
              f"{reg['n_inliers']} inliers, model = {reg['model']}")
        visualize.fig_matches(img, img2, reg["kp_fixed"], reg["kp_moving"],
                              reg["matches"][:, ::-1], reg["inliers"],
                              f"SP-SIFT matches ({reg['n_inliers']} inliers)",
                              path=f("matches"), show=show, save=save)
        if reg["H"] is not None:
            visualize.fig_registration(
                img, img2, registration.warp(img2, reg["H"], img.shape[:2]), mask,
                registration.warp(sup2["lesion"], reg["H"], img.shape[:2], nearest=True),
                path=f("registration"), show=show, save=save)
        return {"image_id": image_id, "alpha": alpha, "metrics": m,
                "n_superpixels": prep.sp_info["n_superpixels"],
                "iterations": details["iterations"], "n_matches": reg["n_matches"],
                "n_inliers": reg["n_inliers"]}
