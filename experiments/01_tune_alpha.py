# Experiment 1: tune Grubbs alpha on validation images (0.70 to 0.99).
from __future__ import annotations

import numpy as np
import pandas as pd

from src import data, visualize
from src.metrics import segmentation_metrics
from src.segment import label_prepared, prepare, to_original

from .common import Timer, pmap, save_json, save_table


def _sweep_image(args):
    # Superpixels once, labelling for every alpha
    image_id, cfg = args
    img = data.load_image(cfg, image_id)
    gt = data.load_mask(cfg, image_id)
    prep = prepare(img, cfg, rng=np.random.default_rng(data.image_seed(image_id, cfg.SEED)))
    rows = []
    for a in cfg.ALPHA_GRID:
        mask_w, _ = label_prepared(prep, cfg, a)
        m = segmentation_metrics(to_original(mask_w, prep.orig_shape), gt)
        rows.append({"image_id": image_id, "alpha": a, **m})
    return rows


def run(cfg, show: bool = False, save: bool = True) -> dict:
    with Timer("Experiment 1: alpha tuning"):
        ids = data.tune_ids(cfg)
        print(f"{len(ids)} tuning images, {len(cfg.ALPHA_GRID)} alpha values")
        res = pmap(_sweep_image, [(i, cfg) for i in ids], cfg.N_JOBS, "alpha sweep")
        per = pd.DataFrame([r for rr in res for r in rr])
        curve = per.groupby("alpha")[["jaccard", "dice", "accuracy"]].mean().reset_index()
        # Best accuracy, ties broken by Jaccard
        best_row = curve.sort_values(["accuracy", "jaccard"], ascending=False).iloc[0]
        best = float(best_row["alpha"])
        out = {"best_alpha": best, "criterion": "max mean accuracy (tie: Jaccard)",
               "n_images": len(ids), "jaccard": float(best_row["jaccard"]),
               "dice": float(best_row["dice"]), "accuracy": float(best_row["accuracy"]),
               "ref_alpha": cfg.REF_ALPHA}
        ref_row = curve.iloc[(curve["alpha"] - cfg.REF_ALPHA).abs().argmin()]
        out["at_ref_alpha"] = {k: float(ref_row[k]) for k in ("jaccard", "dice", "accuracy")}
        print(curve.round(4).to_string(index=False))
        print(f"Selected alpha = {best:.2f}  (J={out['jaccard']:.3f}, "
              f"D={out['dice']:.3f}, Acc={out['accuracy']:.3f})")
        if save:
            cfg.make_dirs()
            save_table(curve, cfg, "alpha_sweep", index=False)
            per.to_csv(cfg.TABLE_DIR / "alpha_sweep_per_image.csv", index=False)
            save_json(out, cfg.TUNED_ALPHA_FILE)
        visualize.fig_alpha_curve(curve, best, cfg.REF_ALPHA,
                                  cfg.FIG_DIR / "alpha_curve.png", show, save)
        out["curve"] = curve
        return out
