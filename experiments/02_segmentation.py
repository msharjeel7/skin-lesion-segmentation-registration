# Experiment 2: segmentation on the test set, proposed method vs ablations and Otsu.
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pandas as pd

from src import data, visualize
from src.metrics import segmentation_metrics
from src.segment import (label_prepared, otsu_segment, prepare, resolve_alpha,
                         segment_image, to_original)

from .common import Timer, pmap, save_table

METHODS = ["Proposed (LF-SLIC)", "Proposed, last-iteration stopping",
           "Proposed, no artifact removal", "Grid-SLIC + labelling", "Otsu (baseline)"]


def _segment_one(args):
    # All methods on one image
    image_id, cfg, alpha, save_masks = args
    img = data.load_image(cfg, image_id)
    gt = data.load_mask(cfg, image_id)
    rng = np.random.default_rng(data.image_seed(image_id, cfg.SEED))
    rows = []

    t = time.time()
    prep = prepare(img, cfg, "lf", rng)
    mask_w, _ = label_prepared(prep, cfg, alpha)
    t_lf = time.time() - t
    pred = to_original(mask_w, prep.orig_shape)
    mask_w_final, _ = label_prepared(prep, replace(cfg, STOP_CRITERION="final"), alpha)
    mask_w_noart, _ = label_prepared(prep, cfg, alpha, remove_artifacts=False)
    preds = {METHODS[0]: (pred, t_lf),
             METHODS[1]: (to_original(mask_w_final, prep.orig_shape), np.nan),
             METHODS[2]: (to_original(mask_w_noart, prep.orig_shape), np.nan)}

    t = time.time()
    prep_g = prepare(img, cfg, "grid", rng)
    mask_g, _ = label_prepared(prep_g, cfg, alpha)
    preds[METHODS[3]] = (to_original(mask_g, prep_g.orig_shape), time.time() - t)

    t = time.time()
    preds[METHODS[4]] = (otsu_segment(img, cfg), time.time() - t)

    touches = data.gt_touches_border(gt, cfg.BORDER_MARGIN_PX)
    for name, (p, secs) in preds.items():
        rows.append({"image_id": image_id, "method": name, "gt_touches_border": touches,
                     "n_superpixels": prep.sp_info["n_superpixels"] if name == METHODS[0] else np.nan,
                     "seconds": secs, **segmentation_metrics(p, gt)})
    if save_masks:
        data.imwrite(cfg.MASK_DIR / f"{image_id}.png", pred.astype(np.uint8) * 255)
    return rows


def _summary(per: pd.DataFrame) -> pd.DataFrame:
    cols = ["jaccard", "dice", "accuracy", "sensitivity", "specificity"]
    out = []
    for subset, d in (("all images", per), ("lesion inside image", per[~per["gt_touches_border"]])):
        g = d.groupby("method", sort=False)[cols].mean()
        g["n_images"] = d.groupby("method", sort=False).size()
        g["subset"] = subset
        out.append(g.reindex([m for m in METHODS if m in g.index]))
    return pd.concat(out).reset_index().set_index(["subset", "method"])


def _table1(summary: pd.DataFrame, cfg) -> pd.DataFrame:
    # Reference rows (Top 1-5, Proposed-1/2), then our Proposed-1/2
    rows = []
    for name, (j, d, a) in cfg.REF_TABLE1.items():
        label = f"{name} (reference)" if name.startswith("Proposed") else name
        rows.append({"Method": label, "Jaccard": j, "Dice": d, "Accuracy": a, "Images": "-"})
    for tag, subset in (("Proposed-1", "all images"), ("Proposed-2", "lesion inside image")):
        if (subset, METHODS[0]) in summary.index:
            r = summary.loc[(subset, METHODS[0])]
            rows.append({"Method": f"{tag} (re-run)", "Jaccard": r["jaccard"], "Dice": r["dice"],
                         "Accuracy": r["accuracy"], "Images": str(int(r["n_images"]))})
    return pd.DataFrame(rows).set_index("Method")


def run(cfg, show: bool = False, save: bool = True) -> dict:
    with Timer("Experiment 2: segmentation"):
        cfg.make_dirs()
        alpha = resolve_alpha(cfg)
        ids = data.eval_ids(cfg)
        print(f"{len(ids)} evaluation images ({cfg.EVAL_SPLIT} split), alpha = {alpha:.2f}")
        res = pmap(_segment_one, [(i, cfg, alpha, save) for i in ids], cfg.N_JOBS,
                   "segmentation")
        per = pd.DataFrame([r for rr in res for r in rr])
        meta = data.load_metadata(cfg)
        per["diagnosis"] = [data.diagnosis_of(meta, i) for i in per["image_id"]]

        summary = _summary(per)
        table1 = _table1(summary, cfg)
        prop = per[per["method"] == METHODS[0]]
        by_diag = prop.groupby("diagnosis")[["jaccard", "dice", "accuracy"]].agg(["mean", "count"])
        by_diag.columns = [f"{a}_{b}" for a, b in by_diag.columns]
        stats = {"median_jaccard": float(prop["jaccard"].median()),
                 "frac_jaccard_ge_0.65": float((prop["jaccard"] >= 0.65).mean()),
                 "frac_gt_touching_border": float(prop["gt_touches_border"].mean()),
                 "mean_seconds_per_image": float(prop["seconds"].mean())}

        pd.set_option("display.width", 200)
        print(summary.round(3).to_string())
        print("\nTable I:\n" + table1.round(3).to_string())
        print("\nBy diagnosis (proposed):\n" + by_diag.round(3).to_string())
        print("\n" + ", ".join(f"{k} = {v:.3f}" for k, v in stats.items()))

        if save:
            per.to_csv(cfg.TABLE_DIR / "seg_per_image.csv", index=False)
            save_table(summary, cfg, "seg_summary")
            save_table(table1, cfg, "table1")
            save_table(by_diag, cfg, "seg_by_diagnosis")

        # Figures
        visualize.fig_boxplot(prop, cfg.FIG_DIR / "fig5_boxplot.png", show, save)
        visualize.fig_method_comparison(
            summary.loc["all images"][["jaccard", "dice", "accuracy"]],
            {"Proposed-1 (reference)": cfg.REF_TABLE1["Proposed-1"]},
            cfg.FIG_DIR / "seg_methods.png", show, save)

        def cases(rows):
            out = []
            for _, r in rows.iterrows():
                img = data.load_image(cfg, r["image_id"])
                p = cfg.MASK_DIR / f"{r['image_id']}.png"
                if save and p.exists():
                    pred = data._imread(p, 0) > 127
                else:                        # Masks not saved, recompute
                    pred = segment_image(img, cfg, alpha,
                                         rng=np.random.default_rng(
                                             data.image_seed(r["image_id"], cfg.SEED)))[0]
                out.append({"image_id": r["image_id"], "image": img,
                            "gt": data.load_mask(cfg, r["image_id"]), "pred": pred,
                            "jaccard": r["jaccard"]})
            return out

        n_show = min(5, len(prop))
        visualize.fig_failures(cases(prop.nsmallest(n_show, "jaccard")),
                               cfg.FIG_DIR / "fig8_failures.png", show, save)
        visualize.fig_failures(cases(prop.nlargest(n_show, "jaccard")),
                               cfg.FIG_DIR / "seg_best_examples.png", show, save)
        return {"per_image": per, "summary": summary, "table1": table1,
                "by_diagnosis": by_diag, "stats": stats, "alpha": alpha}
