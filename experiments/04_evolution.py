# Experiment 4: lesion diameter change on simulated follow-up pairs.
from __future__ import annotations

import numpy as np
import pandas as pd

from src import data, evolution, visualize

from .common import Timer, pmap, save_table


def _pair_rng(image_id, category, cfg):
    return np.random.default_rng(data.image_seed(image_id + category, cfg.SEED))


def _select_pairs(cfg):
    """Contained lesions spread evenly over the categories, each image used once."""
    ids = [str(i) for i in np.random.default_rng(cfg.SEED).permutation(data.eval_ids(cfg))]
    n = cfg.N_EVOLUTION_PAIRS                       # None = no limit per category
    chosen = {c: [] for c in evolution.CATEGORIES}
    for iid in ids:
        if n is not None and all(len(v) >= n for v in chosen.values()):
            break
        gt = data.load_mask(cfg, iid)
        if data.gt_touches_border(gt, 10):          # Lesion must be inside the image
            continue
        img = data.load_image(cfg, iid)
        margin = int(0.04 * min(gt.shape))
        # Category with the fewest pairs first, so the categories stay balanced
        for cat in sorted(evolution.CATEGORIES, key=lambda c: len(chosen[c])):
            if n is not None and len(chosen[cat]) >= n:
                continue
            growth, darken = evolution.growth_for(cat, _pair_rng(iid, cat, cfg), cfg)
            _, grown = evolution.simulate_growth(img, gt, growth, cfg, darken)
            if not data.gt_touches_border(grown, margin):   # Grown lesion must stay inside
                chosen[cat].append(iid)
                break
    return [(iid, cat) for cat, v in chosen.items() for iid in v]


def _evaluate(args):
    iid, cat, cfg = args
    img = data.load_image(cfg, iid)
    gt = data.load_mask(cfg, iid)
    pair = evolution.make_pair(img, gt, cat, _pair_rng(iid, cat, cfg), cfg)
    try:
        r = evolution.evaluate_pair(pair, cfg)
        r["error"] = ""
    except Exception as e:                       # Record failure, keep going
        r = {"category": cat, "gt_change_mm": pair["gt_change_mm"], "error": repr(e)}
    r["image_id"] = iid
    return r


def _table2(df, cfg):
    rows = []
    groups = [(c, df[df["category"] == c]) for c in evolution.CATEGORIES] + [("Overall", df)]
    for name, d in groups:
        key = name if name in cfg.REF_TABLE2 else None
        p = cfg.REF_TABLE2.get(key, (np.nan,) * 4)
        rows.append({
            "category": name, "n_pairs": len(d),
            "gt_change_mm": d["gt_change_mm"].mean(),
            "est_change_mm": d["est_change_mm"].mean(),
            "eps_mm (mean)": d["eps_mm"].mean(),
            "eps_mm (median)": d["eps_mm"].median(),
            "eps_trueH_mm": d["eps_trueH_mm"].mean(),
            "eps_noreg_mm": d["eps_noreg_mm"].mean(),
            "matched_features": d["n_inliers"].mean(),
            "correct_matches": d["n_correct_matches"].mean(),
            "registration_rate": d["registered"].mean(),
            "ref_gt_mm": p[0], "ref_est_mm": p[1], "ref_eps_mm": p[2],
            "ref_matched_features": p[3],
        })
    return pd.DataFrame(rows).set_index("category")


def run(cfg, show: bool = False, save: bool = True) -> dict:
    with Timer("Experiment 4: lesion evolution (simulated)"):
        cfg.make_dirs()
        pairs = _select_pairs(cfg)
        print(f"{len(pairs)} simulated pairs; MM_PER_PIXEL = {cfg.MM_PER_PIXEL} (assumed)")
        res = pmap(_evaluate, [(i, c, cfg) for i, c in pairs], cfg.N_JOBS, "evolution")
        df = pd.DataFrame(res)
        failed = df[df["error"] != ""]
        if len(failed):
            print(f"{len(failed)} pairs failed:\n{failed[['image_id', 'category', 'error']]}")
        ok = df[df["error"] == ""].copy()
        if len(ok) == 0:
            print("No pair could be evaluated.")
            return {"pairs": df, "table2": pd.DataFrame()}
        table2 = _table2(ok, cfg)
        print(table2.round(3).to_string())
        if save:
            df.to_csv(cfg.TABLE_DIR / "evolution_pairs.csv", index=False)
            save_table(table2, cfg, "table2")
        if len(ok):
            visualize.fig_evolution_scatter(ok, cfg.FIG_DIR / "evolution_scatter.png", show, save)
            # Example: mid/large pair with median error
            cand = ok[ok["category"] == evolution.CATEGORIES[-1]].dropna(subset=["eps_mm"])
            if len(cand) == 0:
                cand = ok.dropna(subset=["eps_mm"])
            if len(cand):
                row = cand.iloc[(cand["eps_mm"] - cand["eps_mm"].median()).abs().argmin()]
                img = data.load_image(cfg, row["image_id"])
                gt = data.load_mask(cfg, row["image_id"])
                pair = evolution.make_pair(img, gt, row["category"],
                                           _pair_rng(row["image_id"], row["category"], cfg), cfg)
                ex = evolution.evaluate_pair(pair, cfg, keep_images=True)
                visualize.fig_evolution_example(ex, cfg.FIG_DIR / "evolution_example.png",
                                                show, save)
        return {"pairs": df, "table2": table2}
