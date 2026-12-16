# All project figures (Figs. 2 to 8).
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from skimage.segmentation import find_boundaries

# Colours
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
C_REF = "#9c9c9c"                     # Reference values
C_TEXT, C_GRID = "#333333", "#e5e5e5"
METHOD_COLORS = {"SIFT": C_BLUE, "SURF": C_ORANGE, "SP-SIFT": C_AQUA}
GT_COLOR, PRED_COLOR = (0, 255, 0), (255, 0, 255)      # Contour overlays

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": C_TEXT, "xtick.color": C_TEXT,
    "ytick.color": C_TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": C_GRID, "legend.frameon": False,
})


# Helpers
def finalize(fig, path: Optional[Path] = None, show: bool = False, save: bool = True):
    """Save and/or show a figure."""
    fig.tight_layout()
    if save and path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def _clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def draw_boundaries(img: np.ndarray, labels: np.ndarray, color=(255, 255, 0)) -> np.ndarray:
    out = img.copy()
    out[find_boundaries(labels, mode="inner")] = color
    return out


def draw_contours(img: np.ndarray, masks: Sequence[np.ndarray], colors: Sequence, thick=2):
    out = np.ascontiguousarray(img.copy())
    for m, c in zip(masks, colors):
        if m is None or not m.any():
            continue
        if m.shape != out.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), (out.shape[1], out.shape[0]),
                           interpolation=cv2.INTER_NEAREST) > 0
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, tuple(int(v) for v in c), thick)
    return out


def _legend_gt_pred(ax, loc="lower right"):
    ax.legend(handles=[Patch(color=np.array(GT_COLOR) / 255, label="Ground truth"),
                       Patch(color=np.array(PRED_COLOR) / 255, label="Proposed")],
              loc=loc, fontsize=8, frameon=True, facecolor="white")


# Segmentation figures
def fig_superpixels(img, grid_labels, lf_labels, lf_info, path=None, show=False, save=True):
    """Fig. 2: grid SLIC vs LF-SLIC."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    ax[0].imshow(draw_boundaries(img, grid_labels))
    ax[0].set_title(f"SLIC, regular grid ({grid_labels.max() + 1} superpixels)")
    ax[1].imshow(img)
    a = lf_info["anchors"]
    s = lf_info["seeds"]
    ng = lf_info["n_grid_seeds"]
    ax[1].scatter(s[:ng, 1], s[:ng, 0], s=10, c=C_YELLOW, label="Background grid seeds")
    ax[1].scatter(s[ng:, 1], s[ng:, 0], s=8, c=C_AQUA, label="Gaussian seeds")
    ax[1].scatter(a[:, 1], a[:, 0], s=18, marker="x", c=C_ORANGE, label="SIFT anchors")
    ax[1].legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")
    ax[1].set_title("LF-SLIC seeds")
    ax[2].imshow(draw_boundaries(img, lf_labels))
    ax[2].set_title(f"LF-SLIC ({lf_labels.max() + 1} superpixels)")
    for a_ in ax:
        _clean(a_)
    return finalize(fig, path, show, save)


def fig_labeling_history(prep, details, n_steps: int = 4, path=None, show=False, save=True):
    """Fig. 3: N (blue) and L (red) over iterations."""
    hist = details.get("history", [])
    if not hist:
        return None
    sel = details.get("selected_iteration")
    idx = np.linspace(0, len(hist) - 1, n_steps).round().astype(int)
    if sel is not None:
        idx = np.append(idx, sel)
    idx = np.unique(idx)
    fig, ax = plt.subplots(1, len(idx), figsize=(4.2 * len(idx), 4))
    ax = np.atleast_1d(ax)
    img = prep.extra["corrected"]
    for a, i in zip(ax, idx):
        h = hist[i]
        in_N = h["in_N"]
        overlay = img.astype(np.float64).copy()
        tint = np.where(in_N[prep.labels][..., None], np.array([37, 125, 224]),
                        np.array([224, 60, 60]))
        overlay = (0.55 * overlay + 0.45 * tint).astype(np.uint8)
        overlay[find_boundaries(prep.labels, mode="inner")] = (255, 255, 255)
        a.imshow(overlay)
        n_reg = len(np.unique(h["region_of"][h["region_of"] >= 0]))
        tag = "  [selected]" if i == sel else ""
        a.set_title(f"t = {h['iter']}{tag}:  |N| = {in_N.sum()},  |L| = {(~in_N).sum()},\n"
                    f"{n_reg} mean-shift regions", fontsize=9)
        _clean(a)
    fig.legend(handles=[Patch(color=C_BLUE, label="N (non-lesion)"),
                        Patch(color="#e03c3c", label="L (lesion)")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    return finalize(fig, path, show, save)


def fig_artifacts(prep, details, path=None, show=False, save=True):
    """Hough artifacts and their effect on the mask."""
    arts = prep.artifacts
    img = prep.extra["corrected"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    ax[0].imshow(arts["hair_map"], cmap="gray")
    ax[0].set_title("Black-hat hair map")
    vis = img.copy()
    vis[arts["line_mask"]] = (255, 255, 0)
    vis[arts["circle_mask"]] = (0, 255, 255)
    vis[arts["ellipse_mask"]] = (255, 0, 255)
    ax[1].imshow(vis)
    ax[1].set_title(f"Hough: {len(arts['lines'])} lines, {len(arts['circles'])} circles, "
                    f"{len(arts['ellipses'])} ellipses")
    removed = details["artifact_superpixels"]
    vis2 = draw_contours(img, [details["mask_before_artifacts"]], [(255, 255, 0)])
    if len(removed):
        rm = np.isin(prep.labels, removed)
        vis2[rm] = (0.5 * vis2[rm] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    vis2 = draw_contours(vis2, [details["mask_work"]], [PRED_COLOR])
    ax[2].imshow(vis2)
    ax[2].set_title(f"{len(removed)} superpixels removed (red);\nyellow = before, magenta = after",
                    fontsize=9)
    for a in ax:
        _clean(a)
    return finalize(fig, path, show, save)


def fig_segmentation(img, gt, pred, title="", path=None, show=False, save=True):
    """Input, ground truth and overlay."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    ax[0].imshow(img)
    ax[0].set_title("Input")
    ax[1].imshow(gt, cmap="gray")
    ax[1].set_title("Ground truth")
    ax[2].imshow(draw_contours(img, [gt, pred], [GT_COLOR, PRED_COLOR], 3))
    ax[2].set_title(title or "Overlay")
    _legend_gt_pred(ax[2])
    for a in ax:
        _clean(a)
    return finalize(fig, path, show, save)


def fig_alpha_curve(df: pd.DataFrame, best_alpha: float, ref_alpha: float,
                    path=None, show=False, save=True):
    """Scores vs alpha."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for col, c in (("jaccard", C_BLUE), ("dice", C_ORANGE), ("accuracy", C_AQUA)):
        ax.plot(df["alpha"], df[col], color=c, lw=2, marker="o", ms=4)
        ax.annotate(col.capitalize(), (df["alpha"].iloc[-1], df[col].iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", color=C_TEXT)
    ax.axvline(best_alpha, color=C_TEXT, ls="--", lw=1)
    ax.text(best_alpha, ax.get_ylim()[0], f" selected alpha = {best_alpha:.2f}", va="bottom",
            fontsize=8, color=C_TEXT)
    ax.axvline(ref_alpha, color=C_REF, ls=":", lw=1.5)
    ax.text(ref_alpha, ax.get_ylim()[1], f" reference alpha = {ref_alpha:.2f}", va="top",
            fontsize=8, color=C_TEXT)
    ax.set_xlabel("Grubbs significance level alpha")
    ax.set_ylabel("Mean score (tuning split)")
    ax.grid(axis="y")
    ax.set_xlim(df["alpha"].min() - 0.01, df["alpha"].max() + 0.04)
    return finalize(fig, path, show, save)


def fig_boxplot(per_image: pd.DataFrame, path=None, show=False, save=True):
    """Fig. 5: score distribution over test images."""
    cols = ["jaccard", "dice", "accuracy"]
    groups = [("All test images", per_image),
              ("Lesion fully inside image", per_image[~per_image["gt_touches_border"]])]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for a, (name, d) in zip(ax, groups):
        bp = a.boxplot([d[c].dropna() for c in cols], patch_artist=True, widths=0.5,
                       medianprops={"color": C_TEXT})
        a.set_xticks(range(1, len(cols) + 1), [c.capitalize() for c in cols])
        for patch, c in zip(bp["boxes"], (C_BLUE, C_ORANGE, C_AQUA)):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
        a.set_title(f"{name} (n = {len(d)})")
        a.grid(axis="y")
    ax[0].set_ylabel("Score")
    return finalize(fig, path, show, save)


def fig_failures(cases: List[Dict], path=None, show=False, save=True):
    """Fig. 8: worst segmentations."""
    n = len(cases)
    if n == 0:
        return None
    fig, ax = plt.subplots(1, n, figsize=(3.6 * n, 3.4))
    ax = np.atleast_1d(ax)
    for a, c in zip(ax, cases):
        a.imshow(draw_contours(c["image"], [c["gt"], c["pred"]], [GT_COLOR, PRED_COLOR], 3))
        a.set_title(f"{c['image_id']}  J = {c['jaccard']:.2f}", fontsize=9)
        _clean(a)
    _legend_gt_pred(ax[-1])
    return finalize(fig, path, show, save)


def fig_method_comparison(summary: pd.DataFrame, ref: Optional[Dict] = None,
                          path=None, show=False, save=True):
    """Mean scores per method."""
    metrics = ["jaccard", "dice", "accuracy"]
    rows = list(summary.index)
    bars = [(r, summary.loc[r, metrics].values.astype(float), None) for r in rows]
    if ref:
        for name, vals in ref.items():
            bars.append((f"Reference {name}", np.array(vals, float), "ref"))
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(bars) + 3), 4.4))
    x = np.arange(len(metrics))
    w = 0.8 / len(bars)
    palette = [C_BLUE, C_ORANGE, C_AQUA, C_YELLOW, "#ee7fac", "#008a17"]
    k = 0
    for i, (name, vals, kind) in enumerate(bars):
        if kind == "ref":
            kw = dict(color="#d9d9d9", hatch="///", edgecolor=C_REF)
        else:
            kw = dict(color=palette[k % len(palette)])
            k += 1
        ax.bar(x + (i - (len(bars) - 1) / 2) * w, vals, w * 0.92, label=name, **kw)
    ax.set_xticks(x, [m.capitalize() for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean score")
    ax.grid(axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    return finalize(fig, path, show, save)


# Registration figures
def fig_distortions(img, examples: List[tuple], path=None, show=False, save=True):
    """Fig. 6: original and synthetic captures."""
    fig, ax = plt.subplots(1, len(examples) + 1, figsize=(3.6 * (len(examples) + 1), 3.4))
    ax[0].imshow(img)
    ax[0].set_title("Original")
    for a, (kind, im2) in zip(ax[1:], examples):
        a.imshow(im2)
        a.set_title(kind.capitalize())
    for a in ax:
        _clean(a)
    return finalize(fig, path, show, save)


def fig_precision_recall(summary: pd.DataFrame, ref: Optional[Dict] = None,
                         surf_label: str = "SURF", path=None, show=False, save=True):
    """Fig. 7: precision and recall, re-run vs reference."""
    kinds = list(dict.fromkeys(summary.index.get_level_values(0)))
    methods = ["SIFT", "SURF", "SP-SIFT"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), sharey=True)
    for a, metric in zip(ax, ("precision", "recall")):
        x = np.arange(len(kinds))
        n = len(methods) * (2 if ref else 1)
        w = 0.84 / n
        j = 0
        for m in methods:
            ours = [summary.loc[(k, m), metric] if (k, m) in summary.index else np.nan
                    for k in kinds]
            lab = surf_label if m == "SURF" else m
            a.bar(x + (j - (n - 1) / 2) * w, ours, w * 0.92, color=METHOD_COLORS[m],
                  label=f"{lab} (re-run)")
            j += 1
            if ref:
                pv = [ref[k][m][0 if metric == "precision" else 1] for k in kinds]
                a.bar(x + (j - (n - 1) / 2) * w, pv, w * 0.92, color="#ececec",
                      edgecolor=METHOD_COLORS[m], hatch="///", label=f"{m} (reference)")
                j += 1
        a.set_xticks(x, [k.capitalize() for k in kinds])
        a.set_title(metric.capitalize())
        a.set_ylim(0, 1.05)
        a.grid(axis="y")
    ax[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    return finalize(fig, path, show, save)


def fig_matches(img1, img2, kp1, kp2, matches, inliers=None, title="", max_draw=80,
                path=None, show=False, save=True):
    """Fig. 4: matches (green = inlier)."""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    H = max(h1, h2)
    canvas = np.full((H, w1 + w2, 3), 255, np.uint8)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1:] = img2
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.imshow(canvas)
    idx = np.arange(len(matches))
    if len(idx) > max_draw:
        idx = np.random.default_rng(0).choice(idx, max_draw, replace=False)
    for i in idx:
        a, b = matches[i]
        p, q = kp1[a].pt, kp2[b].pt
        ok = inliers is None or inliers[i]
        ax.plot([p[0], q[0] + w1], [p[1], q[1]], "-", lw=0.8,
                color="#00c853" if ok else "#e53935", alpha=0.8)
    ax.set_title(title)
    _clean(ax)
    return finalize(fig, path, show, save)


def fig_registration(img1, img2, warped, mask1, mask2_reg, title="", path=None, show=False,
                     save=True):
    """Fixed, moving and registered images."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    ax[0].imshow(draw_contours(img1, [mask1], [GT_COLOR], 3))
    ax[0].set_title("Capture 1 (fixed) + its mask")
    ax[1].imshow(img2)
    ax[1].set_title("Capture 2 (moving)")
    ax[2].imshow(draw_contours(warped, [mask1, mask2_reg], [GT_COLOR, PRED_COLOR], 3))
    ax[2].set_title(title or "Capture 2 registered; green = mask 1, magenta = mask 2")
    for a in ax:
        _clean(a)
    return finalize(fig, path, show, save)


# Evolution figures
def fig_evolution_scatter(df: pd.DataFrame, path=None, show=False, save=True):
    """Estimated vs true diameter change."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    cols = {"No change": C_BLUE, "Short time": C_ORANGE, "Mid/large time": C_AQUA}
    for cat, d in df.groupby("category", sort=False):
        ax.scatter(d["gt_change_mm"], d["est_change_mm"], s=40, color=cols.get(cat, C_YELLOW),
                   label=cat, edgecolor="white", linewidth=1)
    finite = df[["gt_change_mm", "est_change_mm"]].replace([np.inf, -np.inf], np.nan).dropna()
    lo = min(0.0, finite.values.min()) - 0.5 if len(finite) else -1
    hi = finite.values.max() + 0.5 if len(finite) else 7
    ax.plot([lo, hi], [lo, hi], color=C_REF, ls="--", lw=1)
    ax.text(hi, hi, " ideal", va="bottom", ha="right", fontsize=8, color=C_TEXT)
    ax.set_xlabel("Simulated (ground-truth) diameter change [mm]")
    ax.set_ylabel("Estimated diameter change [mm]")
    ax.grid()
    ax.legend(loc="upper left")
    ax.set_title("Simulated data")
    return finalize(fig, path, show, save)


def fig_evolution_example(res: Dict, path=None, show=False, save=True):
    """One follow-up pair with segmentations."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    ax[0].imshow(draw_contours(res["img1"], [res["mask1"]], [GT_COLOR], 3))
    ax[0].set_title("Visit 1 + segmentation")
    ax[1].imshow(draw_contours(res["img2"], [res["mask2"]], [PRED_COLOR], 3))
    ax[1].set_title(f"Visit 2, simulated ({res['category']}) + segmentation")
    m2r = res["mask2_registered"]
    if m2r is None:
        m2r = np.zeros_like(res["mask1"])
    over = draw_contours(res["img1"], [res["mask1"], m2r],
                         [GT_COLOR, PRED_COLOR], 3)
    ax[2].imshow(over)
    ax[2].set_title(f"Registered: true change {res['gt_change_mm']:.2f} mm, "
                    f"estimated {res['est_change_mm']:.2f} mm", fontsize=9)
    for a in ax:
        _clean(a)
    return finalize(fig, path, show, save)
