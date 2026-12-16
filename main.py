# Entry point. Example: python main.py --exp seg --n-images 3
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

EXPERIMENTS = ("tune", "seg", "reg", "eval", "demo")


def _in_notebook() -> bool:
    return "ipykernel" in sys.modules


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Skin lesion segmentation (LF-SLIC + Grubbs) and registration (SP-SIFT) "
                    "on ISIC 2017.")
    p.add_argument("--exp", nargs="+", default=["all"], choices=("all",) + EXPERIMENTS,
                   help="experiment(s) to run (default: all)")
    p.add_argument("--image", default=None, help="image id for the demo, e.g. ISIC_0012086")
    p.add_argument("--n-images", type=int, default=None,
                   help="limit the number of images per experiment (quick run)")
    p.add_argument("--alpha", type=float, default=None,
                   help="fixed Grubbs alpha (disables the tuned value)")
    p.add_argument("--split", choices=("test", "all"), default=None,
                   help="evaluate on the official test set or validation + test")
    p.add_argument("--data-root", default=None, help="folder containing 'ISIC 2017 Dataset'")
    p.add_argument("--out", default=None, help="results folder (default: <code>/results)")
    p.add_argument("--n-jobs", type=int, default=None, help="parallel workers (-1 = all cores)")
    p.add_argument("--show", action="store_true", help="display figures (blocking outside notebooks)")
    p.add_argument("--no-save", action="store_true", help="do not write figures / tables")
    return p


def make_config(args):
    # Command-line flags override config.py

    from config import Config
    kw = {}
    if args.data_root:
        kw["DATA_ROOT"] = Path(args.data_root)
    if args.out:
        kw["RESULTS_DIR"] = Path(args.out)
    cfg = Config(**kw)
    if args.n_images is not None:
        cfg.MAX_IMAGES = args.n_images
    if args.alpha is not None:
        cfg.ALPHA = args.alpha
        cfg.USE_TUNED_ALPHA = False
    if args.split:
        cfg.EVAL_SPLIT = args.split
    if args.n_jobs is not None:
        cfg.N_JOBS = args.n_jobs
    return cfg


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    if not args.show and not _in_notebook():
        import matplotlib
        matplotlib.use("Agg")
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    cfg = make_config(args)
    print(cfg.summary())
    if not cfg.IMAGES_DIR.exists():
        raise SystemExit(f"ISIC 2017 dataset not found: {cfg.IMAGES_DIR}\n"
                         "Set --data-root, DATA_ROOT in config.py or the DIP_PROJECT_ROOT "
                         "environment variable.")
    save, show = not args.no_save, args.show
    exps = EXPERIMENTS if "all" in args.exp else tuple(e for e in EXPERIMENTS if e in args.exp)

    # Module names start with a digit, so they are loaded with importlib
    from experiments import demo
    tune_alpha = importlib.import_module("experiments.01_tune_alpha")
    segmentation = importlib.import_module("experiments.02_segmentation")
    registration = importlib.import_module("experiments.03_registration")
    evolution = importlib.import_module("experiments.04_evolution")
    results, t0 = {}, time.time()
    if "tune" in exps:
        if cfg.USE_TUNED_ALPHA:
            results["tune"] = tune_alpha.run(cfg, show, save)
        else:
            print("\n(alpha fixed by --alpha: tuning skipped)")
    if "seg" in exps:
        results["seg"] = segmentation.run(cfg, show, save)
    if "reg" in exps:
        results["reg"] = registration.run(cfg, show, save)
    if "eval" in exps:
        results["eval"] = evolution.run(cfg, show, save)
    if "demo" in exps:
        results["demo"] = demo.run(cfg, args.image, show, save)
    print(f"\nDone in {time.time() - t0:.0f} s." +
          (f"  Results in {cfg.RESULTS_DIR}" if save else ""))
    return results


if __name__ == "__main__":
    main()
