# Shared helpers: parallel map, tables, timing.
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Iterable, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm.auto import tqdm


def pmap(fn: Callable, items: Iterable, n_jobs: int = -1, desc: str = "") -> List:
    """Parallel map with a progress bar, results in input order."""
    items = list(items)
    if n_jobs == 1 or len(items) <= 1:
        return [fn(x) for x in tqdm(items, desc=desc)]
    gen = Parallel(n_jobs=n_jobs, return_as="generator")(delayed(fn)(x) for x in items)
    return list(tqdm(gen, total=len(items), desc=desc))


def to_markdown(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """DataFrame to a markdown table."""
    d = df.reset_index() if (df.index.name or any(df.index.names)) else df
    cols = [str(c) for c in d.columns]

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "nan" if np.isnan(v) else floatfmt.format(v)
        return str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in row.values) + " |")
    return "\n".join(lines)


def save_table(df: pd.DataFrame, cfg, name: str, index: bool = True) -> Path:
    """Save a table as CSV and markdown."""
    cfg.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    csv = cfg.TABLE_DIR / f"{name}.csv"
    df.to_csv(csv, index=index)
    (cfg.TABLE_DIR / f"{name}.md").write_text(to_markdown(df if index else df.set_index(df.columns[0])),
                                             encoding="utf-8")
    return csv


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


class Timer:
    # Prints the running time of a block
    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        print(f"\n=== {self.name} ===")
        return self

    def __exit__(self, *exc):
        print(f"--- {self.name}: {time.time() - self.t:.1f} s")
