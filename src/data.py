# ISIC 2017 loading: validation set for tuning, test set for evaluation.
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd

# Split name: (image folder, mask folder)
ISIC_SPLITS = {"validation": ("ISIC-2017_Validation_Data", "ISIC-2017_Validation_Part1_GroundTruth"),
               "test": ("ISIC-2017_Test_v2_Data", "ISIC-2017_Test_v2_Part1_GroundTruth")}
_ISIC_INDEX: dict = {}


# Image I/O that handles spaces in Windows paths
def _imread(path: Path, flags: int) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def imwrite(path: Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError(f"Could not encode image for {path}")
    buf.tofile(str(path))


# Image index
def _isic_index(cfg) -> dict:
    """Image id to (image path, mask path, split)."""
    key = str(cfg.IMAGES_DIR)
    if key not in _ISIC_INDEX:
        idx = {}
        for split, (img_dir, gt_dir) in ISIC_SPLITS.items():
            d, g = cfg.IMAGES_DIR / img_dir, cfg.IMAGES_DIR / gt_dir
            if not d.exists() or not g.exists():
                continue
            for p in sorted(d.glob("ISIC_*.jpg")):
                m = g / f"{p.stem}_segmentation.png"
                if m.exists():
                    idx[p.stem] = (p, m, split)
        _ISIC_INDEX[key] = idx
    return _ISIC_INDEX[key]


def isic_ids(cfg, split: str) -> List[str]:
    return sorted(i for i, (_, _, s) in _isic_index(cfg).items() if s == split)


def list_image_ids(cfg) -> List[str]:
    ids = sorted(_isic_index(cfg))
    if not ids:
        raise FileNotFoundError(
            f"No ISIC 2017 images found under {cfg.IMAGES_DIR}.\n"
            "Extract the zips there (see the folder layout at the top of src/data.py).")
    return ids


def default_image_id(cfg) -> str:
    """DEMO_IMAGE if it exists, else the first test image."""
    ids = list_image_ids(cfg)
    if cfg.DEMO_IMAGE in ids:
        return cfg.DEMO_IMAGE
    return (isic_ids(cfg, "test") or ids)[0]


def image_path(cfg, image_id: str) -> Path:
    return _isic_index(cfg)[image_id][0]


def mask_path(cfg, image_id: str) -> Path:
    return _isic_index(cfg)[image_id][1]


def load_image(cfg, image_id: str) -> np.ndarray:
    """RGB image resized to ISIC_MAX_SIDE."""
    img = cv2.cvtColor(_imread(image_path(cfg, image_id), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    s = cfg.ISIC_MAX_SIDE / max(img.shape[:2])
    if s < 1:
        img = resize_image(img, s)
    return img


def load_mask(cfg, image_id: str) -> np.ndarray:
    """Ground-truth mask, same size as the image."""
    m = _imread(mask_path(cfg, image_id), cv2.IMREAD_GRAYSCALE) > 127
    s = cfg.ISIC_MAX_SIDE / max(m.shape[:2])
    if s < 1:
        h, w = m.shape
        m = resize_mask(m, (max(1, int(round(h * s))), max(1, int(round(w * s)))))
    return m


def image_seed(image_id: str, base: int = 0) -> int:
    """Deterministic per-image random seed."""
    digits = "".join(c for c in image_id if c.isdigit())
    return int(base) * 1000 + int(digits or 0)


# Resizing
def resize_image(img: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return img.copy()
    h, w = img.shape[:2]
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, size, interpolation=interp)


def resize_mask(mask: np.ndarray, shape_hw: Tuple[int, int]) -> np.ndarray:
    h, w = shape_hw
    if mask.shape[:2] == (h, w):
        return mask.astype(bool)
    return cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0


def gt_touches_border(mask: np.ndarray, margin: int = 2) -> bool:
    """True if the lesion touches the image border."""
    m = max(1, int(margin))
    return bool(mask[:m].any() or mask[-m:].any() or mask[:, :m].any() or mask[:, -m:].any())


# Metadata
def load_metadata(cfg) -> pd.DataFrame:
    """Diagnosis per image: melanoma, seborrheic keratosis or nevus."""
    cols = ["image_id", "clinical_diagnosis", "diagnosis"]
    if not cfg.META_TXT.exists():
        return pd.DataFrame(columns=cols).set_index("image_id", drop=False)
    df = pd.read_csv(cfg.META_TXT)
    mel = df["melanoma"].astype(float) > 0.5
    sk = df["seborrheic_keratosis"].astype(float) > 0.5
    out = pd.DataFrame({"image_id": df["image_id"],
                        "clinical_diagnosis": np.where(mel, 2, np.where(sk, 3, 0)),
                        "diagnosis": np.where(mel, "Melanoma",
                                              np.where(sk, "Seborrheic keratosis", "Nevus"))})
    return out.set_index("image_id", drop=False)


def diagnosis_of(meta: pd.DataFrame, image_id: str) -> str:
    if image_id in meta.index:
        return str(meta.loc[image_id, "diagnosis"])
    return "Unknown"


# Splits
def get_split(cfg) -> Tuple[List[str], List[str]]:
    """Tuning ids (random validation images) and test ids."""
    val = isic_ids(cfg, "validation")
    n = len(val) if cfg.N_TUNE_IMAGES is None else min(int(cfg.N_TUNE_IMAGES), len(val))
    rng = np.random.default_rng(cfg.SEED)
    tune = sorted(rng.choice(val, n, replace=False).tolist()) if n else []
    return tune, isic_ids(cfg, "test")


def eval_ids(cfg) -> List[str]:
    ids = list_image_ids(cfg) if cfg.EVAL_SPLIT == "all" else get_split(cfg)[1]
    if cfg.MAX_IMAGES:
        ids = ids[: int(cfg.MAX_IMAGES)]
    return ids


def tune_ids(cfg) -> List[str]:
    ids = get_split(cfg)[0]
    if cfg.MAX_IMAGES:
        ids = ids[: int(cfg.MAX_IMAGES)]
    return ids
