# All paths and hyper-parameters.
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Tuple

# Environment and default paths
IN_COLAB: bool = "google.colab" in sys.modules                          # True when running inside Google Colab.
CODE_DIR: Path = Path(__file__).resolve().parent                        # Directory containing this code.
COLAB_PROJECT_ROOT: Path = Path("/content/drive/MyDrive/DIP Project")   # Project root on Google Drive.


def _default_project_root() -> Path:
    # Pick the project root from the environment, local disk or Colab.
    env = os.environ.get("DIP_PROJECT_ROOT")
    if env:
        return Path(env)
    local = CODE_DIR.parent
    if (local / "Dataset").exists():
        return local
    if IN_COLAB or COLAB_PROJECT_ROOT.exists():
        return COLAB_PROJECT_ROOT
    return local


def _r(start: float, stop: float, step: float) -> Tuple[float, ...]:
    # Generate a floating-point range including the stop value.
    n = int(round((stop - start) / step)) + 1
    return tuple(round(start + i * step, 4) for i in range(n))


@dataclass
class Config:
    # Paths
    PROJECT_ROOT: Path = field(default_factory=_default_project_root)  # Root directory of the project.
    DATA_ROOT: Optional[Path] = None          # Root directory for the dataset.
    RESULTS_DIR: Optional[Path] = None        # Directory for storing experiment results.
    ISIC_SUBDIR: str = "ISIC 2017 Dataset"    # Directory containing the extracted ISIC 2017 datasets.
    ISIC_MAX_SIDE: int = 768                  # Maximum image dimension after resizing.

    # General
    SEED: int = 42                            # Random seed for reproducibility.
    N_JOBS: int = -1                          # Number of parallel workers (-1 uses all cores).
    PROCESS_SCALE: float = 0.5                # Image scale used for segmentation.
    N_TUNE_IMAGES: Optional[int] = None       # Validation images used to tune alpha (None uses all 150).
    EVAL_SPLIT: str = "test"                  # Evaluation split: "test" (600 images) or "all" (validation + test).
    MAX_IMAGES: Optional[int] = None          # Maximum number of images for quick runs.
    BORDER_MARGIN_PX: int = 2                 # Minimum distance of the lesion from the image border.
    DEMO_IMAGE: Optional[str] = "ISIC_0014941"  # Image ID for the demo and single-image figures (None uses the first test image).

    # Custom dark-vignette effect for field-of-view simulation.
    USE_FOV_MASK: bool = True                 # Enable the field-of-view mask.
    FOV_REL_THRESH: float = 0.7               # Dark-pixel threshold relative to the 90th percentile.
    FOV_ERODE_PX: int = 10                    # Erosion applied to the fitted circle.
    FOV_MIN_FRACTION: float = 0.4             # Minimum valid field-of-view fraction.
    VIGNETTE_SP_FRACTION: float = 0.2         # Outside fraction above which a superpixel is vignette.
    USE_SHADING_CORRECTION: bool = True       # Enable brightness fall-off correction.
    SHADING_BAND_FRAC: float = 0.15           # Outer band width assumed to be skin.

    # SLIC
    SLIC_COMPACTNESS: float = 10.0            # Compactness parameter m.
    SLIC_MAX_ITER: int = 10                   # Maximum number of SLIC iterations.
    SLIC_MIN_SIZE: int = 8                    # Minimum superpixel size before merging.
    GRID_N_SUPERPIXELS: int = 400             # Number of superpixels for the grid-SLIC baseline.

    # LF-SLIC (SIFT-guided seeds)
    SIFT_N_FEATURES: int = 300                # Number of SIFT keypoints used as anchors.
    LF_N_SEEDS: int = 350                     # Number of seeds sampled around the anchors.
    LF_SIGMA_FRAC: float = 0.02               # Sampling spread as a fraction of the image diagonal.
    LF_MIN_SEED_DIST: float = 4.0             # Minimum distance between seeds in pixels.
    LF_BG_GRID_SUPERPIXELS: int = 120         # Number of background grid superpixels.
    LF_S_MIN: float = 4.0                     # Minimum superpixel spacing in pixels.

    # Labelling: mean shift + Grubbs' test
    ALPHA: float = 0.91                       # Grubbs significance level.
    USE_TUNED_ALPHA: bool = True              # Use best_alpha.json if it exists.
    ALPHA_GRID: Tuple[float, ...] = _r(0.70, 0.99, 0.01)  # Alpha values swept during tuning.
    MS_BANDWIDTH_SCALE: float = 0.25          # Mean-shift bandwidth scale (1.0 = full bandwidth).
    MS_SPATIAL_WEIGHT: float = 0.2            # Weight of (x, y) in the 5-D features.
    MS_MAX_ITER: int = 100                    # Maximum number of mean-shift iterations.
    RECLUSTER_EACH_ITER: bool = True          # Re-run mean shift in every iteration.
    LABEL_MAX_ITER: int = 300                 # Maximum number of labelling iterations.
    GRUBBS_MIN_REGION: int = 3                # Minimum region size for Grubbs' test.
    SIGMA_FLOOR: float = 0.0                  # Minimum region colour standard deviation.
    MERGE_SMALL_REGIONS: bool = False         # Merge regions with M < 3 into the nearest one.
    REQUIRE_ANCHORED_REGIONS: bool = True     # Require each region to contain a border superpixel.
    TEST_NEAREST_REGION_ONLY: bool = True     # Test only the closest neighbouring region.
    GRUBBS_FORM: str = "standard"             # Grubbs statistic: "squared" (d^2/sigma) or "standard" (d/sigma).
    STOP_CRITERION: str = "contrast"          # Stop rule: "final" (last iteration) or "contrast" (best boundary contrast).
    CONTRAST_BAND_PX: int = 5                 # Band width for the contrast criterion.
    CONTRAST_SELECT_FRAC: float = 0.7         # First iteration reaching this fraction of the best contrast (1.0 = best).
    MIN_LESION_FRACTION: float = 0.01         # Minimum lesion mask fraction.
    KEEP_LARGEST_COMPONENT: bool = True       # Keep only the largest component (our addition).
    FILL_HOLES: bool = True                   # Fill holes in the lesion mask (our addition).

    # Artifact removal (Hough transform)
    REMOVE_ARTIFACTS: bool = True             # Enable artifact removal.
    HAIR_BLACKHAT_KERNEL: int = 9             # Black-hat kernel size for thin dark hair.
    HAIR_BLACKHAT_THRESH: int = 18            # Grey-level threshold for the hair map.
    HOUGH_LINE_THRESHOLD: int = 40            # Accumulator votes for a line.
    HOUGH_LINE_MIN_LEN_FRAC: float = 0.12     # Minimum line length as a fraction of min(H, W).
    HOUGH_LINE_MAX_GAP: int = 4               # Maximum gap between line segments.
    LINE_THICKNESS: int = 3                   # Thickness of drawn line artifacts.
    DETECT_CIRCLES: bool = True               # Enable circle detection.
    HOUGH_CIRCLE_DP: float = 1.2              # Accumulator resolution ratio for circles.
    HOUGH_CIRCLE_PARAM1: float = 120.0        # Upper Canny threshold for circles.
    HOUGH_CIRCLE_PARAM2: float = 45.0         # Accumulator threshold for circles.
    CIRCLE_MIN_R: int = 6                     # Minimum circle radius.
    CIRCLE_MAX_R: int = 40                    # Maximum circle radius.
    DETECT_ELLIPSES: bool = True              # Enable ellipse detection.
    ELLIPSE_MIN_AXIS: float = 8.0             # Minimum ellipse axis length.
    ELLIPSE_MAX_AXIS: float = 80.0            # Maximum ellipse axis length.
    ELLIPSE_MAX_ASPECT: float = 3.0           # Maximum ellipse aspect ratio.
    ELLIPSE_FIT_FRACTION: float = 0.9         # Fraction of contour points that must lie on the ellipse.
    ARTIFACT_MIN_FRACTION: float = 0.3        # Artifact fraction that moves a superpixel to N.

    # Registration (SIFT / SURF / SP-SIFT)
    REG_SIFT_N_FEATURES: int = 1000           # Number of SIFT features for registration.
    SURF_HESSIAN: float = 400.0               # SURF Hessian threshold.
    SURF_FALLBACK: str = "KAZE"               # Replacement detector when SURF is unavailable.
    KAZE_THRESHOLD: float = 3e-4              # KAZE detector threshold.
    SPSIFT_FILL: str = "replicate"            # Fill outside a region: "replicate" or "mean".
    SPSIFT_REGIONS: str = "lesion"            # Descriptor regions: "lesion" or "superpixels".
    REG_SCALE: float = 1.0                    # Image scale used for registration.
    MATCH_RATIO: float = 0.8                  # Lowe ratio test threshold.
    MATCH_TOL_PX: float = 3.0                 # Maximum error for a correct match in pixels.
    RANSAC_REPROJ_THRESH: float = 3.0         # RANSAC reprojection threshold in pixels.
    N_REG_IMAGES: Optional[int] = None        # Images for the registration experiment (None uses all).

    # Synthetic capture changes
    DISTORTION_TYPES: Tuple[str, ...] = ("scale", "light", "orientation", "viewpoint")  # Distortion types to test.
    LIGHT_GAIN_RANGE: Tuple[float, float] = (0.45, 0.75)     # Brightness gain range.
    LIGHT_GAMMA_RANGE: Tuple[float, float] = (1.2, 1.6)      # Gamma correction range.
    LIGHT_VIGNETTE_RANGE: Tuple[float, float] = (0.2, 0.4)   # Vignette strength range.
    ROTATION_RANGE_DEG: Tuple[float, float] = (20.0, 340.0)  # Rotation angle range in degrees.
    SCALE_DOWN_RANGE: Tuple[float, float] = (0.5, 0.8)       # Downscaling factor range.
    SCALE_UP_RANGE: Tuple[float, float] = (1.25, 1.6)        # Upscaling factor range.
    VIEWPOINT_MAX_FRAC: float = 0.25          # Maximum corner shift as a fraction of image size.
    FILL_VALUE: int = 255                     # Background colour after warping.

    # Lesion evolution (simulated)
    MM_PER_PIXEL: float = 0.03                # Assumed pixel size in mm (not given by ISIC).
    DIAMETER_METHOD: str = "feret"            # Diameter method: "feret" (max caliper) or "equivalent" (circle).
    N_EVOLUTION_PAIRS: Optional[int] = None   # Image pairs per category (None uses all usable images).
    SHORT_GROWTH_MM: Tuple[float, float] = (0.5, 2.0)   # Growth range for short-time pairs in mm.
    LONG_GROWTH_MM: Tuple[float, float] = (3.0, 6.0)    # Growth range for long-time pairs in mm.
    LONG_DARKEN: float = 0.85                 # Darkening factor for long-time pairs.
    EVO_ROT_DEG: float = 15.0                 # Maximum rotation between visits in degrees.
    EVO_SCALE_RANGE: Tuple[float, float] = (0.9, 1.1)   # Scale range between visits.
    EVO_SHIFT_FRAC: float = 0.05              # Maximum shift between visits as a fraction of size.
    EVO_LIGHT_GAIN_RANGE: Tuple[float, float] = (0.85, 1.05)  # Brightness gain range between visits.
    FEATHER_PX: int = 5                       # Blending width for the grown lesion.

    # Reference results used for comparison
    REF_TABLE1: dict = field(default_factory=lambda: {
        "Top 1":      (0.765, 0.849, 0.934),
        "Top 2":      (0.762, 0.847, 0.932),
        "Top 3":      (0.760, 0.844, 0.934),
        "Top 4":      (0.758, 0.842, 0.934),
        "Top 5":      (0.754, 0.839, 0.934),
        "Proposed-1": (0.769, 0.854, 0.955),
        "Proposed-2": (0.846, 0.938, 0.960),
    })                                        # Jaccard, Dice and accuracy per method.
    REF_FIG7: dict = field(default_factory=lambda: {
        # Precision and recall per method.
        "scale":       {"SIFT": (0.708, 0.865), "SURF": (0.917, 0.196), "SP-SIFT": (0.900, 0.850)},
        "light":       {"SIFT": (0.998, 0.945), "SURF": (0.979, 0.821), "SP-SIFT": (0.998, 0.951)},
        "orientation": {"SIFT": (0.999, 0.967), "SURF": (0.988, 0.982), "SP-SIFT": (0.997, 0.975)},
        "viewpoint":   {"SIFT": (0.409, 0.016), "SURF": (0.800, 0.071), "SP-SIFT": (0.791, 0.254)},
    })
    REF_TABLE2: dict = field(default_factory=lambda: {
        # GT evolution, estimated evolution, error (mm) and matched features.
        "No change": (0.00, 0.01, 0.01, 64.32),
        "Short time": (1.28, 1.46, 0.18, 12.93),
        "Mid/large time": (4.51, 5.15, 0.60, 3.23),
        "Overall": (1.63, 1.86, 0.23, 26.56),
    })
    REF_ALPHA: float = 0.91                   # Best alpha.

    def __post_init__(self) -> None:
        # Fill default paths and convert them to Path objects.
        self.PROJECT_ROOT = Path(self.PROJECT_ROOT)
        if self.DATA_ROOT is None:
            self.DATA_ROOT = self.PROJECT_ROOT / "Dataset"
        if self.RESULTS_DIR is None:
            self.RESULTS_DIR = CODE_DIR / "results"
        self.DATA_ROOT = Path(self.DATA_ROOT)
        self.RESULTS_DIR = Path(self.RESULTS_DIR)

    # Derived paths
    @property
    def IMAGES_DIR(self) -> Path:
        # Directory containing the ISIC 2017 data.
        return self.DATA_ROOT / self.ISIC_SUBDIR

    @property
    def META_TXT(self) -> Path:
        # Diagnosis CSV for the test set.
        return self.IMAGES_DIR / "ISIC-2017_Test_v2_Part3_GroundTruth.csv"

    @property
    def FIG_DIR(self) -> Path:
        # Directory for saved figures.
        return self.RESULTS_DIR / "figures"

    @property
    def TABLE_DIR(self) -> Path:
        # Directory for saved tables.
        return self.RESULTS_DIR / "tables"

    @property
    def MASK_DIR(self) -> Path:
        # Directory for saved masks.
        return self.RESULTS_DIR / "masks"

    @property
    def REG_DIR(self) -> Path:
        # Directory for registered image pairs.
        return self.RESULTS_DIR / "registration"

    @property
    def TUNED_ALPHA_FILE(self) -> Path:
        # File storing the tuned alpha.
        return self.TABLE_DIR / "best_alpha.json"

    def make_dirs(self) -> None:
        # Create all result directories.
        for d in (self.RESULTS_DIR, self.FIG_DIR, self.TABLE_DIR, self.MASK_DIR, self.REG_DIR):
            d.mkdir(parents=True, exist_ok=True)

    def summary(self) -> str:
        # Return a readable summary of the main settings.
        lines = [
            f"Running on      : {'Google Colab' if IN_COLAB else 'local machine'}",
            f"Code dir        : {CODE_DIR}",
            f"Project root    : {self.PROJECT_ROOT}",
            f"Dataset         : ISIC 2017",
            f"Images dir      : {self.IMAGES_DIR}  (exists={self.IMAGES_DIR.exists()})",
            f"Metadata        : {self.META_TXT}  (exists={self.META_TXT.exists()})",
            f"Results dir     : {self.RESULTS_DIR}",
            f"Process scale   : {self.PROCESS_SCALE}",
            f"Alpha (default) : {self.ALPHA}   use tuned: {self.USE_TUNED_ALPHA}",
            f"Eval split      : {self.EVAL_SPLIT}   max images: {self.MAX_IMAGES}",
            f"Workers (n_jobs): {self.N_JOBS}",
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        # Convert the config to a dict with string paths.
        d = asdict(self)
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}


# Default instance, imported as: from config import CFG
CFG = Config()

if __name__ == "__main__":
    print(CFG.summary())
