# Skin Lesion Segmentation and Registration to Evaluate Lesion Change (ISIC 2017)

A fully classical (no deep learning) pipeline that follows a skin lesion over time, evaluated
on the **ISIC 2017** dataset. The method is based on:

> F. Navarro, M. Escudero-Viñolo, J. Bescós, **"Accurate Segmentation and Registration of Skin
> Lesion Images to Evaluate Lesion Change"**, *IEEE Journal of Biomedical and Health
> Informatics*, 23(2), 501–508, 2019.

The pipeline has three stages:

1. **Segmentation.** *LF-SLIC* superpixels, i.e. SLIC seeded around SIFT keypoints. Superpixels
   touching the border start as skin (N₀). The skin set then grows through repeated
   **mean-shift clustering** and **Grubbs' outlier test** (significance α). The **Hough
   transform** removes hair, ruler and bubble artifacts.
2. **Registration.** *SP-SIFT*: SIFT descriptors computed only on the support region
   (lesion or skin) that a keypoint belongs to. These are matched with a ratio test, and a
   RANSAC homography is fitted.
3. **Change evaluation.** Two visits of the same lesion are segmented and registered, then
   the lesion diameters are compared in mm.

Everything runs on the **CPU; no GPU is needed**.

---

## 1. Repository layout

```
DIP Code/
├── main.py                 ← entry point (argparse): runs any/all experiments
├── main.ipynb              ← runs main.py cell by cell and shows every result (local or Colab)
├── config.py               ← ALL paths, constants and hyper-parameters (edit here)
├── requirements.txt
├── README.md
├── src/                    ← the method
│   ├── data.py             ISIC 2017 loading, diagnosis metadata, tuning/test split
│   ├── preprocess.py       dermoscope field-of-view (FOV) circle + shading correction
│   ├── slic.py             SLIC with arbitrary seeds and per-seed spacing S_k
│   ├── lf_slic.py          LF-SLIC: SIFT anchors → Gaussian seeds → SLIC
│   ├── labeling.py         superpixel graph, bw, N₀, mean shift, Grubbs' test
│   ├── artifacts.py        Hough lines / circles / ellipses, artifact superpixels
│   ├── segment.py          full segmentation pipeline + Otsu baseline
│   ├── sp_sift.py          SP-SIFT descriptors
│   ├── registration.py     detection, matching, RANSAC, warping; SURF fallback
│   ├── distortions.py      synthetic 2nd captures with exact ground-truth H
│   ├── evolution.py        simulated follow-ups, Feret diameter, Δdiameter
│   ├── metrics.py          Jaccard/Dice/Accuracy, matching precision/recall, corner error
│   └── visualize.py        every figure
├── experiments/
│   ├── 01_tune_alpha.py    α sweep on the validation set
│   ├── 02_segmentation.py  Table I, Fig. 5, Fig. 8 + ablations
│   ├── 03_registration.py  Fig. 6, Fig. 7 (+ Fig. 4 example)
│   ├── 04_evolution.py     Table II (simulated)
│   ├── demo.py             one image, every intermediate step
│   └── common.py           parallel map, table writers
└── results/                ← created by main.py
    ├── figures/  *.png
    ├── tables/   *.csv, *.md, best_alpha.json
    ├── masks/    predicted mask of every test image
    └── registration/  <id>_<distortion>.jpg: original | second capture | aligned back (SP-SIFT)
```

## 2. Data

**ISIC 2017** (ISIC Challenge, Part 1: lesion segmentation) provides dermoscopic images with
manual lesion masks. Download these files from <https://challenge.isic-archive.com/data/#2017>:

| File | Contents | Used for |
|---|---|---|
| `ISIC-2017_Validation_Data.zip` | 150 images | tuning α |
| `ISIC-2017_Validation_Part1_GroundTruth.zip` | 150 masks | tuning α |
| `ISIC-2017_Test_v2_Data.zip` | 600 images | evaluation |
| `ISIC-2017_Test_v2_Part1_GroundTruth.zip` | 600 masks | evaluation |
| `ISIC-2017_Test_v2_Part3_GroundTruth.csv` | diagnosis per image (optional) | per-diagnosis table |

Extract them like this:

```
DIP Project/
├── DIP Code/                                   (this repository)
└── Dataset/
    └── ISIC 2017 Dataset/
        ├── ISIC-2017_Validation_Data/              ISIC_0001769.jpg, ...
        ├── ISIC-2017_Validation_Part1_GroundTruth/ ISIC_0001769_segmentation.png, ...
        ├── ISIC-2017_Test_v2_Data/                 ISIC_0012086.jpg, ...
        ├── ISIC-2017_Test_v2_Part1_GroundTruth/    ISIC_0012086_segmentation.png, ...
        └── ISIC-2017_Test_v2_Part3_GroundTruth.csv
```

- Images are resized so that the longer side is at most 768 px (`ISIC_MAX_SIDE`).
- **Tuning:** all 150 validation images are used to choose α (`N_TUNE_IMAGES`).
- **Evaluation:** the official **600-image test set** (`EVAL_SPLIT = "test"`);
  `EVAL_SPLIT = "all"` evaluates on validation + test.
- Without the Part 3 CSV everything still runs; the diagnosis column is then "Unknown".

## 3. Installation

### Local (Windows / Linux / macOS), Python ≥ 3.9

```bash
cd "DIP Project/DIP Code"
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1      Windows (cmd): .venv\Scripts\activate.bat
# Linux / macOS:          source .venv/bin/activate
pip install -r requirements.txt
```

A virtual environment is not strictly required. It keeps the pinned OpenCV 4.x
(`opencv-python<5`) separate from other projects; OpenCV 5 removed KAZE/AKAZE, which are
needed as the SURF substitute.

### Google Colab

1. Upload the whole `DIP Project` folder (with `DIP Code/` and `Dataset/`) to *My Drive*.
2. Open `DIP Code/main.ipynb` in Colab and run the first cell. It mounts Drive, `cd`s into the
   code and installs the requirements. No GPU runtime is needed.

`config.py` finds the data automatically. It checks, in order:
- the `DIP_PROJECT_ROOT` environment variable;
- `../Dataset` next to the code;
- `/content/drive/MyDrive/DIP Project`.

You can also pass `--data-root`.

## 4. Running

```bash
python main.py                          # all experiments: tune → seg → reg → eval → demo
python main.py --exp demo --image ISIC_0012086
python main.py --exp seg reg            # selected experiments
python main.py --exp seg --n-images 20  # quick run on 20 images
python main.py --exp seg --alpha 0.91   # fixed α instead of the tuned one
python main.py --split all              # evaluate on validation + test
python main.py --show                   # also open the figures
python main.py --data-root /path/to/Dataset --out /path/to/results --n-jobs 4
```

| flag | meaning |
|---|---|
| `--exp {all,tune,seg,reg,eval,demo}` | experiments to run (several allowed) |
| `--image ID` | image used by the demo (default: `DEMO_IMAGE` = ISIC_0014941) |
| `--n-images N` | limit images per experiment |
| `--alpha A` | fixed Grubbs α (skips the tuning file) |
| `--split {test,all}` | evaluation images |
| `--data-root`, `--out` | dataset folder / results folder |
| `--n-jobs` | parallel workers (−1 = all cores) |
| `--show`, `--no-save` | display figures / do not write anything |

From Python or the notebook: `import main; res = main.main(["--exp", "seg"])` returns
all the result tables as pandas objects.

**Runtime:** about 3 hours for the whole `python main.py` on a laptop CPU with 3 workers
(`--n-jobs 3`): α tuning ≈ 13 min, segmentation ≈ 27 min, registration ≈ 1.5–2 h,
evolution ≈ 27 min. Registration keeps a per-image cache (`results/cache/registration/`),
so an interrupted run resumes where it stopped.

**Reproducibility:** every random choice is seeded from `SEED` (42) and the image id.
Results do not depend on the number of workers.

## 5. Outputs

| Result | file(s) in `results/` | produced by |
|---|---|---|
| Fig. 1 (workflow) | `demo_<id>_*.png` together | demo |
| Fig. 2 SLIC vs LF-SLIC | `figures/demo_<id>_fig2_superpixels.png` | demo |
| Fig. 3 labelling iterations | `figures/demo_<id>_fig3_labelling.png` | demo |
| Hough artifacts | `figures/demo_<id>_artifacts.png` | demo |
| α selection | `tables/alpha_sweep.*`, `tables/best_alpha.json`, `figures/alpha_curve.png` | tune |
| **Table I** | `tables/table1.*`, `tables/seg_summary.*`, `figures/seg_methods.png` | seg |
| Fig. 5 box plots | `figures/fig5_boxplot.png` | seg |
| Fig. 8 failure cases | `figures/fig8_failures.png` (best: `seg_best_examples.png`) | seg |
| per-diagnosis analysis | `tables/seg_by_diagnosis.*` | seg |
| Fig. 4 matches | `figures/fig4_matches_sift.png`, `fig4_matches_sp-sift.png`, `registration_example.png` | reg |
| Fig. 6 distortions | `figures/fig6_distortions.png` | reg |
| **Fig. 7** precision / recall | `tables/fig7_precision_recall.*`, `figures/fig7_precision_recall.png` | reg |
| **Table II** | `tables/table2.*`, `figures/evolution_scatter.png`, `evolution_example.png` | eval |
| Per-image results | `masks/<id>.png`, `registration/<id>_<distortion>.jpg`, `tables/seg_per_image.csv`, `tables/reg_per_pair.csv`, `tables/evolution_pairs.csv`, `tables/alpha_sweep_per_image.csv` | all |

**Table I** lists the five best ISIC 2017 challenge entries (Top 1–5) and the reference
Proposed-1/2, followed by the re-run of the same method on this code: Proposed-1 (re-run, all
test images) and Proposed-2 (re-run, test images whose lesion lies fully inside the image). The ablations and baselines (grid SLIC, Otsu, no
artifact removal, last-iteration stopping) are in `tables/seg_summary.*`.

Tables and figures show our results next to the reference values (`REF_*` in `config.py`).

Figs. 2, 3, 4 and 6 illustrate one representative image, ISIC_0014941 (change it with
`--image` or `DEMO_IMAGE`); every
table, Fig. 5, Fig. 7 and Fig. 8 is computed over the whole image set.

## 6. Results (ISIC 2017 test set)

All numbers below come from one full run with the default `config.py`. Reference values
are listed next to them in every table in `results/tables/`.

### α selection (150 validation images)

The Grubbs significance α was swept on the validation set (`figures/alpha_curve.png`).
The best value is **α = 0.89** (validation Jaccard 0.496, accuracy 0.874). The curve is flat
around it: the reference α = 0.91 gives Jaccard 0.496 as well.

### Segmentation (Table I)

| Method | Jaccard | Dice | Accuracy | Images |
|---|---|---|---|---|
| Top 1 | 0.765 | 0.849 | 0.934 | – |
| Top 2 | 0.762 | 0.847 | 0.932 | – |
| Top 3 | 0.760 | 0.844 | 0.934 | – |
| Top 4 | 0.758 | 0.842 | 0.934 | – |
| Top 5 | 0.754 | 0.839 | 0.934 | – |
| Proposed-1 (reference) | 0.769 | 0.854 | 0.955 | – |
| Proposed-2 (reference) | 0.846 | 0.938 | 0.960 | – |
| Proposed-1 (re-run) | 0.527 | 0.631 | 0.851 | 600 |
| Proposed-2 (re-run) | 0.556 | 0.661 | 0.898 | 498 |

Proposed-2 (lesions fully inside the image) scores higher than Proposed-1: lesions that
touch the image border are the hardest case. Ablations and baselines are in
`tables/seg_summary.*`, per-diagnosis scores in `tables/seg_by_diagnosis.*`.

### Registration (Fig. 7, 600 images × 4 synthetic captures)

SP-SIFT per distortion:

| Distortion | Precision | Recall | Registered | Reference precision | Reference recall |
|---|---|---|---|---|---|
| Scale | 0.851 | 0.656 | 93.8 % | 0.900 | 0.850 |
| Light | 0.726 | 0.775 | 73.0 % | 0.998 | 0.951 |
| Orientation | 0.918 | 0.690 | 96.2 % | 0.997 | 0.975 |
| Viewpoint | 0.548 | 0.211 | 51.3 % | 0.791 | 0.254 |

All distortions together:

| Method | Precision | Recall | Mean corner error (px) |
|---|---|---|---|
| SIFT | 0.775 | 0.657 | 144 |
| SURF→KAZE | 0.768 | 0.541 | 150 |
| SP-SIFT | 0.761 | 0.582 | 192 |

Scale and orientation are registered reliably (precision above 0.85, more than 93 % of the
captures aligned). Light and viewpoint are the hardest distortions, the same ordering as
in the reference. A capture counts as registered when its corner error is below 10 px; the
mean corner error is dominated by the failed viewpoint and light captures.

### Lesion evolution (Table II, 435 simulated pairs)

| Category | Pairs | True Δ (mm) | Estimated Δ (mm) | ε mean (mm) | ε median (mm) | ε with true H (mm) |
|---|---|---|---|---|---|---|
| No change | 145 | 0.00 | −0.06 | 2.32 | 0.89 | 2.00 |
| Short time | 145 | 1.25 | 1.33 | 2.41 | 1.42 | 1.96 |
| Mid/large time | 145 | 4.44 | 4.23 | 2.83 | 1.86 | 2.29 |
| Overall | 435 | 1.90 | 1.83 | 2.52 | 1.31 | 2.08 |

The mean estimated change follows the true change in every category. The per-pair error
stays about the same with the true homography, so it comes mainly from segmentation rather
than registration. All 435 pairs were registered. mm values assume `MM_PER_PIXEL = 0.03`.

## 7. Implementation choices

Several details of the method are not fully specified, so the choices below were made.
Each one has a switch in `config.py`, so the plain version can be run too.

**Pre-processing (our additions)**
- **Field of view.** Many dermoscopic images have a dark circular vignette. The rule
  "superpixels touching the image border are skin (N₀)" would then treat the black rim as
  skin, and the dark lesion would be "similar" to it. We fit a circle to the rim
  (`preprocess.fov_mask`, robust Kasa fit). Superpixels mostly outside it are marked as
  vignette: they are non-lesion but excluded from all statistics. N₀ is the set of
  superpixels touching the frame or the vignette (`USE_FOV_MASK`). Images without a
  vignette are not affected.
- **Shading correction.** A quadratic surface is fitted to the outer FOV band and divided
  out, so the fall-off towards the rim does not look like lesion (`USE_SHADING_CORRECTION`).
  SIFT anchors are detected only inside the FOV.

**Segmentation**
- **Mean-shift bandwidth.** With bw_MS = bw (the largest distance between neighbouring
  superpixels), skin and lesion often merge into one cluster, which gives J = 0. We use
  `MS_BANDWIDTH_SCALE · bw` (0.25).
- **5-D feature scaling.** With raw pixel coordinates, the spatial distance dominates and
  every superpixel becomes its own cluster. Coordinates are weighted by `MS_SPATIAL_WEIGHT`
  (0.2), the same normalisation idea as SLIC.
- **Grubbs statistic.** We use the textbook G = d/σ (`GRUBBS_FORM = "standard"`). The squared
  form d²/σ (`"squared"`) is not scale-invariant and stops the growth after about 2
  iterations. The critical value is the standard two-sided Grubbs value from Student's t.
- **Region rules.** A candidate superpixel is tested against the adjacent skin region closest
  in colour (`TEST_NEAREST_REGION_ONLY`). Regions without any original N₀ superpixel are
  ignored (`REQUIRE_ANCHORED_REGIONS`). Without these two rules, absorbed lesion superpixels
  form their own "skin" cluster and the skin leaks into the lesion.
- **Stopping rule** (our addition, `STOP_CRITERION = "contrast"`). The skin set can keep
  growing past the lesion edge, one superpixel at a time, until the lesion vanishes. Instead
  of stopping only when no superpixel passes the test (`"final"`), we keep every iteration's
  mask and score its boundary by the Lab colour difference between a 5-px inner band and a
  5-px outer band. Late iterations often keep only the dark core of the lesion, which gives
  the highest score but a far too small mask. We therefore return the earliest iteration
  whose score reaches 70 % of the best one (`CONTRAST_SELECT_FRAC = 0.7`, chosen on the
  validation set: mean J 0.475 → 0.495). Masks below 1 % of the field of view are ignored
  (`MIN_LESION_FRACTION`).
- **Post-processing** (our addition): keep the largest component and fill holes.
- **Artifacts.**
  - Lines come from `HoughLinesP` on a black-hat hair map; circles from `HoughCircles`.
  - Ellipses are found by fitting closed contours (OpenCV has no Hough ellipse detector).
  - A lesion superpixel is moved to N if at least 30 % of it is artifact.
- **Speed.** Segmentation runs at half resolution (`PROCESS_SCALE = 0.5`). Masks are
  resized back, and all metrics are computed at the loaded resolution.

**Registration**
- **SURF** is patented and absent from pip OpenCV builds. When it is unavailable, KAZE is
  used instead and labelled `SURF->KAZE` (`SURF_FALLBACK`). KAZE is a Hessian-based float
  detector/descriptor, the closest freely available equivalent. Its threshold is lowered
  (`KAZE_THRESHOLD = 3e-4`) because the default finds too few points on smooth skin.
- **SP-SIFT support regions.** Each descriptor is computed inside the region its keypoint
  belongs to. We use the segmentation: regions are lesion, skin and outside the FOV
  (`SPSIFT_REGIONS = "lesion"`). Raw superpixels are available as `"superpixels"`, but they
  are not repeatable between captures and match worse. Pixels outside the region are
  replaced by the nearest in-region pixel (`SPSIFT_FILL = "replicate"`), which tested better
  than the region mean.
- **Keypoint masks.** Keypoints are detected only inside the FOV and the real image area.
  The dermoscope rim and the blank canvas of a warped image would otherwise produce corner
  features that move with the camera.
- **Minimum matches.** A homography needs 4 matches; with exactly 3, an affine transform is
  used (see §8).

**Evaluation**
- **Image sets.** Segmentation and registration use all 600 test images; α is tuned on all
  150 validation images, so no test image is used for tuning.
- **Synthetic captures** (Fig. 6) are generated with known homographies, so precision and
  recall are exact. Every test image gets 4 captures (scale, light, orientation, viewpoint).
  A match is correct if it lies within 3 px of the true projection. Recall is
  TP / (number of keypoints that have a true correspondent).
- **Lesion evolution.** ISIC 2017 has one capture per lesion, so follow-up visits are
  simulated:
  - the lesion is grown about its centroid by a known diameter change:
    no change, short (0.5–2 mm), or mid/large (3–6 mm, plus darkening);
  - it is blended back with a feathered mask;
  - the image is re-captured with a new rotation (±15°), scale (0.9–1.1), shift and gain.

  Every test image whose lesion, before and after growth, stays inside the image is used
  once: 435 pairs, 145 per category.

  ISIC 2017 does not give the pixel spacing, so **`MM_PER_PIXEL = 0.03` is an assumption**.
  All mm values scale with it.
- **Diameter** is the maximum Feret (caliper) diameter (`DIAMETER_METHOD`).

## 8. Notes on the original article

1. **Dice formula** is printed without the factor 2: Dice = |A∩B| / (|A|+|B|). The
   correct form is 2|A∩B| / (|A|+|B|). The printed form can never exceed 0.5, so the
   reported Dice values (0.85–0.94) must have been computed with the correct form, which
   is the one we use.
2. **"A homography can be estimated from 3 matched points":** a homography has 8 degrees of
   freedom and needs ≥ 4 correspondences; 3 points only fix an affine transform.
3. **Eq. (1)** divides the squared colour distance by σ, which is dimensionally
   inconsistent (units of colour, not a z-score); see §7.
4. **"An error of 0.23 mm, i.e. 0.04 % of a 6 mm lesion":** 0.23 / 6 ≈ **3.8 %**.
5. The SURF reference is dated 2016 instead of 2006 (Bay et al., ECCV 2006).
6. Accuracy is printed as `ACC = TP + TN/(TP + TN + FP + FN)`; the numerator is missing its
   parentheses, (TP + TN).

## 9. Dependencies

numpy, scipy, opencv-python (4.x, < 5), scikit-image, pandas, matplotlib,
joblib, tqdm, ipykernel (for the notebook). Versions are in `requirements.txt`. Tested with
Python 3.11 and OpenCV 4.11 / 4.14.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Muhammad Sharjeel.
