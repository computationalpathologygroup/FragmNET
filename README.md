# FragmNET: fragment-level prostate cancer classification in TURP slides

FragmNET classifies the individual tissue fragments (chips) on transurethral resection of the
prostate (TURP) whole-slide images (WSIs) as benign or malignant, and derives a slide-level
prediction from the fragment-level predictions. It accompanies the paper
*Deep Learning for Fragment-Level Prostate Cancer Prediction in TURP Slides*.

A TURP slide contains many separate fragments, so the first step is to find them. **This
repository currently contains that pre-processing part**: it splits the tissue on a WSI into
individual fragments, saves each fragment as its own mask, and crops the H&E image to each
fragment. The resulting fragment crops are the input for the classification models.

```
tissue mask ──► 1. sweep_watershed_params ──► best parameters per slide (CSV)
                2. separate_fragments     ──► one mask per fragment  <slide_id>_r<i>.tif
                3. crop_fragments         ──► image crop per fragment
                                               └─► fragment-level classification
```

## Repository layout

```
src/
  watershed_utils.py         core functions (watershed, split/merge, dilation); no slide I/O
  sweep_watershed_params.py  step 1: parameter sweep + best parameter per slide
  separate_fragments.py      step 2: save every fragment as a mask
  crop_fragments.py          step 3: crop the WSI by each fragment mask
scripts/                     SLURM examples (one per step)
tests/test_watershed_utils.py
requirements.txt
```

## Requirements

- Python 3.9+
- `pip install -r requirements.txt`
- **wholeslidedata** with the **ASAP** backend (used by steps 1 and 2 to read and write masks)
- **digitalpathology** / pathology-common (used by step 3 to read and write images)

wholeslidedata and digitalpathology are not installed by `requirements.txt`. Install them
following their own documentation, or use an environment/container that already has them.
ASAP must be on `PYTHONPATH` (the SLURM scripts add `/opt/ASAP/bin`).

## Input

- A directory of binary tissue masks (one file per slide, file name contains the slide id).
  By default only files whose name contains `HE` are used (`--name-filter`).
- The whole-slide images (for step 3).

## Usage

Run from the repository root. All paths below are placeholders.

**1. Find the best parameters per slide**
```bash
python src/sweep_watershed_params.py \
    --mask-dir  /path/to/masks \
    --out-csv   /path/to/sweep.csv \
    --best-csv  /path/to/best_params.csv \
    --n-jobs 4
```
The watershed is run for every combination of processing spacing (4, 8, 16, 32),
minimum component size (1000, 5000, 10000) and marker threshold (0.2-0.5). For each slide the
combination giving the most fragments is chosen. If several combinations tie, the first in
sweep order is used. `best_params.csv` has the columns `slide_id, max_CC_params, concomp_count`;
`max_CC_params` is written as `spacing-min_component_size-threshold`, e.g. `4.0-1000-0.2`.

**2. Save each fragment as a mask**
```bash
python src/separate_fragments.py \
    --mask-dir   /path/to/masks \
    --out-dir    /path/to/fragments \
    --params-csv /path/to/best_params.csv \
    --n-jobs 4
```
Processes every slide in the CSV; use `--slide-ids ID1 ID2 ...` for a subset.
Writes `<slide_id>_r<i>.tif` per fragment, a preview `<slide_id>.png`, and
`watershed_full_results.csv`.

**3. Crop the image by each fragment mask**
```bash
python src/crop_fragments.py \
    --wsi-dir  /path/to/wsis \
    --mask-dir /path/to/fragments \
    --out-dir  /path/to/crops \
    --n-jobs 4
```
Optional: `--region-list list.xlsx --sheet SHEET` crops only the fragments listed in the
column `region_path` (a CSV also works). Other options: `--wsi-ext`, `--mask-spacing`,
`--image-spacing`, `--margin`, `--tile-size`. Writes `bboxes.csv` to the output folder.

Every script has `--help`. The `scripts/*.sh` files are SLURM examples; edit `CODE_DIR`
and the data paths before use.

## Tests

```bash
pytest tests
```
The tests cover `watershed_utils.py` and the best-parameter selection, and need neither
wholeslidedata nor digitalpathology.

## Notes

- Fragments smaller than 100,000 px are merged into the nearest region; regions of
  1,000,000 px or more are split again with lower thresholds. These limits are in
  `watershed_utils.py`.
- `crop_fragments.py` reads masks at a fixed spacing (`--mask-spacing`, default 4.0), while
  fragments may be saved at other spacings. Check the crops on a few slides.
- Do not commit patient data, slides, or label images to this repository.
