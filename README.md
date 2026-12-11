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
scripts/                     one run script per step (bash, SLURM headers included)
tests/test_watershed_utils.py
data/                        put your input here (not tracked by git)
  bg_masks/                  tissue masks, one .tif per slide
  slides/                    whole-slide images
output/                      results (not tracked by git)
  csvs/                      best_params.csv, bboxes.csv, ...
  fragments_mask/            one mask per fragment
  fragments_crop/            one cropped image per fragment
requirements.txt
```

## Requirements

- Python 3.9+
- `pip install -r requirements.txt`
- **wholeslidedata** with the **ASAP** backend (reads the slides and masks and writes the
  fragment masks and crops in steps 1-3)

wholeslidedata is not installed by `requirements.txt`. Install it following its own
documentation, or use an environment/container that already has it. ASAP must be on
`PYTHONPATH`.

## Input

- Binary tissue masks, one `.tif` per slide, named `<slide_id>.tif`. By default every
  `.tif` in `--mask_dir` is used; `--name_filter TEXT` keeps only files whose name contains TEXT.
- The whole-slide images, named `<slide_id>.tif` (change the extension with `--wsi_ext`).

## Usage

Run from the repository root. All paths below are placeholders; the scripts in `scripts/` run
the same commands with the folders above.

**1. Find the best parameters per slide**
```bash
python src/sweep_watershed_params.py \
    --mask_dir  data/bg_masks \
    --out_csv   output/csvs/param_sweep_results.csv \
    --best_csv  output/csvs/best_params.csv \
    --n_jobs 4
```
The watershed is run for every combination of processing spacing (4, 8, 16, 32),
minimum component size (1000, 5000, 10000) and marker threshold (0.2-0.5). For each slide the
combination giving the most fragments is chosen. If several combinations tie, the first in
sweep order is used. `best_params.csv` has the columns `slide_id, max_CC_params, concomp_count`;
`max_CC_params` is written as `spacing-min_component_size-threshold`, e.g. `4.0-1000-0.2`.
The grid can be changed with `--spacings`, `--min_sizes` and `--thresholds` (plain numbers
separated by spaces, e.g. `--spacings 4 8`).

**2. Save each fragment as a mask**
```bash
python src/separate_fragments.py \
    --mask_dir   data/bg_masks \
    --out_dir    output/fragments_mask \
    --params_csv output/csvs/best_params.csv \
    --n_jobs 4
```
Processes every slide in the CSV; use `--slide_ids ID1 ID2 ...` for a subset.
Writes `<slide_id>_r<i>.tif` per fragment, a preview `<slide_id>.png`, and
`watershed_full_results.csv` to the output folder.

**3. Crop the image by each fragment mask**
```bash
python src/crop_fragments.py \
    --wsi_dir  data/slides \
    --mask_dir output/fragments_mask \
    --out_dir  output/fragments_crop \
    --csv_dir  output/csvs \
    --n_jobs 4
```
Writes one cropped `.tif` per fragment (pixels outside the fragment are white) and
`bboxes.csv` to `--csv_dir` (default: `--out_dir`). Optional: `--region_list list.xlsx
--sheet SHEET` crops only the fragments listed in the column `region_path` (a CSV also works).
Other options: `--wsi_ext`, `--mask_spacing`, `--image_spacing`, `--margin`, `--tile_size`.
Existing outputs are skipped, so delete a partly written crop before re-running it.

Every script has `--help`. The `scripts/*.sh` files are bash scripts with SLURM headers; run
them with `bash scripts/<name>.sh` or `sbatch` (from the repository root).

## Tests

```bash
pytest tests
```
The tests cover `watershed_utils.py` and the best-parameter selection, and need neither
wholeslidedata nor ASAP.

## Notes

- Fragments smaller than 100,000 px are merged into the nearest region; regions of
  1,000,000 px or more are split again with lower thresholds. These limits are in
  `watershed_utils.py`.
- `crop_fragments.py` reads the masks at a fixed spacing (`--mask_spacing`, default 4.0),
  while fragments may be saved at other spacings. Check the crops on a few slides.
- Do not commit patient data, slides, or label images to this repository. `data/` and
  `output/` are ignored by git.
