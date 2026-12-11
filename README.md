# FragmNET: fragment-level prostate cancer classification in TURP slides

FragmNET classifies the individual tissue fragments on TURP whole-slide images (WSIs) as
benign or malignant and derives a slide-level prediction from them. It accompanies the paper
*Deep Learning for Fragment-Level Prostate Cancer Prediction in TURP Slides*.

This repository currently contains the pre-processing: finding the fragments on a slide,
saving each as a mask, and cropping the H&E image to each fragment.

```
tissue mask ──► 1. sweep_watershed_params ──► best parameters per slide
                2. separate_fragments     ──► one mask per fragment (<slide_id>_r<i>.tif)
                3. crop_fragments         ──► one image crop per fragment
```

## Setup

```bash
pip install -r requirements.txt
```
Also needs [wholeslidedata](https://github.com/DIAGNijmegen/pathology-whole-slide-data) with the ASAP backend (not installed by `requirements.txt`).

## Usage

Run from the repository root. Put tissue masks in `data/bg_masks/` and slides in `data/slides/`
(both are ignored by git). Each step has a matching script in `scripts/`.

```bash
# 1. best parameters per slide
python src/sweep_watershed_params.py --mask_dir data/bg_masks \
    --out_csv output/csvs/param_sweep_results.csv --best_csv output/csvs/best_params.csv

# 2. one mask per fragment
python src/separate_fragments.py --mask_dir data/bg_masks \
    --out_dir output/fragments_mask --params_csv output/csvs/best_params.csv

# 3. crop the slide by each fragment mask
python src/crop_fragments.py --wsi_dir data/slides \
    --mask_dir output/fragments_mask --out_dir output/fragments_crop --csv_dir output/csvs
```

Use `--help` on any script for all options.

## Tests

```bash
pytest tests
```

## Note

Do not commit patient data, slides or label images. `data/` and `output/` are git-ignored.
