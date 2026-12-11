"""Separate the tissue fragments of each slide with a watershed and save every fragment as its own mask.

For each slide the selected parameters (spacing-min_component_size-threshold, see
sweep_watershed_params.py) are used to
    1. clean the tissue mask and run the marker-controlled watershed,
    2. split very large regions with progressively lower thresholds,
    3. merge very small regions into their nearest neighbour,
    4. save each remaining fragment as <slide_id>_r<i>.tif (dilated by one 3x3 step),
       plus a PNG preview with the bounding boxes.
Existing region masks are not overwritten.

Example
    python src/separate_fragments.py \
        --mask_dir   /path/to/masks \
        --out_dir    /path/to/fragments_mask \
        --params_csv /path/to/csvs/best_params.csv \
        --n_jobs 4
"""
import argparse
import logging
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless (SLURM): never try to open a window
import matplotlib.colors as mcolors  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from skimage import measure  # noqa: E402

from watershed_utils import (  # noqa: E402
    clean_mask,
    count_regions,
    dilate_mask,
    merge_small_labels,
    parse_param_string,
    split_large_regions,
    watershed_on_mask,
)

logger = logging.getLogger(__name__)

FALLBACK_THRESHOLDS = (0.2, 0.3, 0.4, 0.5)  # tried if the selected threshold gives a single region
LARGE_REGION_PIXELS = 1_000_000  # regions at least this large are split again
SMALL_REGION_PIXELS = 100_000  # regions smaller than this are merged into a neighbour
DILATION_KERNEL = 3


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------
def save_mask_as_tif(arr, path, spacing, tile_size=512):
    """Write a 2-D mask as a tiled ASAP .tif at the given spacing."""
    from wholeslidedata.interoperability.asap.imagewriter import WholeSlideMaskWriter

    arr = arr[:, :, None]
    writer = WholeSlideMaskWriter()
    shape = arr.shape
    writer.write(
        path=str(path),
        spacing=spacing,
        dimensions=(shape[1], shape[0]),
        tile_shape=(tile_size, tile_size),
    )

    for col in range(0, shape[1] + tile_size, tile_size):
        for row in range(0, shape[0] + tile_size, tile_size):
            tile = arr[row:row + tile_size, col:col + tile_size]
            if len(tile) == 0:
                continue
            if tile.shape[0] != tile_size or tile.shape[1] != tile_size:
                pad = ((0, tile_size - tile.shape[0]), (0, tile_size - tile.shape[1]), (0, 0))
                tile = np.pad(tile, pad, mode="constant")
            writer.write_tile(tile=tile.squeeze(), coordinates=(col, row))
    writer.save()


def save_preview(labels, regions, path):
    """Save a PNG of the fragment labels (random colours) with a red box around every fragment."""
    unique_labels = np.unique(labels)
    n = len(unique_labels)

    base = []
    for name in ("Paired", "Set1", "tab20", "tab20c", "tab20b"):
        base += list(plt.get_cmap(name).colors)
    rng = np.random.default_rng(42)
    rng.shuffle(base)
    colors = [(0, 0, 0)] + [base[i % len(base)] for i in range(max(n - 1, 0))]  # label 0 = black
    cmap = mcolors.ListedColormap(colors)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(np.searchsorted(unique_labels, labels), cmap=cmap, vmin=0, vmax=max(n - 1, 1),
              interpolation="nearest")
    for region in regions:
        minr, minc, maxr, maxc = region.bbox
        ax.add_patch(plt.Rectangle((minc, minr), maxc - minc, maxr - minr,
                                   fill=False, edgecolor="red", linewidth=1))
    ax.axis("off")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def get_bboxes(regions, padding=1):
    """Bounding boxes as (row, col, height, width), padded by `padding` pixels."""
    return [
        (
            int(r.bbox[0] - padding),
            int(r.bbox[1] - padding),
            int(r.bbox[2] - r.bbox[0] + padding * 2),
            int(r.bbox[3] - r.bbox[1] + padding * 2),
        )
        for r in regions
    ]


# --------------------------------------------------------------------------
# Main per-slide pipeline
# --------------------------------------------------------------------------
def find_save_regions(mask_path, processing_spacing, min_component_size, threshold, out_dir):
    """Separate the fragments of one slide mask and save each as its own mask. Returns a summary dict."""
    from wholeslidedata.image.wholeslideimage import WholeSlideImage

    # --- load and clean ---
    mask_wsi = WholeSlideImage(mask_path, backend="asap")
    real_spacing = mask_wsi.get_real_spacing(processing_spacing)
    mask = mask_wsi.get_slide(spacing=processing_spacing).squeeze()
    mask = clean_mask(mask, min_component_size)
    logger.info("%s: mask %s, threshold %.2f", Path(mask_path).name, mask.shape, threshold)

    # --- initial watershed (with fallback thresholds if nothing was split) ---
    labels = watershed_on_mask(mask, threshold)
    if count_regions(labels) <= 1:
        for th in FALLBACK_THRESHOLDS:
            labels_try = watershed_on_mask(mask, th)
            if count_regions(labels_try) > 1:
                logger.info("Fallback threshold %.1f gives %d regions", th, count_regions(labels_try))
                labels = labels_try
                break

    # --- post-processing ---
    labels = split_large_regions(labels, min_pixels=LARGE_REGION_PIXELS)
    labels = merge_small_labels(labels, min_pixels=SMALL_REGION_PIXELS)

    regions = measure.regionprops(labels)
    logger.info("%s: %d final regions", Path(mask_path).name, len(regions))

    # --- save ---
    os.makedirs(out_dir, exist_ok=True)
    preview_path = Path(out_dir) / (Path(mask_path).stem + ".png")
    save_preview(labels, regions, preview_path)

    for i, region in enumerate(regions):
        out_path = Path(out_dir) / f"{Path(mask_path).stem}_r{i + 1}.tif"
        if out_path.exists():
            logger.info("Skipping existing: %s", out_path)
            continue
        region_mask = dilate_mask(labels == region.label, DILATION_KERNEL)
        save_mask_as_tif(region_mask, out_path, real_spacing)

    return {
        "mask_path": mask_path,
        "num_regions": len(regions),
        # "bboxes": get_bboxes(regions),
        "region_labels": [r.label for r in regions],
    }


def process_slide(slide_id, param_str, mask_dir, out_dir):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    spacing, min_component_size, threshold = parse_param_string(param_str)
    return find_save_regions(
        mask_path=f"{mask_dir}/{slide_id}.tif",
        processing_spacing=spacing,
        min_component_size=min_component_size,
        threshold=threshold,
        out_dir=out_dir,
    )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mask_dir", required=True, help="Directory with <slide_id>.tif tissue masks")
    p.add_argument("--out_dir", required=True, help="Where to write the region masks")
    p.add_argument("--params_csv", required=True,
                   help="CSV with one row per slide: slide_id and the selected parameters")
    p.add_argument("--param_column", default="max_CC_params",
                   help="Column holding 'spacing-min_component_size-threshold' (default: max_CC_params)")
    p.add_argument("--slide_ids", nargs="+", default=None,
                   help="Only process these slide ids (default: every slide in --params_csv)")
    p.add_argument("--n_jobs", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    df = pd.read_csv(args.params_csv)[["slide_id", args.param_column]].copy()
    if args.slide_ids:
        df = df[df["slide_id"].isin(args.slide_ids)]
    logger.info("Processing %d slides", len(df))

    os.makedirs(args.out_dir, exist_ok=True)
    results = Parallel(n_jobs=args.n_jobs)(
        delayed(process_slide)(slide_id, param_str, args.mask_dir, args.out_dir)
        for slide_id, param_str in zip(df["slide_id"], df[args.param_column])
    )

    # df["results"] = results
    # df.to_csv(f"{args.out_dir}/watershed_full_results.csv", index=False)


if __name__ == "__main__":
    main()
