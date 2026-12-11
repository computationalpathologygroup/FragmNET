"""Parameter sweep for the watershed fragment separation.

For every slide mask the watershed is run for each combination of
    processing spacing x minimum component size x marker threshold
and the number of resulting fragments is recorded. For each slide the combination
that yields the largest number of fragments ("max_CC_params") is then selected.

Outputs
    --out_csv   one row per (slide, parameter combination) with the fragment count
    --best_csv  one row per slide with its selected parameters, e.g. "4.0-1000-0.2"
                (spacing-min_component_size-threshold). This is the file read by
                separate_fragments.py.

Example
    python src/sweep_watershed_params.py \
        --mask_dir /path/to/masks \
        --out_csv  /path/to/csvs/param_sweep_results.csv \
        --best_csv /path/to/csvs/best_params.csv \
        --n_jobs 4
"""
import argparse
import glob
import logging
import os
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from watershed_utils import clean_mask, count_regions, format_param_string, watershed_on_mask

logger = logging.getLogger(__name__)

DEFAULT_SPACINGS = (4.0,  32.0)
DEFAULT_MIN_SIZES = [1000, 10000]
DEFAULT_THRESHOLDS = (0.2, 0.4)


def sweep_slide(task):
    """Run the full parameter grid on one slide mask. Returns a list of result rows."""
    mask_path, spacings, min_sizes, thresholds = task

    # Imported here so that the module can be imported (and tested) without wholeslidedata.
    from wholeslidedata.image.wholeslideimage import WholeSlideImage

    mask_name = os.path.basename(mask_path)
    wsi = WholeSlideImage(mask_path, backend="asap")

    rows = []
    for spacing in spacings:
        try:
            mask = wsi.get_slide(spacing=spacing).squeeze()
        except Exception as e:  # spacing not available for this slide
            logger.warning("Skipping %s at spacing %s: %s", mask_name, spacing, e)
            continue

        for min_size in min_sizes:
            cleaned = clean_mask(mask, min_size)  # same cleaning for all thresholds
            for threshold in thresholds:
                labels = watershed_on_mask(cleaned, threshold)
                rows.append(
                    {
                        "mask_name": mask_name,
                        "spacing": spacing,
                        "min_component_size": min_size,
                        "threshold": threshold,
                        "concomp_count": count_regions(labels),
                    }
                )
    return rows


def select_best_params(sweep_df):
    """Per slide, pick the parameter combination with the most fragments.

    Ties are resolved in favour of the first combination in sweep order
    (spacing, then min_component_size, then threshold, all ascending).
    """
    df = sweep_df.reset_index(drop=True).copy()
    df["slide_id"] = df["mask_name"].map(lambda name: Path(name).stem)
    df["max_CC_params"] = [
        format_param_string(s, m, t)
        for s, m, t in zip(df["spacing"], df["min_component_size"], df["threshold"])
    ]
    best_idx = df.groupby("slide_id", sort=False)["concomp_count"].idxmax()
    return df.loc[best_idx, ["slide_id", "max_CC_params", "concomp_count"]].reset_index(drop=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mask_dir", required=True, help="Directory with the tissue masks (*.tif)")
    p.add_argument("--out_csv", required=True, help="Where to write the full sweep results")
    p.add_argument("--best_csv", default=None,
                   help="Where to write the selected parameters (default: <out_csv stem>_best.csv)")
    p.add_argument("--name_filter", default=None,
                   help="Only use masks whose file name contains this text (case-insensitive); "
                        "default: no filter")
    p.add_argument("--spacings", type=float, nargs="+", default=list(DEFAULT_SPACINGS))
    p.add_argument("--min_sizes", type=int, nargs="+", default=list(DEFAULT_MIN_SIZES))
    p.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    p.add_argument("--n_jobs", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    mask_paths = sorted(glob.glob(os.path.join(args.mask_dir, "*.tif")))
    if args.name_filter:
        mask_paths = [p for p in mask_paths if args.name_filter.upper() in os.path.basename(p).upper()]

    logger.info("Found %d slide masks", len(mask_paths))

    tasks = [(p, args.spacings, args.min_sizes, args.thresholds) for p in mask_paths]
    n_combos = len(args.spacings) * len(args.min_sizes) * len(args.thresholds)
    logger.info("%d parameter combinations per slide", n_combos)

    # One worker task per slide: the mask is read inside the worker, so large arrays
    # are not pickled and sent between processes for every parameter combination.
    with Pool(processes=args.n_jobs) as pool:
        per_slide = list(tqdm(pool.imap(sweep_slide, tasks), total=len(tasks), desc="Slides"))

    sweep_df = pd.DataFrame([row for rows in per_slide for row in rows])
    sweep_df.to_csv(args.out_csv, index=False)
    logger.info("Sweep results saved to %s", args.out_csv)

    best_csv = args.best_csv or str(Path(args.out_csv).with_name(Path(args.out_csv).stem + "_best.csv"))
    select_best_params(sweep_df).to_csv(best_csv, index=False)
    logger.info("Selected parameters saved to %s", best_csv)


if __name__ == "__main__":
    main()
