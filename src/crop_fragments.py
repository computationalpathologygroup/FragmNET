"""Crop every fragment out of its whole-slide image.

For each region mask (<slide_id>_r<i>.tif written by separate_fragments.py) the matching H&E slide
is cropped to the bounding box of the mask (plus a margin) at --image_spacing. Pixels outside the
fragment are set to white, so each output .tif contains a single fragment.

Region masks and slides are matched by name: <slide_id>_r<i>.tif -> <wsi_dir>/<slide_id><wsi_ext>.

Example
    python src/crop_fragments.py \
        --wsi_dir  /path/to/slides \
        --mask_dir /path/to/fragments_mask \
        --out_dir  /path/to/fragments_crop \
        --csv_dir  /path/to/csvs \
        --n_jobs 4
"""
import argparse
import gc
import logging
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

logger = logging.getLogger(__name__)

WHITE = (255, 255, 255)


def get_bbox_with_margin(mask, max_h, max_w, padding=1):
    """Bounding box of the non-zero mask pixels as [x_min, y_min, x_max, y_max], or None if empty."""
    coords = np.where(mask > 0)                 # mask is 2-D now (no [..., 0])
    if coords[0].size == 0:
        return None
    y_min = max(0, coords[0].min() - padding)
    x_min = max(0, coords[1].min() - padding)
    y_max = min(max_h, coords[0].max() + padding)
    x_max = min(max_w, coords[1].max() + padding)
    return [int(x_min), int(y_min), int(x_max), int(y_max)]


def show_preview(full_mask, bbox):
    """Debug helper: show the mask with the crop bounding box (needs a display / notebook)."""
    import matplotlib.pyplot as plt

    x_min, y_min, x_max, y_max = bbox
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(full_mask[..., 0], cmap="gray")
    ax.add_patch(plt.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                               fill=False, edgecolor="red", linewidth=2))
    ax.axis("off")
    plt.show()


def crop_fragment(
    wsi_path,
    mask_path,
    save_path,
    mask_spacing=4.0,
    image_spacing=0.5,
    margin=512,
    tile_size=512,
):
    """Crop one fragment from `wsi_path` using its region mask (wholeslidedata version)."""
    from wholeslidedata.image.wholeslideimage import WholeSlideImage
    from wholeslidedata.interoperability.asap.imagewriter import WholeSlideImageWriter

    if Path(save_path).exists():
        logger.info("Skipping %s: output already exists", save_path)
        return None

    mask_wsi = WholeSlideImage(mask_path, backend="asap")
    image = WholeSlideImage(wsi_path, backend="asap")
    try:
        # --- bounding box of the fragment (low resolution) ---
        full_mask = mask_wsi.get_slide(spacing=mask_spacing).squeeze()      # (h, w)
        mask_h, mask_w = full_mask.shape
        bbox = get_bbox_with_margin(full_mask, mask_h, mask_w)
        if bbox is None:
            logger.warning("Empty mask, skipping: %s", mask_path)
            return None
        x_min, y_min, x_max, y_max = bbox

        # --- bounding box at image resolution, plus margin ---
        real_mask_spacing = mask_wsi.get_real_spacing(mask_spacing)
        real_image_spacing = image.get_real_spacing(image_spacing)
        scale = real_mask_spacing / real_image_spacing            # mask pixels -> image pixels
        downsample = real_image_spacing / image.spacings[0]       # image pixels -> level-0 pixels
        scaled_bbox = [int(v * scale) for v in bbox]

        image_level = image.get_level_from_spacing(image_spacing)
        image_w, image_h = image.shapes[image_level]              # (width, height)
        y_min_hr = max(0, int(y_min * scale) - margin)
        x_min_hr = max(0, int(x_min * scale) - margin)
        y_max_hr = min(image_h, int(y_max * scale) + margin)
        x_max_hr = min(image_w, int(x_max * scale) + margin)
        out_h, out_w = int(y_max_hr - y_min_hr), int(x_max_hr - x_min_hr)
        logger.info("%s: bbox %s -> %s, output size %dx%d", Path(wsi_path).name, bbox, scaled_bbox, out_h, out_w)

        # --- write the cropped, masked image tile by tile ---
        writer = WholeSlideImageWriter()
        writer.write(
            path=str(save_path),
            spacing=real_image_spacing,
            dimensions=(out_w, out_h),
            tile_shape=(tile_size, tile_size, 3),
            jpeg_quality=100,
        )
        for y in range(y_min_hr, y_max_hr, tile_size):
            for x in range(x_min_hr, x_max_hr, tile_size):
                h = min(tile_size, y_max_hr - y)
                w = min(tile_size, x_max_hr - x)

                # x, y are level-0 pixels; width/height are pixels at `image_spacing`
               
                img_patch = image.get_patch(
                    x=int(x * downsample), y=int(y * downsample),
                    width=w, height=h, spacing=image_spacing, center=False,
                )

                # Same area in the low-resolution mask, upsampled to the patch size.
                my, mx = int(y / scale), int(x / scale)
                mask_patch = full_mask[my:my + int(np.ceil(h / scale)), mx:mx + int(np.ceil(w / scale))]
                mask_up = cv2.resize(mask_patch.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

                img_patch = np.array(img_patch)                   # writable copy
                img_patch[mask_up == 0] = WHITE                   # keep only this fragment

                if h != tile_size or w != tile_size:              # the writer needs full tiles
                    pad = ((0, tile_size - h), (0, tile_size - w), (0, 0))
                    img_patch = np.pad(img_patch, pad, mode="constant", constant_values=255)

                writer.write_tile(tile=img_patch, coordinates=(x - x_min_hr, y - y_min_hr))
                del img_patch, mask_patch, mask_up
                gc.collect()
        writer.save()
    finally:
        mask_wsi.close()
        image.close()

    return {
        "wsi_path": wsi_path,
        "mask_path": mask_path,
        "out_path": save_path,
        "processing_bbox": bbox,
        "scaled_bbox": scaled_bbox,
    }


def list_region_files(mask_dir, region_list=None, sheet=None):
    """Region mask file names: from a CSV/XLSX column 'region_path', or every *.tif in mask_dir."""
    if region_list is None:
        return sorted(f for f in os.listdir(mask_dir) if f.endswith(".tif"))
    if region_list.endswith((".xlsx", ".xls")):
        df = pd.read_excel(region_list, sheet_name=sheet or 0, header=0)
    else:
        df = pd.read_csv(region_list)
    return df["region_path"].tolist()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wsi_dir", required=True, help="Directory with the whole-slide images")
    p.add_argument("--mask_dir", required=True, help="Directory with the region masks (<slide_id>_r<i>.tif)")
    p.add_argument("--out_dir", required=True, help="Where to write the cropped fragments")
    p.add_argument("--csv_dir", default=None,
                   help="Where to write bboxes.csv (default: same as --out_dir)")
    p.add_argument("--region_list", default=None,
                   help="Optional CSV/XLSX with a 'region_path' column; default: every .tif in --mask_dir")
    p.add_argument("--sheet", default=None, help="Sheet name when --region_list is an Excel file")
    p.add_argument("--wsi_ext", default=".tif")
    p.add_argument("--mask_spacing", type=float, default=4.0)
    p.add_argument("--image_spacing", type=float, default=0.5)
    p.add_argument("--margin", type=int, default=512, help="Margin (pixels at image spacing) around the fragment")
    p.add_argument("--tile_size", type=int, default=512)
    p.add_argument("--n_jobs", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.makedirs(args.out_dir, exist_ok=True)
    logger.info("Output spacing: %s", args.image_spacing)

    tasks = []
    for mask_file in list_region_files(args.mask_dir, args.region_list, args.sheet):
        name = Path(mask_file).stem                      # <slide_id>_r<i>
        wsi_name = name.rsplit("_r", 1)[0]               # <slide_id>
        out_path = os.path.join(args.out_dir, name + ".tif")
        if os.path.exists(out_path):
            logger.info("Skipping %s: output already exists", name)
            continue
        tasks.append(
            delayed(crop_fragment)(
                wsi_path=os.path.join(args.wsi_dir, wsi_name + args.wsi_ext),
                mask_path=os.path.join(args.mask_dir, mask_file),
                save_path=out_path,
                mask_spacing=args.mask_spacing,
                image_spacing=args.image_spacing,
                margin=args.margin,
                tile_size=args.tile_size,
            )
        )
    logger.info("%d fragments to crop", len(tasks))

    results = [r for r in Parallel(n_jobs=args.n_jobs)(tasks) if r is not None]

    # Save the results to a CSV file
    csv_dir = args.csv_dir or args.out_dir
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, "bboxes.csv")

    if results:
        pd.DataFrame(results).to_csv(csv_path, index=False)
        logger.info("Saved %s", csv_path)
    else:
        logger.warning("No fragments were cropped; %s was not written", csv_path)


if __name__ == "__main__":
    main()
