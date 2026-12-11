import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sweep_watershed_params import select_best_params  # noqa: E402
from watershed_utils import (  # noqa: E402
    clean_mask,
    count_regions,
    dilate_mask,
    format_param_string,
    merge_small_labels,
    parse_param_string,
    split_large_regions,
    watershed_on_mask,
)


def two_touching_discs():
    mask = np.zeros((200, 300), np.uint8)
    cv2.circle(mask, (90, 100), 50, 1, -1)
    cv2.circle(mask, (190, 100), 50, 1, -1)  # discs touch in a narrow neck
    return mask


def test_param_string_roundtrip():
    assert parse_param_string("4.0-1000-0.2") == (4.0, 1000, 0.2)
    assert format_param_string(4.0, 1000, 0.2) == "4.0-1000-0.2"
    assert parse_param_string(format_param_string(16, 5000, 0.5)) == (16.0, 5000, 0.5)


def test_touching_discs_are_separated():
    mask = two_touching_discs()
    assert count_regions(measure_label(mask)) == 1  # one connected blob before the watershed
    labels = watershed_on_mask(mask, threshold=0.5)
    assert count_regions(labels) == 2
    assert labels.min() >= 0  # boundaries are assigned, none left at -1


def test_boundaries_become_background_when_not_assigned():
    labels = watershed_on_mask(two_touching_discs(), threshold=0.5, assign_boundaries=False)
    assert labels.min() == 0


def measure_label(mask):
    from skimage import measure

    return measure.label(mask)


def test_clean_mask_removes_small_objects():
    mask = np.zeros((100, 100), np.uint8)
    mask[10:50, 10:50] = 1      # 1600 px
    mask[80:83, 80:83] = 1      # 9 px
    cleaned = clean_mask(mask, min_component_size=100)
    assert cleaned[20, 20] == 1 and cleaned[81, 81] == 0


def test_split_large_regions_only_splits_big_ones():
    labels = watershed_on_mask(two_touching_discs(), threshold=0.5)
    merged = np.where(labels > 0, 2, 0)  # one large region made of two touching discs
    out = split_large_regions(merged, min_pixels=1000)
    assert count_regions(out) == 2
    untouched = split_large_regions(merged, min_pixels=10**9)
    assert count_regions(untouched) == 1


def test_merge_small_labels():
    labels = np.zeros((100, 100), np.int32)
    labels[:, :60] = 2
    labels[:, 60:] = 3
    labels[10:13, 10:13] = 4        # tiny region inside region 2
    out = merge_small_labels(labels, min_pixels=50)
    assert count_regions(out) == 2 and (out == 4).sum() == 0


def test_dilate_mask_grows_by_one_pixel():
    mask = np.zeros((20, 20), np.uint8)
    mask[10, 10] = 1
    assert dilate_mask(mask, 3).sum() == 9


def test_select_best_params_picks_max_and_breaks_ties_by_sweep_order():
    sweep = pd.DataFrame(
        {
            "mask_name": ["A.tif"] * 3 + ["B.tif"] * 3,
            "spacing": [4.0, 4.0, 8.0] * 2,
            "min_component_size": [1000, 1000, 1000] * 2,
            "threshold": [0.2, 0.3, 0.2] * 2,
            "concomp_count": [5, 7, 7, 2, 2, 1],
        }
    )
    best = select_best_params(sweep).set_index("slide_id")
    assert best.loc["A", "max_CC_params"] == "4.0-1000-0.3"   # first of the two ties
    assert best.loc["B", "max_CC_params"] == "4.0-1000-0.2"
