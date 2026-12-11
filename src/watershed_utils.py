"""Shared building blocks for separating touching tissue fragments in a TURP slide.

Only numpy / OpenCV / SciPy / scikit-image is used here (no WSI I/O), so every
function can be unit-tested on small synthetic masks.

Pipeline (see Figure 2 of the paper):
    binary tissue mask -> clean_mask -> watershed_on_mask (distance transform,
    markers, watershed) -> split_large_regions -> merge_small_labels
"""
import logging

import cv2
import numpy as np
import scipy.ndimage as ndi
from skimage import measure, morphology

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Parameter strings ("spacing-min_component_size-threshold", e.g. "4.0-1000-0.2")
# --------------------------------------------------------------------------
def parse_param_string(param_str):
    """'4.0-1000-0.2' -> (4.0, 1000, 0.2)"""
    spacing, min_size, threshold = str(param_str).split("-")
    return float(spacing), int(float(min_size)), float(threshold)


def format_param_string(spacing, min_size, threshold):
    """(4.0, 1000, 0.2) -> '4.0-1000-0.2'  (inverse of parse_param_string)"""
    return f"{float(spacing)}-{int(min_size)}-{float(threshold)}"


# --------------------------------------------------------------------------
# Mask cleaning
# --------------------------------------------------------------------------
def clean_mask(mask, min_component_size):
    """Binarise `mask` and drop connected components smaller than `min_component_size` pixels."""
    mask = np.asarray(mask) > 0
    mask = morphology.remove_small_objects(mask, min_size=min_component_size)
    return mask.astype(np.uint8)


def count_regions(labels):
    """Number of labelled regions (background label 0 is not counted)."""
    unique = np.unique(labels)
    return int(len(unique) - (1 if 0 in unique else 0))


# --------------------------------------------------------------------------
# Watershed
# --------------------------------------------------------------------------
def assign_boundary_to_nearest_label(labels):
    """Give every watershed boundary pixel (label -1) the label of its nearest labelled pixel."""
    labels = labels.copy()
    boundary = labels < 0
    if not np.any(boundary):
        return labels

    _, indices = ndi.distance_transform_edt(boundary, return_indices=True)
    labels[boundary] = labels[tuple(indices[:, boundary])]
    return labels


def watershed_on_mask(binary_mask, threshold=0.2, assign_boundaries=True, return_distance=False):
    """Marker-controlled watershed that splits touching components of a binary mask.

    Markers ("sure foreground") are the pixels whose distance to the background
    exceeds `threshold` x (maximum distance in the mask).

    Args:
        binary_mask: 2-D array, non-zero = tissue.
        threshold: fraction (0-1) of the maximum distance transform used for the markers.
            Lower values give fewer, larger markers; higher values split more aggressively.
        assign_boundaries: if True, watershed boundary pixels are assigned to the nearest
            region (used when saving regions). If False they become background (used when
            only counting regions in the parameter sweep).
        return_distance: also return the Euclidean distance transform (e.g. for Figure 2C).

    Returns:
        labels (int32): 0 = background, fragments are labelled 2, 3, ...
        (and the distance transform if `return_distance`).
    """
    binary = (np.asarray(binary_mask) > 0).astype(np.uint8) * 255

    dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

    _, sure_fg = cv2.threshold(dist_transform, threshold * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)

    # Background -> 1, markers -> 2, 3, ...; unknown (tissue that is not a marker) -> 0.
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    unknown = cv2.subtract(binary, sure_fg)
    markers[unknown == 255] = 0

    markers = cv2.watershed(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR), markers)

    labels = markers.copy()
    labels[labels == 1] = 0  # background
    if assign_boundaries:
        labels = assign_boundary_to_nearest_label(labels)
    else:
        labels[labels == -1] = 0  # boundary lines

    if return_distance:
        return labels, dist_transform
    return labels


# --------------------------------------------------------------------------
# Post-processing of the watershed labels
# --------------------------------------------------------------------------
def split_large_regions(labels, min_pixels=1_000_000, thresholds=(0.5, 0.4, 0.3, 0.2)):
    """Re-run the watershed on regions with at least `min_pixels` pixels.

    Thresholds are tried from `thresholds` in order; the first one that yields more than
    one region is used. Regions that cannot be split are kept as they are. Labels are
    renumbered from 2.
    """
    new_labels = np.zeros_like(labels)
    current_label = 2

    for region in measure.regionprops(labels):
        region_mask = labels == region.label

        if region.area < min_pixels:
            new_labels[region_mask] = current_label
            current_label += 1
            continue

        logger.info("Large region (%d px) -> trying to split", region.area)
        split_done = False
        for th in thresholds:
            ws_labels = watershed_on_mask(region_mask.astype(np.uint8), threshold=th)
            n = count_regions(ws_labels)
            logger.info("  threshold %.1f -> %d regions", th, n)
            if n > 1:
                for lab in np.unique(ws_labels):
                    if lab == 0:
                        continue
                    new_labels[ws_labels == lab] = current_label
                    current_label += 1
                split_done = True
                break

        if not split_done:
            logger.info("  could not split, keeping region as is")
            new_labels[region_mask] = current_label
            current_label += 1

    return new_labels


def merge_small_labels(labels, min_pixels=100_000):
    """Merge every region smaller than `min_pixels` into the nearest other region.

    Repeats until no region is smaller than `min_pixels` (or nothing can be merged).
    """
    labels = labels.copy()

    while True:
        unique_labels = np.unique(labels)
        unique_labels = unique_labels[unique_labels > 0]
        sizes = np.bincount(labels.ravel())
        small_labels = [lab for lab in unique_labels if sizes[lab] < min_pixels]

        if not small_labels:
            break

        changed = False
        for lab in small_labels:
            region_mask = labels == lab
            distance = ndi.distance_transform_edt(~region_mask)

            other_labels = labels.copy()
            other_labels[region_mask] = 0
            valid = other_labels > 0
            if not np.any(valid):
                continue

            idx = np.unravel_index(np.argmin(distance + (~valid) * 1e6), distance.shape)
            target = other_labels[idx]
            labels[region_mask] = target
            logger.info("Merged region %d -> %d", lab, target)
            changed = True

        if not changed:
            break

    return labels


def dilate_mask(mask, kernel_size=3):
    """Binary dilation with a square kernel (used on every saved region mask)."""
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.dilate((np.asarray(mask) > 0).astype(np.uint8), kernel)
