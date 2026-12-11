#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

# Repository root = parent of the folder this script is in
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
CODE_DIR=$(dirname "${SCRIPT_DIR}")

# Paths (edit if needed)
WSI_DIR=${CODE_DIR}/data/slides                  # whole-slide images
MASK_DIR=${CODE_DIR}/output/fragments_mask    # output of separate_fragments.sh
OUT_DIR=${CODE_DIR}/output/fragments_crop     # cropped fragments
CSV_DIR=${CODE_DIR}/output/csvs               # bboxes.csv

# Step 3 of 3: crop the slide image by each fragment mask.
python3 ${CODE_DIR}/src/crop_fragments.py \
    --wsi_dir  ${WSI_DIR} \
    --mask_dir ${MASK_DIR} \
    --out_dir  ${OUT_DIR} \
    --csv_dir  ${CSV_DIR} \
    --n_jobs   4