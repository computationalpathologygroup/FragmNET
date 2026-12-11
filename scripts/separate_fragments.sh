#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4


# Run from the repository root, wherever the script is located
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
cd "$SCRIPT_DIR/.." || exit 1

# Paths (relative to the repository root; edit if needed)
MASK_DIR=data/bg_masks
OUT_DIR=output
PARAMS_CSV=${OUT_DIR}/csvs/best_params.csv

# Step 2 of 3: save every fragment as its own mask.
# Add "--slide_ids <id> <id> ..." to process only some slides (default: every slide in the CSV).
python3 src/separate_fragments.py \
    --mask_dir   ${MASK_DIR} \
    --out_dir    ${OUT_DIR}/fragments_mask \
    --params_csv ${PARAMS_CSV} \
    --n_jobs 4
