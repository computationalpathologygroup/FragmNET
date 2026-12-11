#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

# Run from the repository root, wherever the script is located
SCRIPT_DIR=$(dirname "$(readlink -f "$0")")
cd "$SCRIPT_DIR/.." || exit 1

# Paths (relative to the repository root; edit if needed)
MASK_DIR=data/bg_masks
OUT_DIR=output
CSV_DIR=${OUT_DIR}/csvs
mkdir -p ${CSV_DIR}

# Step 1 of 3: parameter sweep. best_params.csv is read by separate_fragments.sh.
python3 src/sweep_watershed_params.py \
    --mask_dir ${MASK_DIR} \
    --out_csv  ${CSV_DIR}/param_sweep_results.csv \
    --best_csv ${CSV_DIR}/best_params.csv \
    --n_jobs   4
