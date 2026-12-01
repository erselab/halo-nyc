#!/bin/bash
#SBATCH --job-name=halo_prior_corr
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --mem=0
#SBATCH --cpus-per-task=16
#SBATCH -N 1
#SBATCH --time=12:00:00
#SBATCH -o runs/prior_corr.%A_%a.out
#SBATCH -e runs/prior_corr.%A_%a.err
#SBATCH -p atmos2
#SBATCH -A ltmurray_lab
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user="sean.crowell@rochester.edu"
#SBATCH --exclusive
#
# Prior-covariance sensitivity: the M3T joint 6-flight inversion with a
# spatially correlated prior on EVERY category, instead of diagonal for
# landfill / wastewater / other and 5 km only for natural_gas.
#
# Motivation (inventory comparison, figures/inventory_comparison/): with
# diagonal per-cell covariance over ~119k core cells, the implied prior
# uncertainty on a category total is only a few percent, so the core total is
# effectively fixed by the prior (EDGAR/EPA scale factors 0.99-1.00, posterior
# 1-sigma intervals of M3T/EDGAR/EPA nowhere near overlapping). Correlating the
# per-cell errors raises the aggregate prior uncertainty and lets the data move
# regional totals. Per-cell relative stddev is unchanged (1.0).
#
#   index 0: all categories 5 km      (~99 neighbours / cell)
#   index 1: all categories 20 km     (~1560 neighbours / cell)
# Spherical model: correlation reaches exactly 0 at the stated range.
#
# Base = runs/inv_m3t_6flight/config.ini (the M3T control, current paths,
# mdm_stddev=0.025, leg offsets on, buffer on). Requires the goe chi_square
# patch of 2026-12-01 (observation-space prior term), otherwise the 20 km run
# stalls in a sparse LU of Sa.
#
# Submit from bayes_opt/:   sbatch scripts/run_prior_correlation.sh
# Compare afterwards with:
#   python scripts/inventory_comparison.py --bundles m3t=runs/inv_m3t_6flight \
#       m3t_corr5=runs/m3t_corr5km_6flight m3t_corr20=runs/m3t_corr20km_6flight \
#       --out figures/prior_correlation

set -euo pipefail
cd /scratch/scrowel3_lab/halo-nyc/bayes_opt

PYTHON=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python3
BASE_CONFIG=runs/inv_m3t_6flight/config.ini
FLIGHTS=20230726_1,20230726_2,20230728_1,20230728_2,20230805,20230809

LENGTHS=(5 20)
L=${LENGTHS[$SLURM_ARRAY_TASK_ID]}
echo "=== correlation length=${L} km (all categories)  job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} ==="

"$PYTHON" run_halo.py "$BASE_CONFIG" \
    --flights "$FLIGHTS" \
    --inventory m3t \
    --save "$(pwd)/runs/m3t_corr${L}km_6flight" \
    --set category_spatial.default="$L" \
    --set category_spatial.natural_gas="$L"
