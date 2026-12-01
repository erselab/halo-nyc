#!/bin/bash
#SBATCH --job-name=halo_exclude_legs
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --mem=0
#SBATCH --cpus-per-task=16
#SBATCH -N 1
#SBATCH --time=8:00:00
#SBATCH -o runs/exclude_legs.%A_%a.out
#SBATCH -e runs/exclude_legs.%A_%a.err
#SBATCH -p atmos2
#SBATCH -A ltmurray_lab
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user="sean.crowell@rochester.edu"
#SBATCH --exclusive
#
# M3T joint 6-flight inversion with the persistent large-scale leg residuals
# removed from the flux solve ([background] exclude_legs, halo_oe.background.
# flag_excluded_legs). Legs are those with |posterior leg-mean z| above a
# threshold in the M3T control (figures/inventory_comparison/leg_tests.csv);
# the same legs are significant under M3T, EDGAR and EPA, so the selection is
# not prior-specific. The background (planar fit + leg offsets) is still built
# from all receptors; only the solve drops them.
#
#   index 0: |z| > 5   8 legs, 1253 of 8078 receptors
#   index 1: |z| > 3  14 legs, 2139 of 8078 receptors
#
# Purpose: check whether, without these legs, a domain scale per category is
# well-behaved (scripts/category_scalar_preview.py on the new bundle: natural
# gas should be positive and stable vs. the scalar prior sd). Prior covariance
# is the M3T control's (diagonal, natural_gas 5 km).
#
# Submit from bayes_opt/:   sbatch scripts/run_exclude_legs.sh

set -euo pipefail
cd /scratch/scrowel3_lab/halo-nyc/bayes_opt

PYTHON=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python3
BASE_CONFIG=runs/inv_m3t_6flight/config.ini
FLIGHTS=20230726_1,20230726_2,20230728_1,20230728_2,20230805,20230809

TAGS=(z5 z3)
LEGS=(
  "20230726_1:0, 20230726_1:2, 20230728_1:0, 20230728_1:4, 20230728_1:6, 20230728_2:0, 20230728_2:1, 20230809:9"
  "20230726_1:0, 20230726_1:1, 20230726_1:2, 20230726_1:3, 20230726_2:7, 20230728_1:0, 20230728_1:4, 20230728_1:5, 20230728_1:6, 20230728_2:0, 20230728_2:1, 20230805:0, 20230809:8, 20230809:9"
)
TAG=${TAGS[$SLURM_ARRAY_TASK_ID]}
EXCL=${LEGS[$SLURM_ARRAY_TASK_ID]}
echo "=== exclude legs (${TAG}): ${EXCL}  job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} ==="

"$PYTHON" run_halo.py "$BASE_CONFIG" \
    --flights "$FLIGHTS" \
    --inventory m3t \
    --save "$(pwd)/runs/m3t_exlegs_${TAG}_6flight" \
    --set background.exclude_legs="$EXCL"
