#!/bin/bash
#SBATCH --job-name=halo_corr_split
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --mem=0
#SBATCH --cpus-per-task=16
#SBATCH -N 1
#SBATCH --time=12:00:00
#SBATCH -o runs/corr_split.%A_%a.out
#SBATCH -e runs/corr_split.%A_%a.err
#SBATCH -p atmos
#SBATCH -A ltmurray_lab
#SBATCH --mail-type=FAIL,END
#SBATCH --exclusive
#
# Which category drives the prior-correlation sensitivity? The "20 km" run of
# scripts/run_prior_correlation.sh changed two things at once: natural gas 5 -> 20 km
# and landfill / wastewater / other 0 (independent) -> 20 km. Under M6 its NYC box is
# 19.5 Gg/yr against 84.5 for the control. These runs separate the two:
#
#   index 0: natural gas 20 km; landfill, wastewater, other independent (as control)
#   index 1: natural gas 5 km (as control); landfill, wastewater, other 20 km
#
# Base = runs/inv_m3t_6flight/config.ini (the same base as the 5 km / 20 km runs, so
# the four bundles differ only in [category_spatial]). The atmos nodes (~500 GB) are
# used because the all-20 km run ran out of memory on a 118 GB atmos2 node.
#
# Submit from bayes_opt/:   sbatch scripts/run_prior_correlation_split.sh
# Then re-solve all of them under M6 from the saved factors:
#   python scripts/m6_factor_followups.py priors

set -euo pipefail
cd /scratch/scrowel3_lab/halo-nyc/bayes_opt

PYTHON=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python3
BASE_CONFIG=runs/inv_m3t_6flight/config.ini
FLIGHTS=20230726_1,20230726_2,20230728_1,20230728_2,20230805,20230809

NAMES=(ng20 rest20)
NG=(20 5)
REST=(0 20)
i=$SLURM_ARRAY_TASK_ID
echo "=== ${NAMES[$i]}: natural_gas=${NG[$i]} km, landfill/wastewater/other=${REST[$i]} km  job=${SLURM_ARRAY_JOB_ID}_${i} ==="

"$PYTHON" run_halo.py "$BASE_CONFIG" \
    --flights "$FLIGHTS" \
    --inventory m3t \
    --save "$(pwd)/runs/m3t_corr_${NAMES[$i]}_6flight" \
    --set category_spatial.default="${REST[$i]}" \
    --set category_spatial.natural_gas="${NG[$i]}"
