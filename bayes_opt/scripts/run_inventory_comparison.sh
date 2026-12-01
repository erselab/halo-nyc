#!/bin/bash
#SBATCH --job-name=halo_inv_compare
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --mem=0
#SBATCH --cpus-per-task=16
#SBATCH -N 1
#SBATCH --time=8:00:00
#SBATCH -o runs/inv_compare.%A_%a.out
#SBATCH -e runs/inv_compare.%A_%a.err
#SBATCH -p atmos2
#SBATCH -A ltmurray_lab
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user="sean.crowell@rochester.edu"
#SBATCH --exclusive
#
# Prior-inventory sensitivity: the joint 6-flight inversion re-solved with
# EDGAR and EPA as the prior instead of M3T (RESIDUAL_INVESTIGATION.md §26.1).
# Pitt is skipped (equivalent to M3T). Array index 2 re-runs M3T as a control
# with the current code, so any difference vs. EDGAR/EPA is attributable to
# the prior rather than code drift since runs/legtest_legoffset_6flight
# (2026-07-13).
#
# Base config = runs/legtest_legoffset_6flight/config.ini, the settings behind
# every diagnostic in the investigation (mdm_stddev=0.025, leg offsets on,
# category_fields, buffer on). Only the inventory/emissions path change, plus
# the stale pre-move directory paths.
#
# Category groups are collapsed to M3T's four (natural_gas, landfill,
# wastewater, other): petroleum/coal/agriculture/combustion fall through to
# 'other'. Same structure for all priors, and EDGAR (7 groups) / EPA (8) at
# full resolution OOM'd on the ~115 GB atmos2 nodes (job 2603948). 'ng_' is
# dropped from natural_gas because it matched EDGAR's "climbi*ng_*and_descent"
# aviation labels; M3T/EPA grouping is unchanged by this. --mem=0 = whole node.
# The M3T control (formerly index 2) completed in job 2603948.
#
# Submit from bayes_opt/:   sbatch scripts/run_inventory_comparison.sh
# Each bundle is ~32 GB (factors.npz).

set -euo pipefail
cd /scratch/scrowel3_lab/halo-nyc/bayes_opt

PYTHON=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python3
BASE_CONFIG=runs/legtest_legoffset_6flight/config.ini
ROOT=/scratch/scrowel3_lab/halo-nyc
FLIGHTS=20230726_1,20230726_2,20230728_1,20230728_2,20230805,20230809

INVENTORIES=(edgar epa m3t)
EMISSION_FILES=("$ROOT/nyc_ch4_emissions.h5" "$ROOT/nyc_ch4_emissions.h5" "$ROOT/m3t_option_1.nc4")

INV=${INVENTORIES[$SLURM_ARRAY_TASK_ID]}
EMIS=${EMISSION_FILES[$SLURM_ARRAY_TASK_ID]}
echo "=== inventory=${INV}  emissions=${EMIS}  job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} ==="

"$PYTHON" run_halo.py "$BASE_CONFIG" \
    --flights "$FLIGHTS" \
    --inventory "$INV" \
    --save "$(pwd)/runs/inv_${INV}_6flight" \
    --set emissions.path="$EMIS" \
    --set emissions.inventory="$INV" \
    --set emissions.compare="$INV" \
    --set jacobian.dir="$ROOT/stilt/harvard_jacobians" \
    --set jacobian.path="$ROOT/stilt/harvard_jacobians/20230726_1.nc" \
    --set background.flight_data_dir="$ROOT/flight_data" \
    --set background.use_leg_offsets=true \
    --set category_groups.natural_gas="natural gas, fuel exploitation gas" \
    --set category_groups.petroleum= \
    --set category_groups.coal= \
    --set category_groups.agriculture= \
    --set category_groups.combustion=
