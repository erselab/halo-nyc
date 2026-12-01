#!/bin/bash
#SBATCH --job-name=halo_leg_structure
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -N 1
#SBATCH --time=4:00:00
#SBATCH -o runs/leg_structure.%j.out
#SBATCH -e runs/leg_structure.%j.err
#SBATCH -p atmos2
#SBATCH -A ltmurray_lab
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user="sean.crowell@rochester.edu"
#
# Error-structure comparison from the control's saved factors (no inversion):
# per-leg offsets / trends solved jointly vs. a 40 km spatial MDM, by maximum
# marginal likelihood, plus whether the trend term absorbs along-leg flux
# gradients. See scripts/leg_error_structure.py. Needs ~10 GB beyond the page
# cache for the memory-mapped W; aggregates are cached in
# runs/inv_m3t_6flight/aggregates_cache.npz.
#
# Submit from bayes_opt/:   sbatch scripts/run_leg_error_structure.sh [--models M0,M2,M6,M7]

set -euo pipefail
cd /scratch/scrowel3_lab/halo-nyc/bayes_opt
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python3 scripts/leg_error_structure.py "$@"
