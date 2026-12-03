#!/bin/bash
#SBATCH --job-name=halo_ct_exports
#SBATCH --ntasks=1
#SBATCH --mem=0
#SBATCH --cpus-per-task=16
#SBATCH -N 1
#SBATCH --time=8:00:00
#SBATCH -o runs/ct_exports.%j.out
#SBATCH -e runs/ct_exports.%j.err
#SBATCH -p atmos
#SBATCH -A ltmurray_lab
#SBATCH --mail-type=FAIL,END
#SBATCH --exclusive
#
# Everything the poster needs under the continuous-time (CT) error model
# (scripts/export_ct_results.py), then the tower simulations and scores for Fig 9.
# Submit from bayes_opt/:   sbatch scripts/run_ct_exports.sh
set -euo pipefail
cd /scratch/scrowel3_lab/halo-nyc/bayes_opt
PYTHON=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python3
"$PYTHON" scripts/export_ct_results.py profiles priors tower
"$PYTHON" scripts/tower_evaluation.py
"$PYTHON" scripts/tower_background_variants.py
"$PYTHON" scripts/tower_local_background_fig.py
