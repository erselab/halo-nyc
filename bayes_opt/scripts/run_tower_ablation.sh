#!/bin/bash
#SBATCH --job-name=halo_tower_ablation
#SBATCH --ntasks=1
#SBATCH --mem=0
#SBATCH --cpus-per-task=16
#SBATCH -N 1
#SBATCH --time=8:00:00
#SBATCH -o runs/tower_ablation.%j.out
#SBATCH -e runs/tower_ablation.%j.err
#SBATCH -p atmos
#SBATCH -A ltmurray_lab
#SBATCH --mail-type=FAIL,END
#SBATCH --exclusive
#
# Tower evaluation (Fig 9) for the ablation alternatives: posterior flux maps for
#   M3T + M6 simplified, M3T with no leg-scale terms (NYC box ~123), M3T + M6 with
#   time-correlated legs, and M3T + M6 with the 20 km prior correlation,
# appended to the scenario cache (one pass over each bundle's 43 GB factors), then
# the hourly tower simulations and the background-variant scores are recomputed.
#
# Submit from bayes_opt/:   sbatch scripts/run_tower_ablation.sh

set -euo pipefail
cd /scratch/scrowel3_lab/halo-nyc/bayes_opt
PYTHON=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python3
SCEN=/scratch/scrowel3_lab/halo-nyc/evaluation/tower_scenarios.npz

[ -f "$SCEN.bak" ] || cp -p "$SCEN" "$SCEN.bak"
echo "=== scenario maps + tower simulations ==="
"$PYTHON" scripts/tower_evaluation.py
echo "=== background-variant scores ==="
"$PYTHON" scripts/tower_background_variants.py
echo "=== local-background scores ==="
"$PYTHON" scripts/tower_local_background_fig.py
