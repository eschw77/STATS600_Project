#!/bin/bash
# Stage 1 of the 98-airport network: one array task per airport, with all 98 airports as network sources.
# Submit with slurm/submit_full_network_98.sh, which sets --account and --array.
# Writes only to outputs/lasso_full_network_98/ (never to the 15-source outputs/lasso_full_network/).
#SBATCH --job-name=fullnet98-fit
#SBATCH --partition=standard
#SBATCH --mail-user=evanschw@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --account=stats_dept1
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=11               # one per fold: the 11 folds run in parallel, more cores sit idle
#SBATCH --mem=64G                       # local trial: ~2.3 GB per fold worker + a 4 GB shared network block (~30 GB)
#SBATCH --time=02:00:00                 # local trial: ~1-2 min per fold; generous margin for slower nodes
#SBATCH --output=logs/%x-%A_%a.out

set -eo pipefail
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load "${R_MODULE:-R}"
cd "$SLURM_SUBMIT_DIR"
export RENV_PROJECT="$PWD"
export FULLNET_SOURCES=all
Rscript --no-init-file ModelFittingScratchWork/EVAN/fit_full_network.R "$SLURM_ARRAY_TASK_ID"
