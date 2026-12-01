#!/bin/bash
# Stage 1: one array task per airport. Submit with slurm/submit_full_network.sh, which sets --account and --array.
#SBATCH --job-name=fullnet-fit
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=11               # one per fold: the 11 folds run in parallel, more cores sit idle
#SBATCH --mem=32G                       # trial peaked at 15.9 GB with 11 folds in flight
#SBATCH --time=00:30:00                 # trial: 4-6 min per airport
#SBATCH --output=logs/%x-%A_%a.out

set -eo pipefail
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load "${R_MODULE:-R}"
cd "$SLURM_SUBMIT_DIR"
export RENV_PROJECT="$PWD"
Rscript --no-init-file ModelFittingScratchWork/EVAN/fit_full_network.R "$SLURM_ARRAY_TASK_ID"
