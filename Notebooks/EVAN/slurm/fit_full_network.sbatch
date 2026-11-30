#!/bin/bash
# Stage 1: one array task per airport. Submit with slurm/submit_full_network.sh, which sets --account and --array.
#SBATCH --job-name=fullnet-fit
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -eo pipefail
module load "${R_MODULE:-R}"
cd "$SLURM_SUBMIT_DIR"
export RENV_PROJECT="$PWD"
Rscript --no-init-file Notebooks/EVAN/fit_full_network.R "$SLURM_ARRAY_TASK_ID"
