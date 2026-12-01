#!/bin/bash
# Stage 2: runs once, after every stage-1 task has succeeded (submit_full_network.sh sets the dependency).
#SBATCH --job-name=fullnet-collect
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load "${R_MODULE:-R}"
cd "$SLURM_SUBMIT_DIR"
export RENV_PROJECT="$PWD"
Rscript --no-init-file ModelFittingScratchWork/EVAN/collect_full_network.R
