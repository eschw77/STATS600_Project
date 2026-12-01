#!/bin/bash
# Stage 2 of the 98-airport network: runs once, after every stage-1 task has succeeded (submit_full_network_98.sh sets
# the dependency). Reads and writes only outputs/lasso_full_network_98/.
#SBATCH --job-name=fullnet98-collect
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load "${R_MODULE:-R}"
cd "$SLURM_SUBMIT_DIR"
export RENV_PROJECT="$PWD"
export FULLNET_SOURCES=all
Rscript --no-init-file ModelFittingScratchWork/EVAN/collect_full_network.R
