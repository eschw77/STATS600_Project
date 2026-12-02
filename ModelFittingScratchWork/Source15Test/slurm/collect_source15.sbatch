#!/bin/bash
# Stage 2 of the source 15 test: runs once, after every stage-1 task has succeeded (submit_source15.sh sets the
# dependency). Reads and writes only outputs/source15_test_98_imputed/.
#SBATCH --job-name=source15-collect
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
Rscript --no-init-file Source15Test/collect_source15.R
