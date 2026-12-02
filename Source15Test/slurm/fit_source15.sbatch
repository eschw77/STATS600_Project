#!/bin/bash
# Stage 1 of the source 15 test (15 features per source, 98 sources, imputed own window): one array task per airport.
# Submit with Source15Test/slurm/submit_source15.sh, which sets --account and --array.
# Writes only to outputs/source15_test_98_imputed/.
#SBATCH --job-name=source15-fit
#SBATCH --partition=standard
#SBATCH --mail-user=evanschw@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --account=stats_dept1
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=11               # one per fold: the 11 folds run in parallel, more cores sit idle
#SBATCH --mem=24G                       # network block ~1.1 GB (6 variables, not 21); local trial below
#SBATCH --time=02:00:00                 # local trial (ORD): ~4 min on 4 cores for all 11 folds; generous margin
#SBATCH --output=logs/%x-%A_%a.out

set -eo pipefail
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load "${R_MODULE:-R}"
cd "$SLURM_SUBMIT_DIR"
export RENV_PROJECT="$PWD"
Rscript --no-init-file Source15Test/fit_source15.R "$SLURM_ARRAY_TASK_ID"
