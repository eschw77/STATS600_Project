#!/bin/bash
# Submit the 98-airport-network LASSO fits to Great Lakes: every airport's network block uses all 98 airports as
# sources (net5: 5 features per source, full: 126 per source). A stage-1 array (one task per airport) and a stage-2
# collect job that starts only when every array task has succeeded.
#
# Outputs go to outputs/lasso_full_network_98/, separate from the 15-source run in outputs/lasso_full_network/, which
# this job never reads or writes. Both runs can be queued at the same time.
#
# Usage, on a login node, from anywhere inside the repository:
#   bash FinalModel/slurm/submit_full_network_98.sh <slurm account> [array spec, default all airports]
# Examples:
#   bash FinalModel/slurm/submit_full_network_98.sh YOUR_ACCOUNT          # all airports
#   bash FinalModel/slurm/submit_full_network_98.sh YOUR_ACCOUNT 1-2      # a two-airport trial run
# R_MODULE selects the R module (default: the site default "R"); e.g. R_MODULE=R/4.5.0 bash ...
# FULLNET_IMPUTE=1 imputes missing own-window values (see full_network_pipeline.R) and writes to
# outputs/lasso_full_network_98_imputed/ instead, with job names fullnet98-*-imputed; e.g.
#   FULLNET_IMPUTE=1 bash FinalModel/slurm/submit_full_network_98.sh YOUR_ACCOUNT

set -eo pipefail
account="${1:?usage: submit_full_network_98.sh <slurm account> [array spec]}"
if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch not found: run this on a Great Lakes login node (ssh <uniqname>@greatlakes.arc-ts.umich.edu)," >&2
  echo "not on your own machine." >&2
  exit 1
fi
# `module` is a shell function that a non-login bash may not have defined
if ! type module >/dev/null 2>&1; then
  for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do [[ -f "$f" ]] && source "$f" && break; done
fi
cd "$(git rev-parse --show-toplevel)"
mkdir -p logs
module load "${R_MODULE:-R}"
n=$(Rscript --no-init-file -e 'e <- new.env(); load("data/weather_clean_collin_none.rda", envir = e); cat(length(e$airports))')
array="${2:-1-$n}"
export R_MODULE
export FULLNET_IMPUTE="${FULLNET_IMPUTE:-0}"   # read by full_network_pipeline.R inside every job (--export=ALL)
case "$FULLNET_IMPUTE" in
  0) suffix=""; out="outputs/lasso_full_network_98" ;;
  1) suffix="-imputed"; out="outputs/lasso_full_network_98_imputed" ;;
  *) echo "FULLNET_IMPUTE must be 0 or 1, not '$FULLNET_IMPUTE'" >&2; exit 1 ;;
esac
export FULLNET_SOURCES=all   # also set inside the .sbatch files, so a direct sbatch of either is safe

fit=$(sbatch --parsable --account="$account" --array="$array%40" --export=ALL \
      --job-name="fullnet98-fit$suffix" FinalModel/slurm/fit_full_network_98.sbatch)
echo "stage 1: job $fit, array $array of $n airports (at most 40 at once), 98-airport network, FULLNET_IMPUTE=$FULLNET_IMPUTE"
if [[ -z "$2" ]]; then
  collect=$(sbatch --parsable --account="$account" --dependency=afterok:"$fit" --export=ALL \
            --job-name="fullnet98-collect$suffix" FinalModel/slurm/collect_full_network_98.sbatch)
  echo "stage 2: job $collect, starts when every stage-1 task has succeeded"
else
  echo "stage 2 not submitted for a partial array; when all airports are done, run:"
  echo "  FULLNET_IMPUTE=$FULLNET_IMPUTE sbatch --account=$account --export=ALL --job-name=fullnet98-collect$suffix FinalModel/slurm/collect_full_network_98.sbatch"
fi
echo "outputs: $PWD/$out/   logs: $PWD/logs/fullnet98-*$suffix-*   progress: squeue -u \$USER"
