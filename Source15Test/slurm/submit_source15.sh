#!/bin/bash
# Submit the source 15 test to Great Lakes (15 features per source, all 98 airports as sources, imputed own window): a
# stage-1 array (one task per airport) and a stage-2 collect job that starts only when every array task has succeeded.
# Outputs go to outputs/source15_test_98_imputed/. Nothing under outputs/lasso_full_network* is read or written.
#
# Usage, on a login node, from anywhere inside the repository:
#   bash Source15Test/slurm/submit_source15.sh <slurm account> [array spec, default all airports]
# Examples:
#   bash Source15Test/slurm/submit_source15.sh YOUR_ACCOUNT          # all airports
#   bash Source15Test/slurm/submit_source15.sh YOUR_ACCOUNT 1-2      # a two-airport trial run
# R_MODULE selects the R module (default: the site default "R"); e.g. R_MODULE=R/4.5.0 bash ...

set -eo pipefail
account="${1:?usage: submit_source15.sh <slurm account> [array spec]}"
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

fit=$(sbatch --parsable --account="$account" --array="$array%40" --export=ALL Source15Test/slurm/fit_source15.sbatch)
echo "stage 1: job $fit, array $array of $n airports (at most 40 at once)"
if [[ -z "$2" ]]; then
  collect=$(sbatch --parsable --account="$account" --dependency=afterok:"$fit" --export=ALL Source15Test/slurm/collect_source15.sbatch)
  echo "stage 2: job $collect, starts when every stage-1 task has succeeded"
else
  echo "stage 2 not submitted for a partial array; when all airports are done, run:"
  echo "  sbatch --account=$account --export=ALL Source15Test/slurm/collect_source15.sbatch"
fi
echo "outputs: $PWD/outputs/source15_test_98_imputed/   logs: $PWD/logs/source15-*   progress: squeue -u \$USER"
