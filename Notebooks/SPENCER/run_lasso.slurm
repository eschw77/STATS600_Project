#!/usr/bin/env bash
#SBATCH --job-name=lasso-fit
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=outputs/logs/lasso_%j.out
#SBATCH --error=outputs/logs/lasso_%j.err
#
# Fit + cache + score the widened/per-airport LASSO on a SLURM cluster.
#
# The model now scores THREE targets (tmax, tmean, tmin) with separate models
# and N_HARMONICS=4 seasonal harmonics. R-style scoring runs DURING training;
# the NEW-metric LOYO report runs at the END and leans on the per-fold cache
# (keyed by target + harmonic count, so no fit is reused across targets).
#
# Submit:   sbatch run_lasso.slurm            # R-style (all 3 targets) + NEW (offset=0)
#           sbatch run_lasso.slurm new        # same (explicit)
#           sbatch run_lasso.slurm new-offsets  # R-style + NEW full offsets (0,5,10,15)
#           sbatch run_lasso.slurm rstyle     # R-style per-lead tables only (all 3 targets)
#           sbatch run_lasso.slurm old        # OLD 10-fold LOYO (tmean) + R-style
#
# Runs just as well without a scheduler:  bash run_lasso.slurm [metric]
# (the SLURM-specific env vars below fall back to sensible defaults.)
#
# Restrict the targets for any step with LASSO_TARGETS (comma-separated), e.g.
#   LASSO_TARGETS=tmean,tmax bash run_lasso.slurm rstyle
#
# Knobs honoured by the model (see lasso_model.py docstring):
#   LASSO_CACHE_DIR  where fits are cached (default outputs/lasso_cache/)
#   LASSO_REFIT=1    force a refit, overwriting cached fits
#   LASSO_N_JOBS     per-airport thread-pool size (set from cpus-per-task below)
#
# The first run with an empty cache trains and writes fits; later runs load them.

set -euo pipefail

# --- resolve to the SPENCER directory ---------------------------------------
# Under SLURM the batch script is COPIED to the node's spool dir, so
# ${BASH_SOURCE[0]} points at /var/spool/slurmd.../ (no venv there). SLURM sets
# $SLURM_SUBMIT_DIR to the directory `sbatch` was run from -- use that. Fall
# back to the script's own location for a plain `bash run_lasso.slurm` run.
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    SCRIPT_DIR="$SLURM_SUBMIT_DIR"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
# Allow an explicit override (e.g. if sbatch is run from elsewhere than SPENCER).
SCRIPT_DIR="${LASSO_DIR:-$SCRIPT_DIR}"
cd "$SCRIPT_DIR"

# --- metric selection (arg wins, then $LASSO_METRIC, then default) ----------
METRIC="${1:-${LASSO_METRIC:-new}}"

# --- target selection: pass --targets through to the CLI when restricted ----
# Built as a string (not an array) so expanding it when empty is safe under the
# `set -u` above on bash 3.2 (macOS default), where "${arr[@]}" on an empty
# array is an unbound-variable error.
TARGET_ARGS=""
if [[ -n "${LASSO_TARGETS:-}" ]]; then
    TARGET_ARGS="--targets $LASSO_TARGETS"
fi

# --- thread pinning: use the SLURM allocation if present, else a default ----
CPUS="${SLURM_CPUS_PER_TASK:-${LASSO_CPUS:-8}}"
export LASSO_N_JOBS="$CPUS"
# Pin the BLAS/OpenMP backends to one thread each so the per-airport thread pool
# (LASSO_N_JOBS) does not oversubscribe cores. lasso_model.py also sets these if
# unset, but we export them here so they hold for the whole process tree.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# --- load the Python module so the venv finds its runtime -------------------
# The venv's python is a thin wrapper that dynamically links the module's
# libpython (e.g. libpython3.13.so). Compute nodes start with a CLEAN module
# environment, so without re-loading the SAME module used to BUILD the venv the
# loader fails with "error while loading shared libraries: libpython3.13.so".
# Build the venv with this exact module loaded (module load python/3.13.2 &&
# make setup PYTHON=python3). Override the module name with LASSO_PY_MODULE.
# `module` is a shell function, not a binary, so probe with `type`; the whole
# block is a no-op on a machine without environment modules (e.g. a laptop).
PY_MODULE="${LASSO_PY_MODULE:-python/3.13.2}"
if type module >/dev/null 2>&1; then
    echo "loading module: $PY_MODULE"
    module load "$PY_MODULE" || {
        echo "ERROR: 'module load $PY_MODULE' failed. Set LASSO_PY_MODULE to a" >&2
        echo "       python module the cluster provides (module avail python)." >&2
        exit 1
    }
fi

# --- the project venv python, exactly as the Makefile targets use -----------
VENV_PY="$SCRIPT_DIR/.venv/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
    echo "ERROR: project venv python not found at $VENV_PY (run 'make setup' first)" >&2
    exit 1
fi
# Fail fast with a clear message if the dynamic linker still cannot find
# libpython (wrong/missing module, or the venv was built against a different
# Python than $PY_MODULE provides -- rebuild: make clean && make setup).
if ! "$VENV_PY" -c 'import sys' 2>/dev/null; then
    echo "ERROR: the venv python cannot start -- shared library not found." >&2
    echo "       The module ($PY_MODULE) must match the Python the venv was" >&2
    echo "       built with. Rebuild on the cluster with that module loaded:" >&2
    echo "         module load $PY_MODULE && make clean && make setup PYTHON=python3" >&2
    "$VENV_PY" -c 'import sys' || true   # surface the real linker error
    exit 1
fi

# --- logs directory (also the #SBATCH --output/--error target) --------------
mkdir -p outputs/logs

JOB_ID="${SLURM_JOB_ID:-local-$$}"
echo "==================================================================="
echo "lasso batch run"
echo "  job id      : $JOB_ID"
echo "  host        : $(hostname)"
echo "  dir         : $SCRIPT_DIR"
echo "  metric      : $METRIC"
echo "  targets     : ${LASSO_TARGETS:-tmax,tmean,tmin (all)}"
echo "  cpus/jobs   : $CPUS (LASSO_N_JOBS=$LASSO_N_JOBS)"
echo "  cache dir   : ${LASSO_CACHE_DIR:-outputs/lasso_cache (default)}"
echo "  force refit : ${LASSO_REFIT:-0}"
echo "  started     : $(date '+%Y-%m-%d %H:%M:%S')"
echo "==================================================================="

START=$(date +%s)

run_step() {
    local label="$1"; shift
    echo ""
    echo "--- [$label] $(date '+%H:%M:%S') : $VENV_PY lasso_model.py $* ---"
    local t0; t0=$(date +%s)
    "$VENV_PY" lasso_model.py "$@"
    local t1; t1=$(date +%s)
    echo "--- [$label] done in $((t1 - t0))s ---"
}

# Always produce the R-style table (fast, comparable to the R results); then run
# the selected project metric. The NEW metric is the default project objective.
case "$METRIC" in
    rstyle)
        run_step "rstyle" --rstyle $TARGET_ARGS
        ;;
    old)
        run_step "rstyle" --rstyle $TARGET_ARGS
        run_step "old" --old
        ;;
    new)
        run_step "rstyle" --rstyle $TARGET_ARGS
        run_step "new" --new $TARGET_ARGS
        ;;
    new-offsets|new_offsets|full)
        run_step "rstyle" --rstyle $TARGET_ARGS
        run_step "new-offsets" --new --full-offsets $TARGET_ARGS
        ;;
    *)
        echo "ERROR: unknown metric '$METRIC' (use: rstyle | old | new | new-offsets)" >&2
        exit 2
        ;;
esac

END=$(date +%s)
echo ""
echo "==================================================================="
echo "lasso batch run complete in $((END - START))s at $(date '+%Y-%m-%d %H:%M:%S')"
echo "  result CSVs under outputs/lasso_pooled/ (project root)"
echo "  cached fits under ${LASSO_CACHE_DIR:-outputs/lasso_cache/}"
echo "==================================================================="
