# Network forward selection (extended BIC) for Ben's models.
# Run from ModelFittingScratchWork/BEN:   make            (fit + MSE on the 2013-2014 holdout)
#                           make cv         (leave-one-year-out cross-validation)
#                           make everything (both)
#
# Fits resume from checkpoints, so re-running after an interruption only fits
# what is missing. Python with numpy+scipy is found automatically in
# ../../env (project-root virtualenv) or ModelFittingScratchWork/BEN/.venv; override with
# PYTHON_ENV=/path/to/python.
#
# Options (pass on the command line, e.g. `make fit GAMMA=0.5 TARGETS=tmax,tmean,tmin`):
#   TARGETS  comma-separated targets from tmax,tmean,tmin   (default tmean)
#   GAMMA    EBIC gamma; 1 = standard, 0 = plain BIC          (default 1)

TARGETS ?= tmean
GAMMA   ?= 1
RSCRIPT ?= Rscript --vanilla
ROOT    := ../..
OUT     := $(ROOT)/outputs/network_forward_selection

# Changing directory to the project root keeps paths with spaces safe.
R_ENV = cd "$(ROOT)" && NETWORK_EBIC_GAMMA=$(GAMMA)
R_SRC = source("ModelFittingScratchWork/BEN/network_forward_selection.R"); source("ModelFittingScratchWork/BEN/compare_network_forward.R"); \
        if (nzchar(Sys.getenv("PYTHON_ENV"))) options(network_forward.python = Sys.getenv("PYTHON_ENV"))

.DEFAULT_GOAL := all
.PHONY: help all everything fit mse cv cv-mse test status clean-checkpoints

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-18s %s\n", $$1, $$2}'

all: fit mse ## Fit the 2013-2014 holdout models, then compute MSE

everything: all cv cv-mse ## Holdout fit + MSE, then cross-validation + MSE

fit: ## Fit all 75 holdout models (15 airports x 5 leads), test years 2013-2014
	$(R_ENV) $(RSCRIPT) -e '$(R_SRC); run_network_forward_selection(".", protocol = "rstyle", targets = strsplit("$(TARGETS)", ",")[[1]])'

mse: ## Recompute holdout MSE tables + comparison from saved predictions (no refit)
	$(R_ENV) $(RSCRIPT) -e '$(R_SRC); compare_network_forward_selection(".", protocol = "rstyle")'
	@echo "MSE tables written to $(OUT)/rstyle/"

cv: ## Leave-one-year-out cross-validation (10 folds x 75 fits; slow)
	$(R_ENV) $(RSCRIPT) -e '$(R_SRC); run_network_forward_selection(".", protocol = "loyo", targets = strsplit("$(TARGETS)", ",")[[1]])'

cv-mse: ## Recompute cross-validation MSE tables + comparison (no refit)
	$(R_ENV) $(RSCRIPT) -e '$(R_SRC); compare_network_forward_selection(".", protocol = "loyo")'
	@echo "CV tables written to $(OUT)/loyo/"

test: ## Run the network forward-selection unit tests
	$(R_ENV) $(RSCRIPT) tests/test_network_forward.R

status: ## Show the fit in progress and how many fits are done
	@for p in rstyle loyo; do \
	  if [ -f "$(OUT)/$$p/active_selection.csv" ]; then \
	    echo "== $$p: current fit =="; cat "$(OUT)/$$p/active_selection.csv"; echo; \
	    if [ -f "$(OUT)/$$p/progress.csv" ]; then echo "fits done: $$(($$(wc -l < "$(OUT)/$$p/progress.csv") - 1))"; fi; \
	  fi; done

clean-checkpoints: ## Delete saved fits so the next run refits from scratch
	rm -rf "$(OUT)/rstyle/checkpoints" "$(OUT)/rstyle/models" "$(OUT)/loyo/checkpoints" "$(OUT)/loyo/models"
