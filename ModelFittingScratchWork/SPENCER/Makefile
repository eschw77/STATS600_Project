# Makefile for the Python foundation of the weather-temperature-forecasting
# project (Spencer's workspace). Run all targets from ModelFittingScratchWork/SPENCER/.
#
# Environment: a project-local virtualenv under .venv/ keeps Python deps out of
# any system/renv install. `make setup` creates it and installs pinned deps.
#
# Target naming is designed to extend as later goals add models, e.g. add
# `model-nn`, `model-lasso`, `model-front`, `model-shrinkage` that each run the
# harness on a new model, reusing `check` and `selftest` here.

PYTHON ?= python3
VENV := .venv
VENV_PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.DEFAULT_GOAL := help

.PHONY: help setup check selftest model-nn model-nn-new model-nn-rstyle model-lasso model-lasso-new model-lasso-new-offsets model-lasso-old model-lasso-rstyle run-lasso-rstyle submit-lasso clean

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "} {printf "  %-12s %s\n", $$1, $$2}'

setup: $(VENV)/.installed ## Create the local venv and install pinned deps

$(VENV)/.installed: requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@touch $(VENV)/.installed

check: setup ## Run the data round-trip check (357896 rows, 98 airports, dates, 32 cols)
	$(VENV_PY) data_loader.py

selftest: setup ## Run the harness self-test (both metrics, target-15 + random-15, robustness)
	$(VENV_PY) selftest.py

model-nn: setup ## NN: FAST OLD metric, raw + anomalies (target-15 + random-15)
	$(VENV_PY) nn_model.py

model-nn-new: setup ## NN: OLD metric + NEW quartile (offset=0 fast iteration path)
	$(VENV_PY) nn_model.py --new

model-nn-rstyle: setup ## NN: R-style per-lead MSE (2013-14, days 16-20); writes outputs/nearest_neighbors/
	$(VENV_PY) nn_model.py --rstyle

model-lasso: setup ## LASSO: quick R-style eval, per-airport vs widened, 3 targets (target-15)
	$(VENV_PY) lasso_model.py

model-lasso-new: setup ## LASSO: NEW-metric UQ MSE, 3 targets (offset=0 fast path); writes outputs/lasso_pooled/
	$(VENV_PY) lasso_model.py --new

model-lasso-new-offsets: setup ## LASSO: NEW-metric UQ MSE, 3 targets, full offsets (0,5,10,15)
	$(VENV_PY) lasso_model.py --new --full-offsets

model-lasso-old: setup ## LASSO: OLD 10-fold leave-one-year-out MSE (tmean); writes outputs/lasso_pooled/
	$(VENV_PY) lasso_model.py --old

model-lasso-rstyle: setup ## LASSO: R-style per-lead MSE, per-airport vs widened, 3 targets; writes outputs/lasso_pooled/
	$(VENV_PY) lasso_model.py --rstyle

run-lasso-rstyle: setup ## LASSO: run run_lasso.slurm locally (plain bash) for the R-style tables
	bash run_lasso.slurm rstyle

submit-lasso: ## LASSO: submit the SLURM batch job (fit+cache+score 3 targets on a cluster)
	sbatch run_lasso.slurm

clean: ## Remove the local venv and Python caches
	rm -rf $(VENV) __pycache__ */__pycache__
