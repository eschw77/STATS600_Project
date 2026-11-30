# Makefile for the Python foundation of the weather-temperature-forecasting
# project (Spencer's workspace). Run all targets from Notebooks/SPENCER/.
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

.PHONY: help setup check selftest model-nn model-nn-new model-nn-rstyle model-lasso model-lasso-rstyle clean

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

model-lasso: setup ## LASSO: quick R-style eval, per-airport vs widened (target-15)
	$(VENV_PY) lasso_model.py

model-lasso-rstyle: setup ## LASSO: R-style per-lead MSE, per-airport vs widened; writes outputs/lasso_pooled/
	$(VENV_PY) lasso_model.py --rstyle

clean: ## Remove the local venv and Python caches
	rm -rf $(VENV) __pycache__ */__pycache__
