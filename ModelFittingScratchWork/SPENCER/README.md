# Python foundation — weather temperature forecasting

Step 1 of the Python port. This directory holds the data loader, the dual-metric
evaluation harness, the build scaffold, and trivial baselines that exercise the
harness. **No forecasting models are built here** — the four planned model
families (nearest-neighbors, lasso with interaction terms, wind/front
interpolation, shrinkage) plug into the interface defined below in later steps.

Everything outside `ModelFittingScratchWork/SPENCER/` is read-only (the R code, the cleaned
`.rda`, and the R model outputs).

## Layout

| File | Purpose |
| --- | --- |
| `data_loader.py` | Reads `weather_cleaned` from `data/weather_clean.rda` via pyreadr into pandas; reads selected-feature **names** from the R lasso/forward-selection outputs; `check_roundtrip()`. |
| `features.py` | `make_forward_examples` reproduced from `ModelFittingScratchWork/BEN/forward_selection_helpers.R` — the OLD-metric forecast-example construction, with the same no-future-leakage rule. |
| `model_interface.py` | The `ForecastModel` contract (`fit`/`predict`), `FitContext`, and `BaseModel` with the robustness hooks. |
| `harness.py` | `evaluate(...)` computing BOTH metrics across airport subsets, plus the robustness flags. |
| `baselines.py` | `Persistence` and `Climatology` — harness self-test models, **not** project models. |
| `selftest.py` | Runs the harness on the baselines, printing both metrics and the flags. |
| `Makefile` | `setup`, `check`, `selftest` (extend with `model-*` later). |
| `requirements.txt` | Pinned Python deps for the local venv. |

## Environment

Python is new to this project; the R side uses renv and is untouched. Python
deps live in a **project-local virtualenv** under `ModelFittingScratchWork/SPENCER/.venv/`
(not a system-wide install), pinned in `requirements.txt`
(pandas, numpy, scikit-learn, pyreadr). Recreate it with `make setup`.

## How to run

From `ModelFittingScratchWork/SPENCER/`:

```sh
make setup      # create .venv and install pinned deps
make check      # data round-trip check (fails loudly on any mismatch)
make selftest   # run the harness on the baselines; prints both metrics + flags
```

## The model interface contract

A model is any object with two methods (structural type `ForecastModel`):

```python
def fit(self, train: pd.DataFrame, context: FitContext) -> None: ...
def predict(self, tasks: pd.DataFrame, context: FitContext) -> np.ndarray: ...
```

- `train` is a slice of the raw `weather_cleaned` panel (all 32 columns)
  containing **only** rows the model may see for this fold. The harness has
  already removed future information: leave-one-year-out for the OLD metric, and
  the days-1–15 monthly information windows for the NEW metric.
- `tasks` is a DataFrame of forecasts to make, one row each, with
  `airport, origin_date, target_date, horizon` (and, for the OLD metric, the
  prebuilt lag features so a model can skip its own feature engineering).
  A model must not use panel information dated after a task's `origin_date`.
- `predict` returns one `tmean` prediction per task row, in order.

`FitContext` carries `metric` (`"old"`/`"new"`), `airport_set`, `airports`,
`fold`, and an `extra` dict, so a model can adapt per fold/subset — and so the
harness can detect when it does.

Inherit `BaseModel` for a no-op `fit` and the two **robustness hooks**:

```python
def selected_features(self, context) -> tuple[str, ...]  # feature names used
def tuning_signature(self, context) -> tuple              # hashable tuned params
```

Return empty tuples if the model does no selection/tuning.

## The two metrics (`harness.evaluate`)

**OLD metric (backwards-compatible with the R results).** 1–5 day
rolling-horizon forecasts under 10-fold leave-one-year-out. Each year 2005–2014
is held out once; forecast examples are built exactly as in the R helper (origin
day `t` predicts `tmean` at `t+h` using only information at or before `t`).
Reported as **MSE averaged across the 10 held-out years**.

**NEW metric (the project's objective).** Within a held-out year, forecast days
16–20 of each month using only days 1–15 of that month as the information set
(plus the other years as general training). Held-out MSE per year → **upper
quartile (75th percentile)** of the per-year values.

- `upper_quartile_standard` — standard mask, across the 10 years.
- `upper_quartile_offset` — **offset years**: the whole monthly window is shifted
  back by the last 5, 10, and 15 days of the prior year, so the days-1–15 mask
  covers different calendar days (~4× as many folds, ~40). 2005 has no prior
  year, so its offset variants are dropped (standard only).

`upper_quartile_offset` is the **designated cross-validation / tuning selection
criterion** for later models (it evaluates on ~4× as many folds and should be
more stable). It is surfaced as `NewMetricResult.selection_criterion`.

## Subset robustness

`evaluate` scores every model on the 15 target airports (`target15`) and on
random-15 subsets with fixed seeds (`random15_seed{N}`). After scoring, it
compares each model's `selected_features` and `tuning_signature` between
`target15` and each random subset and emits a `RobustnessFlag`
(`features_differ`, `tuning_differs`) per subset/metric. Flags appear in
`HarnessResult.summary()` as `ok` or `DIFFERS` with the differing values.

## Reading the R feature selections

`data_loader.py` exposes name-only readers (no R is re-run):

- `lasso_selected_terms(...)` — from `outputs/lasso_model/final_weights.csv`.
- `forward_selected_terms(...)` — from
  `outputs/all_airports_forward_selection/coefficients.csv`.
- `forward_formulas(...)` — from
  `outputs/all_airports_forward_selection/model_formulas.csv`.
