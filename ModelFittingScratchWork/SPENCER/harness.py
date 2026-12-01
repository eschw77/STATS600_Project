"""Dual-metric evaluation harness.

Any model implementing the ``ForecastModel`` contract (see model_interface.py)
can be scored here. The harness computes BOTH project metrics and supports
subset-robustness scoring.

OLD metric (backwards-compatible with the R results)
----------------------------------------------------
1-5 day rolling-horizon forecasts under 10-fold leave-one-year-out. Each of the
10 years 2005-2014 is held out once. For a held-out year the model trains on the
other 9 years' forecast examples and predicts the held-out year's examples for
horizons h=1..5. Forecast examples are built exactly as in the R helper
``make_forward_examples`` (origin day t predicts tmean at t+h using only
information at or before t -- no future leakage). We report MSE averaged across
the 10 held-out years (pooled over airports in the subset).

NEW metric (the project's desired objective)
---------------------------------------------
Within a held-out year, for each calendar month forecast days 16-20 using only
days 1-15 of that month as the information set (plus all other years as general
training). Compute a held-out MSE per year, then take the UPPER QUARTILE (75th
percentile) of the per-year MSE values.

  (a) standard mask, across the 10 years.
  (b) "offset years": shift each year's monthly window start back by the last
      5, 10, and 15 days of the PRIOR year so the days-1-15 mask covers
      different calendar days, giving ~4x as many folds (~40). The first year
      (2005) has no prior year, so its offset variants are dropped. Report the
      upper quartile across all offset folds.

The offset-years upper-quartile MSE (b) is the designated cross-validation /
tuning selection criterion for later models and is labelled as such in the
returned results (``NewMetricResult.selection_criterion``).

Robustness
----------
Every model is scored on the 15 target airports and on several random-15
subsets (fixed seeds). After scoring, the harness compares each model's
``selected_features`` and ``tuning_signature`` between the target-15 set and
each random subset and raises a flag when they differ.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from data_loader import TARGET_AIRPORTS, TARGET_COLUMN
from features import ALL_CANDIDATES, make_forward_examples
from model_interface import FitContext, ForecastModel

YEARS = list(range(2005, 2015))
OFFSETS = [0, 5, 10, 15]  # 0 == standard mask; 5/10/15 shift into prior year.


def _model_target(model: ForecastModel) -> str:
    """The response column a model forecasts.

    Defaults to the project ``TARGET_COLUMN`` (tmean). A model that forecasts a
    different target (tmax/tmin) exposes it via a ``target`` attribute; the NEW
    and R-style scorers read it so they compare predictions against the right
    column of the base panel. This keeps the tmean default and the selftest
    (whose baselines have no ``target`` attribute) untouched.
    """
    return getattr(model, "target", TARGET_COLUMN)
INFO_DAYS = 15            # days 1-15 are the information set
FORECAST_DAYS = 5         # days 16-20 are forecast (immediately after info)
DEFAULT_RANDOM_SEEDS = (0, 1, 2)
N_RANDOM = 15


# ---------------------------------------------------------------------------
# Airport subset selection
# ---------------------------------------------------------------------------
def make_airport_subsets(
    df: pd.DataFrame,
    *,
    seeds: tuple[int, ...] = DEFAULT_RANDOM_SEEDS,
    n_random: int = N_RANDOM,
) -> dict[str, tuple[str, ...]]:
    """Return a mapping of subset label -> airport codes.

    Always includes ``target15``; adds one ``random15_seed{s}`` per seed. Each
    random subset is a reproducible sample of ``n_random`` airports.
    """
    all_airports = sorted(df["airport"].unique().tolist())
    subsets: dict[str, tuple[str, ...]] = {"target15": tuple(TARGET_AIRPORTS)}
    for s in seeds:
        rng = np.random.default_rng(s)
        pick = rng.choice(all_airports, size=n_random, replace=False)
        subsets[f"random15_seed{s}"] = tuple(sorted(pick.tolist()))
    return subsets


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class OldMetricResult:
    airport_set: str
    per_year_mse: dict[int, float]
    mean_mse: float  # averaged across the 10 held-out years


@dataclass
class NewMetricResult:
    airport_set: str
    per_year_mse_standard: dict[int, float]
    per_fold_mse_offset: dict[str, float]  # fold label "YYYY_offN" -> MSE
    upper_quartile_standard: float
    upper_quartile_offset: float  # the designated CV / tuning criterion
    selection_criterion: str = "upper_quartile_offset"


@dataclass
class RobustnessFlag:
    airport_set: str
    metric: str
    features_differ: bool
    tuning_differs: bool
    detail: str


@dataclass
class HarnessResult:
    model_name: str
    old: dict[str, OldMetricResult] = field(default_factory=dict)
    new: dict[str, NewMetricResult] = field(default_factory=dict)
    robustness: list[RobustnessFlag] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"=== Harness results for model: {self.model_name} ==="]
        for label, res in self.old.items():
            lines.append(
                f"[OLD] {label}: mean 1-5 day MSE across 10 years = {res.mean_mse:.4f}"
            )
        for label, res in self.new.items():
            lines.append(
                f"[NEW] {label}: UQ(standard)={res.upper_quartile_standard:.4f}  "
                f"UQ(offset, *selection criterion*)={res.upper_quartile_offset:.4f}"
            )
        lines.append("--- robustness flags ---")
        for flag in self.robustness:
            status = "DIFFERS" if (flag.features_differ or flag.tuning_differs) else "ok"
            lines.append(
                f"[{flag.metric}] target15 vs {flag.airport_set}: {status} "
                f"(features_differ={flag.features_differ}, "
                f"tuning_differs={flag.tuning_differs}) {flag.detail}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# OLD metric
# ---------------------------------------------------------------------------
def _build_examples_for_airports(
    df: pd.DataFrame, airports: tuple[str, ...]
) -> pd.DataFrame:
    """Build forward examples (all horizons) for each airport, tag airport.

    Keeps only complete cases over tmean + all candidate features, matching the
    R pipeline's ``complete.cases`` filter on the candidate set.
    """
    frames = []
    for ap in airports:
        ad = df[df["airport"] == ap][["date", "tmean", "hum_mean", "dew_mean"]]
        for h in range(1, 6):
            ex = make_forward_examples(ad, h)
            ex["airport"] = ap
            ex["horizon"] = h
            frames.append(ex)
    allex = pd.concat(frames, ignore_index=True)
    needed = [TARGET_COLUMN] + ALL_CANDIDATES
    allex = allex[allex[needed].notna().all(axis=1)].reset_index(drop=True)
    return allex


def evaluate_old(
    model: ForecastModel,
    df: pd.DataFrame,
    airport_set: str,
    airports: tuple[str, ...],
) -> OldMetricResult:
    examples = _build_examples_for_airports(df, airports)
    examples["year"] = examples["target_date"].dt.year
    per_year: dict[int, float] = {}
    for held in YEARS:
        train_ex = examples[examples["year"] != held]
        test_ex = examples[examples["year"] == held]
        if test_ex.empty:
            continue
        ctx = FitContext(
            metric="old",
            airport_set=airport_set,
            airports=airports,
            fold=f"loyo_{held}",
            extra={"held_out_year": held},
        )
        # Training data handed to the model is the raw panel for other years,
        # so a model may engineer its own features; the harness also passes the
        # prebuilt examples via columns already present on `tasks`.
        train_panel = df[(df["airport"].isin(airports)) & (df["date"].dt.year != held)]
        model.fit(train_panel, ctx)
        tasks = test_ex.copy()
        preds = np.asarray(model.predict(tasks, ctx), dtype=float)
        err = tasks[TARGET_COLUMN].to_numpy(dtype=float) - preds
        per_year[held] = float(np.mean(err ** 2))
    mean_mse = float(np.mean(list(per_year.values()))) if per_year else float("nan")
    return OldMetricResult(airport_set=airport_set, per_year_mse=per_year, mean_mse=mean_mse)


# ---------------------------------------------------------------------------
# NEW metric
# ---------------------------------------------------------------------------
def _month_windows(year: int, offset: int):
    """Yield (info_start, info_end, fc_start, fc_end) for each month of `year`.

    offset=0 is the standard mask: info window = days 1-15 of the month,
    forecast window = days 16-20. offset>0 shifts the window start back by
    `offset` days (into the prior year for January), so the 15-day info mask and
    the 5-day forecast window cover different calendar days. Windows are
    contiguous: 15 info days immediately followed by 5 forecast days.
    """
    for month in range(1, 13):
        first = pd.Timestamp(year=year, month=month, day=1)
        info_start = first - pd.Timedelta(days=offset)
        info_end = info_start + pd.Timedelta(days=INFO_DAYS - 1)
        fc_start = info_end + pd.Timedelta(days=1)
        fc_end = fc_start + pd.Timedelta(days=FORECAST_DAYS - 1)
        yield info_start, info_end, fc_start, fc_end


def _fold_mse(
    model: ForecastModel,
    df: pd.DataFrame,
    airports: tuple[str, ...],
    airport_set: str,
    held: int,
    offset: int,
) -> float | None:
    """Held-out MSE for one (year, offset) fold under the days-1-15 mask.

    Information set the model may see: all OTHER years in full, plus, for the
    held-out year, ONLY the info windows (days 1-15 shifted by offset) of each
    month. The forecast windows (the next 5 days) are predicted and never given
    to the model. This strictly enforces no-future-leakage for the new metric.
    """
    target = _model_target(model)
    sub = df[df["airport"].isin(airports)]
    other_years = sub[sub["date"].dt.year != held]

    info_rows = []
    task_rows = []
    for info_start, info_end, fc_start, fc_end in _month_windows(held, offset):
        info_mask = (sub["date"] >= info_start) & (sub["date"] <= info_end)
        info_rows.append(sub[info_mask])
        fc = sub[(sub["date"] >= fc_start) & (sub["date"] <= fc_end)]
        fc = fc[fc[target].notna()]
        if fc.empty:
            continue
        for ap in airports:
            apfc = fc[fc["airport"] == ap]
            if apfc.empty:
                continue
            for _, r in apfc.iterrows():
                task_rows.append(
                    {
                        "airport": ap,
                        "origin_date": info_end,
                        "target_date": r["date"],
                        "horizon": int((r["date"] - info_end).days),
                        target: r[target],
                    }
                )
    if not task_rows:
        return None

    train_panel = pd.concat([other_years] + info_rows, ignore_index=True)
    tasks = pd.DataFrame(task_rows)
    ctx = FitContext(
        metric="new",
        airport_set=airport_set,
        airports=airports,
        fold=f"{held}_off{offset}",
        extra={"held_out_year": held, "offset": offset},
    )
    model.fit(train_panel, ctx)
    preds = np.asarray(model.predict(tasks, ctx), dtype=float)
    err = tasks[target].to_numpy(dtype=float) - preds
    return float(np.mean(err ** 2))


def evaluate_new(
    model: ForecastModel,
    df: pd.DataFrame,
    airport_set: str,
    airports: tuple[str, ...],
    offsets: tuple[int, ...] = tuple(OFFSETS),
) -> NewMetricResult:
    """Score the NEW metric over the given offsets.

    ``offsets`` defaults to all of OFFSETS (0,5,10,15). Pass ``(0,)`` for a fast
    iteration pass that scores only the standard days-1-15 mask (10 folds), in
    which case the offset upper quartile equals the standard one.
    """
    per_year_standard: dict[int, float] = {}
    per_fold_offset: dict[str, float] = {}
    for held in YEARS:
        for offset in offsets:
            # 2005 has no prior year, so its offset variants are dropped.
            if offset > 0 and held == YEARS[0]:
                continue
            mse = _fold_mse(model, df, airports, airport_set, held, offset)
            if mse is None:
                continue
            if offset == 0:
                per_year_standard[held] = mse
            per_fold_offset[f"{held}_off{offset}"] = mse

    uq_standard = (
        float(np.percentile(list(per_year_standard.values()), 75))
        if per_year_standard
        else float("nan")
    )
    uq_offset = (
        float(np.percentile(list(per_fold_offset.values()), 75))
        if per_fold_offset
        else float("nan")
    )
    return NewMetricResult(
        airport_set=airport_set,
        per_year_mse_standard=per_year_standard,
        per_fold_mse_offset=per_fold_offset,
        upper_quartile_standard=uq_standard,
        upper_quartile_offset=uq_offset,
    )


# ---------------------------------------------------------------------------
# Quick R-style NEW-metric scoring (matches ModelFitting/LassoModel exactly)
# ---------------------------------------------------------------------------
@dataclass
class RStyleResult:
    """Per-lead MSE under the R test convention, directly comparable to the
    ModelFitting.ipynb / LassoModel.ipynb tables."""

    airport_set: str
    test_years: tuple[int, ...]
    per_lead_mse: dict[int, float]  # lead h (day 15+h) -> pooled MSE
    overall_mse: float


def evaluate_r_style(
    model: ForecastModel,
    df: pd.DataFrame,
    airport_set: str,
    airports: tuple[str, ...],
    test_years: tuple[int, ...] = (2013, 2014),
) -> RStyleResult:
    """Score the way the R scripts did: a single fixed holdout (default
    2013-2014), origins on the 15th of every month, forecasting days 16-20
    (leads 1-5). The model trains on all NON-test years. Reports pooled MSE per
    lead so numbers line up with the R per-lead tables.

    This is NOT leave-one-year-out; it reproduces the R evaluation for a
    like-for-like comparison, and it only ever runs the standard day-1-15 mask.
    """
    target = _model_target(model)
    sub = df[df["airport"].isin(airports)]
    other_years = sub[~sub["date"].dt.year.isin(test_years)]

    # As in _fold_mse: the model may see all non-test years in full, PLUS the
    # days-1-15 info window of each test month (never the forecast days). The
    # info windows must be in the fit panel so the model can read the query
    # trajectory for a test-year origin; withholding them leaves the query
    # window empty and the model falls back to the global mean.
    info_rows = []
    task_rows = []
    for year in test_years:
        for month in range(1, 13):
            info_start = pd.Timestamp(year=year, month=month, day=1)
            info_end = pd.Timestamp(year=year, month=month, day=INFO_DAYS)
            info_rows.append(
                sub[(sub["date"] >= info_start) & (sub["date"] <= info_end)]
            )
            fc = sub[
                (sub["date"] > info_end)
                & (sub["date"] <= info_end + pd.Timedelta(days=FORECAST_DAYS))
            ]
            fc = fc[fc[target].notna()]
            for _, r in fc.iterrows():
                task_rows.append(
                    {
                        "airport": r["airport"],
                        "origin_date": info_end,
                        "target_date": r["date"],
                        "horizon": int((r["date"] - info_end).days),
                        target: r[target],
                    }
                )

    train_panel = pd.concat([other_years] + info_rows, ignore_index=True)
    ctx = FitContext(
        metric="new",
        airport_set=airport_set,
        airports=airports,
        fold="rstyle_" + "_".join(map(str, test_years)),
        extra={"r_style": True, "exclude_years": tuple(test_years)},
    )
    model.fit(train_panel, ctx)
    tasks = pd.DataFrame(task_rows)
    preds = np.asarray(model.predict(tasks, ctx), dtype=float)
    err = tasks[target].to_numpy(dtype=float) - preds
    tasks = tasks.assign(sq=err ** 2)
    per_lead = {
        int(h): float(g["sq"].mean()) for h, g in tasks.groupby("horizon")
    }
    return RStyleResult(
        airport_set=airport_set,
        test_years=test_years,
        per_lead_mse=per_lead,
        overall_mse=float(tasks["sq"].mean()),
    )


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------
def _robustness_for_metric(
    model: ForecastModel,
    metric: str,
    subsets: dict[str, tuple[str, ...]],
) -> list[RobustnessFlag]:
    """Compare selected features / tuning between target15 and each random set.

    The comparison probes the model's ``selected_features`` and
    ``tuning_signature`` hooks (present on BaseModel; optional on a bare
    ForecastModel). A model lacking the hooks is treated as having no
    selection/tuning (never flagged).
    """
    flags: list[RobustnessFlag] = []
    get_feat = getattr(model, "selected_features", None)
    get_tune = getattr(model, "tuning_signature", None)

    def ctx_for(label):
        return FitContext(
            metric=metric, airport_set=label, airports=subsets[label], fold="robustness"
        )

    base_feat = tuple(get_feat(ctx_for("target15"))) if get_feat else ()
    base_tune = tuple(get_tune(ctx_for("target15"))) if get_tune else ()
    for label in subsets:
        if label == "target15":
            continue
        feat = tuple(get_feat(ctx_for(label))) if get_feat else ()
        tune = tuple(get_tune(ctx_for(label))) if get_tune else ()
        fdiff = feat != base_feat
        tdiff = tune != base_tune
        detail = ""
        if fdiff:
            detail += (
                f" features target15={base_feat} vs {label}={feat};"
            )
        if tdiff:
            detail += f" tuning target15={base_tune} vs {label}={tune};"
        flags.append(
            RobustnessFlag(
                airport_set=label,
                metric=metric,
                features_differ=fdiff,
                tuning_differs=tdiff,
                detail=detail.strip(),
            )
        )
    return flags


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------
def evaluate(
    model: ForecastModel,
    df: pd.DataFrame,
    *,
    model_name: str | None = None,
    subsets: dict[str, tuple[str, ...]] | None = None,
    seeds: tuple[int, ...] = DEFAULT_RANDOM_SEEDS,
    run_old: bool = True,
    run_new: bool = True,
    new_offsets: tuple[int, ...] = tuple(OFFSETS),
) -> HarnessResult:
    """Score a model on both metrics across the target-15 and random subsets.

    Returns a ``HarnessResult`` with per-subset OLD/NEW results and robustness
    flags. ``model_name`` defaults to ``model.name`` if present.
    """
    if subsets is None:
        subsets = make_airport_subsets(df, seeds=seeds)
    name = model_name or getattr(model, "name", type(model).__name__)
    result = HarnessResult(model_name=name)

    for label, airports in subsets.items():
        if run_old:
            result.old[label] = evaluate_old(model, df, label, airports)
        if run_new:
            result.new[label] = evaluate_new(
                model, df, label, airports, offsets=new_offsets
            )

    if run_old:
        result.robustness += _robustness_for_metric(model, "old", subsets)
    if run_new:
        result.robustness += _robustness_for_metric(model, "new", subsets)
    return result
