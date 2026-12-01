"""Score BEN models with SPENCER's existing harness (mean temperature).

Run from the project root or use VS Code's Run Python File:
    python ModelFittingScratchWork/BEN/evaluate_with_spencer.py
    python ModelFittingScratchWork/BEN/evaluate_with_spencer.py --metric new --offsets 0
    python ModelFittingScratchWork/BEN/evaluate_with_spencer.py --metric all --random-seeds 0 1 2
    python ModelFittingScratchWork/BEN/evaluate_with_spencer.py --metric chart --then-expanded --jobs 3

Default: fixed 2013/2014 holdout, days 16--20, target 15 airports. Outputs go to
outputs/ben_spencer_harness/rstyle/. Other choices: new = Spencer's LOYO monthly
and shifted-window scores; old = rolling LOYO; all = all three protocols.

Families: forward (four dew/season variants), joint (all airports, mandatory
airport intercepts and sin/cos, temperature*humidity and temperature*dew),
average (four variants), differenced (with/without sin/cos). Forward and joint
use the existing R AIC functions without changing their selection rules.
Undifferenced models are independently fitted/selected for leads 1--5.
The original one-day differenced regressions are applied recursively for five
days, carrying humidity at the origin forward for unobserved future humidity.
Average models use the same regressors as model_comparison, shifted to each
forecast origin for a direct horizon-specific fit.

Each fold refits on non-test years; test-year info windows supply predictors
only. The joint fit always uses every airport, while scoring only the requested
subset. Gaps stay calendar gaps. No forecast-day observations become inputs.
Missing required prediction inputs use a training-only airport seasonal fit;
predictions.csv marks each fallback (no tasks are silently discarded).

Requires numpy, pandas, pyreadr (SPENCER/requirements.txt) and Rscript. Set
--rscript or RSCRIPT if Rscript is not on PATH. No extra R packages required.
Cache keys include training values, model settings and source code. Cached
coefficients avoid repeating identical fits across offsets/subsets. Original
notebooks and their result files are not modified.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

BEN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BEN_DIR.parents[1]
sys.path.insert(0, str(BEN_DIR.parent / "SPENCER"))
from data_loader import TARGET_AIRPORTS, load_weather
from harness import evaluate, evaluate_new, evaluate_r_style, make_airport_subsets
from model_interface import BaseModel, FitContext

PANEL_COLUMNS = ["airport", "date", "tmean", "hum_mean", "dew_mean"]
FAMILIES = ("forward", "joint", "average", "differenced")


def find_rscript(explicit: str | None = None) -> str:
    supplied = explicit or os.environ.get("RSCRIPT")
    if supplied:
        path = shutil.which(supplied) or supplied
        if Path(path).is_file():
            return str(path)
        raise FileNotFoundError(f"Rscript not found: {supplied}")
    found = shutil.which("Rscript")
    if found:
        return found
    if os.name == "nt":
        roots = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "R"
        candidates = sorted(roots.glob("R-*/bin/Rscript.exe"), reverse=True)
        if candidates:
            return str(candidates[0])
    raise FileNotFoundError("Install R or pass --rscript /path/to/Rscript.")


def _season(dates: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    days = (pd.to_datetime(dates) - pd.Timestamp("2005-01-01")).dt.days.to_numpy()
    angle = 2 * np.pi * days / 365.25
    return np.sin(angle), np.cos(angle)


@np.errstate(invalid="ignore", divide="ignore")
def task_features(history: pd.DataFrame, tasks: pd.DataFrame) -> pd.DataFrame:
    """Exact-date lookups, always at/before origin, never positional shifts."""
    history = history.drop_duplicates(["airport", "date"]).set_index(["airport", "date"])
    tasks = tasks.reset_index(drop=True)
    features = pd.DataFrame(index=tasks.index)
    temps = []
    for k in range(11):
        dates = pd.to_datetime(tasks["origin_date"]) - pd.Timedelta(days=k)
        keys = pd.MultiIndex.from_arrays([tasks["airport"], dates], names=["airport", "date"])
        observed = history.reindex(keys)
        temps.append(observed["tmean"].to_numpy(dtype=float))
        if k < 10:
            features[f"temp_lag{k+1}"] = temps[-1]
            features[f"humidity_lag{k+1}"] = observed["hum_mean"].to_numpy(dtype=float) / 100
            features[f"dew_lag{k+1}"] = observed["dew_mean"].to_numpy(dtype=float)
    for k in range(1, 11):
        features[f"change_lag{k}"] = temps[k-1] - temps[k]
        features[f"temp_x_humidity_lag{k}"] = features[f"temp_lag{k}"] * features[f"humidity_lag{k}"]
        features[f"temp_x_dew_lag{k}"] = features[f"temp_lag{k}"] * features[f"dew_lag{k}"]
        features[f"change_x_humidity_lag{k}"] = features[f"change_lag{k}"] * features[f"humidity_lag{k}"]
    for name in ("temp", "humidity", "dew"):
        # Missing days remain missing, matching R's rowMeans(na.rm=FALSE).
        features[f"{name}_avg10"] = features[[f"{name}_lag{k}" for k in range(1, 11)]].mean(axis=1, skipna=False)
    features["annual_sin"], features["annual_cos"] = _season(tasks["target_date"])
    return features


class BenModel(BaseModel):
    def __init__(self, full_panel: pd.DataFrame, family: str, *, dew: bool = False,
                 season: bool = False, rscript: str | None = None,
                 cache_dir: Path | None = None, jobs: int = 1, target: str = 'tmean'):
        if family not in FAMILIES:
            raise ValueError(f"Unknown family: {family}")
        self.family, self.dew, self.season = family, dew, season
        self.target = target
        variant = f"{'dew' if dew else 'no_dew'}_{'season' if season else 'no_season'}"
        self.name = "joint_all_airports" if family == "joint" else f"{family}_{variant}"
        self.full_panel = full_panel[PANEL_COLUMNS]
        self.rscript = find_rscript(rscript)
        if jobs < 1:
            raise ValueError('jobs must be positive')
        self.jobs = jobs
        self.cache_dir = Path(cache_dir or PROJECT_ROOT / "outputs/ben_spencer_harness/cache")
        self.prediction_frames: list[pd.DataFrame] = []
        self.fit_frames: list[pd.DataFrame] = []
        self.coefficient_frames: list[pd.DataFrame] = []
        self.path_frames: list[pd.DataFrame] = []
        self._signatures: dict[tuple[str, str], set[str]] = {}

    def fit(self, train: pd.DataFrame, context: FitContext) -> None:
        started = time.perf_counter()
        excluded = tuple(context.extra.get("exclude_years", ()))
        if "held_out_year" in context.extra:
            excluded = (int(context.extra["held_out_year"]),)
        if not excluded:
            raise ValueError("Expected the harness's excluded/held-out year context.")
        self.history = train[PANEL_COLUMNS].drop_duplicates(["airport", "date"]).copy()
        # Evaluation-only exclusions must not remove labels from OTHER training
        # years. Restore canonical values only for dates permitted by the harness;
        # held-out years are removed below, including their information windows.
        allowed_dates = pd.DatetimeIndex(train["date"].unique())
        fitting = self.full_panel[self.full_panel["date"].isin(allowed_dates)]
        if self.family != 'joint':
            fitting = fitting[fitting['airport'].isin(context.airports)]
        fitting = fitting[~fitting["date"].dt.year.isin(excluded)]
        fitting = fitting.sort_values(["airport", "date"]).reset_index(drop=True)
        if fitting.empty or fitting.duplicated(["airport", "date"]).any():
            raise ValueError("Empty or duplicated fitting panel.")
        digest = hashlib.sha256(f"v1:{self.family}:{self.dew}:{self.season}".encode())
        for source in (Path(__file__), BEN_DIR / "spencer_harness_models.R",
                       BEN_DIR / "forward_selection_helpers.R", BEN_DIR / "joint_airport_model.R"):
            digest.update(source.read_bytes())
        digest.update(pd.util.hash_pandas_object(fitting, index=False).to_numpy().tobytes())
        self.artifact_dir = self.cache_dir / digest.hexdigest()[:24]
        complete = self.artifact_dir / "complete.json"
        cache_hit = complete.exists()
        if not complete.exists():
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="ben_fit_") as temporary:
                panel_csv = Path(temporary) / "panel.csv"
                fitting.to_csv(panel_csv, index=False, date_format="%Y-%m-%d", na_rep="NA")
                horizons = [1] if self.family == 'differenced' else list(range(1, 6))
                def fit_horizon(h):
                    directory = self.artifact_dir / f'h{h}'
                    command = [self.rscript, "--vanilla", str(BEN_DIR / "spencer_harness_models.R"),
                               str(panel_csv), str(directory), self.family,
                               str(int(self.dew)), str(int(self.season)), str(h)]
                    result = subprocess.run(command, text=True, capture_output=True, cwd=PROJECT_ROOT)
                    if result.returncode:
                        raise RuntimeError(f"R fitting failed for {self.name}, {context.fold}, h={h}:\n{result.stdout}\n{result.stderr}")
                    return directory
                with ThreadPoolExecutor(max_workers=min(self.jobs, len(horizons))) as pool:
                    directories = list(pool.map(fit_horizon, horizons))
                for filename, unique_columns in (("coefficients.csv", ["airport", "horizon", "term"]),
                                                 ("training_metrics.csv", ["airport", "horizon"]),
                                                 ("selection_paths.csv", ["airport", "horizon", "step"])):
                    files = [d / filename for d in directories if (d / filename).exists()]
                    if files:
                        pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates(
                            unique_columns).to_csv(self.artifact_dir / filename, index=False)
            complete.write_text(json.dumps({"model": self.name, "excluded_years": excluded,
                "target": self.target,
                "training_airports": sorted(fitting["airport"].unique().tolist()),
                "rscript": self.rscript}), encoding="utf-8")
        self.coefficients = pd.read_csv(self.artifact_dir / "coefficients.csv")
        meta = {"model": self.name, "target": self.target, "metric": context.metric, "airport_set": context.airport_set,
                "fold": context.fold, "training_airports": fitting["airport"].nunique(),
                "cache_key": self.artifact_dir.name}
        self.fit_frames.append(pd.read_csv(self.artifact_dir / "training_metrics.csv").assign(**meta))
        progress_file = getattr(self, 'progress_file', None)
        if progress_file is not None:
            pd.DataFrame([dict(model=self.name, target=self.target, fold=context.fold,
                cache_hit=cache_hit, elapsed_seconds=time.perf_counter()-started)]).to_csv(
                    progress_file, mode='a', index=False, header=not progress_file.exists())
        self.coefficient_frames.append(self.coefficients.assign(**meta))
        path_file = self.artifact_dir / "selection_paths.csv"
        if path_file.exists():
            self.path_frames.append(pd.read_csv(path_file).assign(**meta))
        # Compare weather-term sets per fold/lead across subsets. Airport-specific
        # intercept names are deliberately excluded from this robustness signature.
        selected = self.coefficients[self.coefficients["horizon"] > 0]
        selected = selected[~selected["term"].str.startswith(("airport_", "sin_", "cos_"))]
        signature = self._signatures.setdefault((context.metric, context.airport_set), set())
        signature.update(f"{context.fold}:h{r.horizon}:{r.term}" for r in selected.itertuples())
        print(f"  {self.name}: {context.airport_set} {context.fold}, "
              f"trained on {fitting['airport'].nunique()} airports", flush=True)

    def selected_features(self, context: FitContext) -> tuple[str, ...]:
        return tuple(sorted(self._signatures.get((context.metric, context.airport_set), ())))

    def tuning_signature(self, context: FitContext) -> tuple:
        return (self.family, 10, self.dew, self.season, "AIC" if self.family in ("forward", "joint") else "OLS")

    @np.errstate(invalid="ignore")
    def _linear(self, features: pd.DataFrame, airports: pd.Series, h: int,
                *, fallback: bool = False) -> tuple[np.ndarray, np.ndarray]:
        result = np.full(len(features), np.nan)
        missing = np.ones(len(features), dtype=bool)
        coefficients = self.coefficients[self.coefficients["horizon"] == (0 if fallback else h)]
        for airport in airports.unique():
            rows = np.flatnonzero(airports.to_numpy() == airport)
            group = "__joint__" if self.family == "joint" and not fallback else airport
            b = coefficients[coefficients["airport"] == group].set_index("term")["estimate"]
            if b.empty:
                continue
            f = features.iloc[rows]
            if group == "__joint__":
                required = [f"airport_{airport}", f"sin_{airport}", f"cos_{airport}"]
                if not all(term in b.index for term in required):
                    continue
                values = (b[required[0]] + b[required[1]]*f["annual_sin"].to_numpy()
                          + b[required[2]]*f["annual_cos"].to_numpy())
                weather = b[~b.index.str.startswith(("airport_", "sin_", "cos_"))]
            else:
                values = np.full(len(rows), b.get("(Intercept)", 0.0))
                weather = b.drop("(Intercept)", errors="ignore")
            for term, value in weather.items():
                values = values + value * f[term].to_numpy()
            result[rows] = values
            missing[rows] = ~np.isfinite(values)
        return result, missing

    @np.errstate(invalid='ignore')
    def _recursive_differences(self, tasks: pd.DataFrame, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        # Advance every independent origin in one NumPy batch per lead.
        keys = pd.MultiIndex.from_frame(tasks[["airport", "origin_date"]])
        codes, unique = pd.factorize(keys, sort=False)
        _, first_rows = np.unique(codes, return_index=True)
        initial = features.iloc[first_rows]
        airports = tasks.iloc[first_rows]["airport"].reset_index(drop=True)
        origins = tasks.iloc[first_rows]["origin_date"].reset_index(drop=True)
        changes = initial[[f"change_lag{k}" for k in range(1, 11)]].to_numpy().copy()
        humidity = initial[[f"humidity_lag{k}" for k in range(1, 11)]].to_numpy().copy()
        level = initial["temp_lag1"].to_numpy().copy()
        paths = np.full((len(unique), 5), np.nan)
        fallbacks = np.zeros((len(unique), 5), dtype=bool)
        cumulative_fallback = np.zeros(len(unique), dtype=bool)
        for lead in range(1, int(tasks["horizon"].max()) + 1):
            frame = pd.DataFrame({f"change_lag{k}": changes[:, k-1] for k in range(1, 11)})
            for k in range(1, 11):
                frame[f"humidity_lag{k}"] = humidity[:, k-1]
                frame[f"change_x_humidity_lag{k}"] = changes[:, k-1]*humidity[:, k-1]
            frame["annual_sin"], frame["annual_cos"] = _season(origins + pd.Timedelta(days=lead))
            delta, missing = self._linear(frame, airports, 1)
            missing |= ~np.isfinite(level)
            new_level = level+delta
            if missing.any():
                replacement, _ = self._linear(frame, airports, 0, fallback=True)
                new_level[missing] = replacement[missing]
            delta = new_level-level
            changes = np.column_stack([delta, changes[:, :9]])
            humidity = np.column_stack([humidity[:, 0], humidity[:, :9]])
            level = new_level
            paths[:, lead-1] = level
            cumulative_fallback |= missing
            fallbacks[:, lead-1] = cumulative_fallback
        columns = tasks["horizon"].to_numpy(dtype=int)-1
        return paths[codes, columns], fallbacks[codes, columns]

    def predict(self, tasks: pd.DataFrame, context: FitContext) -> np.ndarray:
        tasks = tasks.reset_index(drop=True).copy()
        for column in ("origin_date", "target_date"):
            tasks[column] = pd.to_datetime(tasks[column])
        if not tasks["horizon"].isin(range(1, 6)).all():
            raise ValueError("Expected forecast horizons 1--5.")
        if not ((tasks["target_date"]-tasks["origin_date"]).dt.days == tasks["horizon"]).all():
            raise ValueError("Target date does not match the stated origin and horizon.")
        # OLD is rolling forecasting: its prebuilt tasks intentionally reveal
        # past held-out observations. Read only the exact <=origin dates needed.
        # NEW/R-style read solely the panel masked by Spencer's harness.
        history = self.full_panel if context.metric == "old" else self.history
        features = task_features(history, tasks)
        if self.family == "differenced":
            predicted, fallback = self._recursive_differences(tasks, features)
        else:
            predicted = np.full(len(tasks), np.nan)
            fallback = np.zeros(len(tasks), dtype=bool)
            for h, positions in tasks.groupby("horizon").groups.items():
                positions = np.asarray(positions)
                values, missing = self._linear(features.loc[positions], tasks.loc[positions, "airport"], int(h))
                if missing.any():
                    replacement, _ = self._linear(features.loc[positions], tasks.loc[positions, "airport"], 0, fallback=True)
                    values[missing] = replacement[missing]
                predicted[positions], fallback[positions] = values, missing
        if not np.isfinite(predicted).all():
            raise ValueError("Non-finite predictions, including after seasonal fallback.")
        output = tasks[["airport", "origin_date", "target_date", "horizon", "tmean"]].rename(columns={"tmean": "actual"})
        output = output.assign(model=self.name, target=self.target, metric=context.metric, airport_set=context.airport_set,
                               fold=context.fold, predicted=predicted, fallback=fallback)
        self.prediction_frames.append(output)
        return predicted

    def save_outputs(self, destination: Path) -> None:
        directory = destination / self.name
        directory.mkdir(parents=True, exist_ok=True)
        for name, frames in (("predictions", self.prediction_frames), ("training_metrics", self.fit_frames),
                             ("coefficients", self.coefficient_frames), ("selection_paths", self.path_frames)):
            if frames:
                pd.concat(frames, ignore_index=True).to_csv(directory / f"{name}.csv", index=False)


def score_rows(predictions: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for group, frame in predictions.groupby(keys, sort=True):
        if not isinstance(group, tuple):
            group = (group,)
        error = frame["actual"].to_numpy() - frame["predicted"].to_numpy()
        sst = np.sum((frame["actual"]-frame["actual"].mean())**2)
        rows.append(dict(zip(keys, group), n=len(frame), MSE=float(np.mean(error**2)),
                         R2=float(1-np.sum(error**2)/sst) if sst > 0 else np.nan,
                         fallback_n=int(frame["fallback"].sum())))
    return pd.DataFrame(rows)


def model_variants(families):
    for family in families:
        variants = [(True, True)] if family == 'joint' else (
            [(False, False), (False, True)] if family == 'differenced' else
            [(dew, season) for dew in (False, True) for season in (False, True)])
        for dew, season in variants:
            yield family, dew, season


def complete_window_mask(missing: np.ndarray) -> np.ndarray:
    """All 15 days available after at most three within-window carried days."""
    four_missing = (missing[3:] & missing[2:-1] & missing[1:-2] & missing[:-3]).any(axis=1)
    bad_run = np.lib.stride_tricks.sliding_window_view(four_missing, 12).any(axis=1)
    return ~missing[:-14].any(axis=1) & ~bad_run


def chart_origin_eligibility() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce LassoDepartureModel's common 15-day-window mask, without fits.

    Both collinearity data sets must have all window features after a maximum
    three-day within-window forward fill. That is equivalent to an observed
    first day and no run of four missing days for any predictor. This mask also
    works for shifted-window cross-validation after the chart comparison.
    """
    import pyreadr
    masks = []
    truth = None
    for dataset in ('means', 'none'):
        objects = pyreadr.read_r(str(PROJECT_ROOT / 'data' / f'weather_clean_collin_{dataset}.rda'))
        daily = objects['weather_cleaned'].copy()
        daily['date'] = pd.to_datetime(daily['date'])
        daily['airport'] = daily['airport'].astype(str)
        daily = daily.sort_values(['airport', 'date']).reset_index(drop=True)
        predictors = objects['predictor_cols'].iloc[:, 0].tolist()
        variables = list(dict.fromkeys(['tmax', 'tmean', 'tmin'] +
                        [p for p in predictors if p not in ('gust_max', 'wind_dir')]))
        pieces = []
        for airport, d in daily.groupby('airport', sort=True):
            if not (d.date.diff().dropna() == pd.Timedelta(days=1)).all():
                raise ValueError(f'Non-daily chart reference series: {airport}')
            missing = d[variables].isna().to_numpy()
            eligible = complete_window_mask(missing)
            pieces.append(pd.DataFrame(dict(airport=airport, origin_date=d.date.iloc[14:].to_numpy(), eligible=eligible)))
        mask = pd.concat(pieces, ignore_index=True).set_index(['airport', 'origin_date'])['eligible']
        masks.append(mask)
        if truth is None:
            truth = daily[['airport', 'date', 'tmax', 'tmean', 'tmin']]
        else:
            pd.testing.assert_frame_equal(truth.reset_index(drop=True),
                daily[['airport', 'date', 'tmax', 'tmean', 'tmin']].reset_index(drop=True))
    eligible = (masks[0] & masks[1]).rename('eligible').reset_index()
    return eligible, truth


def chart_scoring_panel(raw: pd.DataFrame, truth: pd.DataFrame, eligible: pd.DataFrame,
                        target: str, offset: int) -> pd.DataFrame:
    # The model's own lagged temperature is the chosen response temperature.
    panel = raw[['airport', 'date', target, 'hum_mean', 'dew_mean']].rename(columns={target: 'tmean'}).copy()
    actual = truth[['airport', 'date', target]].rename(columns={target: 'reference_actual'})
    panel = panel.merge(actual, on=['airport', 'date'], validate='one_to_one')
    reference = eligible.set_index(['airport', 'origin_date'])['eligible']
    for h in range(1, 6):
        # With offset N, forecast day is (16-N)..(20-N); offsets are <=15.
        rows = panel.date.dt.day.eq(15-offset+h)
        origins = panel.loc[rows, 'date']-pd.Timedelta(days=h)
        keys = pd.MultiIndex.from_arrays([panel.loc[rows, 'airport'], origins], names=reference.index.names)
        good = reference.reindex(keys).fillna(False).to_numpy(dtype=bool)
        labels = panel.loc[rows, 'reference_actual'].to_numpy().copy()
        labels[~good] = np.nan
        panel.loc[rows, 'tmean'] = labels
    return panel.drop(columns='reference_actual')


def previous_chart() -> pd.DataFrame:
    network = pd.read_csv(PROJECT_ROOT / 'outputs/lasso_departure/network_error_by_day.csv')
    raw = pd.read_csv(PROJECT_ROOT / 'outputs/lasso_departure/loyo_error_by_day.csv')
    labels = {'seasonal only': 'Seasonal only',
        'LASSO departure (means)': 'Departure LASSO - own airport only',
        'Ridge departure (means)': 'Departure ridge - own airport only',
        'LASSO departure + network (means)': 'Departure LASSO + network',
        'Ridge departure + network (means)': 'Departure ridge + network'}
    rows = network[network.airports.eq('15 target airports') & network.model.isin(labels)].copy()
    rows['model'] = rows.model.map(labels)
    raw_rows = raw[raw.airports.eq('15 target airports') & raw.model.eq('LASSO raw (means)')].copy()
    raw_rows['model'] = 'Raw-feature LASSO'
    result = pd.concat([rows, raw_rows], ignore_index=True)[['model', 'h', 'MSE']]
    result = result.rename(columns={'h': 'horizon'})
    if len(result) != 30:
        raise ValueError('Expected the six saved chart models and five leads each.')
    result['source'] = 'existing saved results outside BEN'
    return result


def run_chart_comparison(args) -> None:
    """Identical chart test first; expanded CV runs only after its report exists."""
    raw = load_weather().copy()
    eligibility, truth = chart_origin_eligibility()
    reference = previous_chart()
    expected = pd.read_csv(PROJECT_ROOT / 'outputs/lasso_departure/loyo_error_by_day.csv')
    expected = expected[expected.airports.eq('15 target airports') & expected.model.eq('seasonal only')].set_index('h')['n']
    targets = ('tmax', 'tmean', 'tmin')
    rscript = find_rscript(args.rscript)
    cache_dir = args.output_dir / 'cache'
    # The chart's clean responses must be the same quantities as BEN's responses.
    joined = raw.merge(truth, on=['airport', 'date'], suffixes=('_ben', '_chart'), validate='one_to_one')
    for target in targets:
        np.testing.assert_allclose(joined[f'{target}_ben'], joined[f'{target}_chart'], equal_nan=True,
                                   err_msg=f'Chart and BEN actuals differ for {target}')
    del joined
    chart_directory = args.output_dir / 'chart_matched'
    chart_directory.mkdir(parents=True, exist_ok=True)
    key_frames = []
    for target in targets:
        panel = chart_scoring_panel(raw, truth, eligibility, target, 0)
        keys = panel[panel.airport.isin(TARGET_AIRPORTS) & panel.date.dt.day.between(16, 20) & panel.tmean.notna()].copy()
        keys['target'] = target
        keys['horizon'] = keys.date.dt.day-15
        keys['origin_date'] = keys.date-pd.to_timedelta(keys.horizon, unit='D')
        key_frames.append(keys[['airport', 'target', 'origin_date', 'date', 'horizon', 'tmean']])
    evaluation_keys = pd.concat(key_frames, ignore_index=True).rename(columns={'date': 'target_date', 'tmean': 'actual'})
    counts = evaluation_keys.groupby('horizon').size()
    for h in range(1, 6):
        if counts.loc[h] != expected.loc[h]:
            raise ValueError(f'Preflight forecast-count mismatch for lead {h}: BEN {counts.loc[h]}, chart {expected.loc[h]}')
    evaluation_keys.to_csv(chart_directory / 'evaluation_keys.csv', index=False)
    print(f'Chart preflight passed: {len(evaluation_keys)} forecasts, exact reference counts at every lead.', flush=True)
    phases = ('chart_matched', 'expanded_cv') if args.then_expanded else ('chart_matched',)
    for phase in phases:
        destination = args.output_dir / phase
        destination.mkdir(parents=True, exist_ok=True)
        progress_file = destination / 'fit_progress.csv'
        if progress_file.exists():
            progress_file.write_text('', encoding='utf-8')
            progress_file.unlink()
        all_predictions, all_summaries = [], []
        offsets = (0,) if phase == 'chart_matched' else tuple(args.offsets)
        for target in targets:
            canonical = raw[['airport', 'date', target, 'hum_mean', 'dew_mean']].rename(columns={target: 'tmean'})
            scoring = {off: chart_scoring_panel(raw, truth, eligibility, target, off) for off in offsets}
            for family, dew, season in model_variants(args.models):
                model = BenModel(canonical, family, dew=dew, season=season, target=target,
                                 rscript=rscript, cache_dir=cache_dir, jobs=args.jobs)
                model.progress_file = progress_file
                print(f'Evaluating {phase}: {model.name}, {target}', flush=True)
                fold_scores = {}
                standard = {}
                for offset in offsets:
                    result = evaluate_new(model, scoring[offset], 'target15', tuple(TARGET_AIRPORTS), offsets=(offset,))
                    fold_scores.update(result.per_fold_mse_offset)
                    standard.update(result.per_year_mse_standard)
                summary = dict(model=model.name, target=target, per_year_mse_standard=standard,
                    per_fold_mse_offset=fold_scores,
                    upper_quartile_standard=float(np.percentile(list(standard.values()), 75)) if standard else None,
                    upper_quartile_offset=float(np.percentile(list(fold_scores.values()), 75)))
                all_summaries.append(summary)
                model.save_outputs(destination / target)
                (destination / target / model.name / 'harness_result.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
                predictions = pd.concat(model.prediction_frames, ignore_index=True)
                all_predictions.append(predictions)
                pooled = pd.concat(all_predictions, ignore_index=True)
                score_rows(pooled, ['model', 'horizon']).to_csv(destination / 'mse_by_horizon.csv', index=False)
                score_rows(pooled, ['model', 'target', 'horizon']).to_csv(destination / 'mse_by_target_horizon.csv', index=False)
                score_rows(pooled, ['model', 'airport', 'horizon']).to_csv(destination / 'mse_by_airport_horizon.csv', index=False)
                score_rows(pooled, ['model', 'fold', 'horizon']).to_csv(destination / 'mse_by_fold_horizon.csv', index=False)
                (destination / 'harness_results.json').write_text(json.dumps(all_summaries, indent=2), encoding='utf-8')
        pooled = pd.concat(all_predictions, ignore_index=True)
        by_day = score_rows(pooled, ['model', 'horizon'])
        if phase == 'chart_matched':
            for _, row in by_day.iterrows():
                if int(row['n']) != int(expected.loc[int(row['horizon'])]):
                    raise ValueError(f'Forecast count differs from original chart: {row.to_dict()}')
            ben = by_day[['model', 'horizon', 'MSE']].copy()
            ben['model'] = 'BEN: '+ben.model
            ben['source'] = 'BEN matched LOYO test, three targets pooled'
            comparison = pd.concat([reference, ben], ignore_index=True)
            comparison.to_csv(destination / 'comparison_to_previous_chart.csv', index=False)
            table = comparison.pivot(index='model', columns='horizon', values='MSE')
            table.columns = [f'Day {15+h}' for h in table.columns]
            table['Average MSE'] = table.mean(axis=1)
            table.sort_values('Average MSE').to_csv(destination / 'comparison_table.csv')
            print(table.sort_values('Average MSE').round(3).to_string(), flush=True)
        # A single pooled MSE for every fold, including pooling all three targets
        # BEFORE taking the 75th percentile, as Spencer's criterion requires.
        fold_totals = score_rows(pooled, ['model', 'fold'])
        fold_totals.to_csv(destination / 'mse_by_fold.csv', index=False)
        uq = fold_totals.groupby('model')['MSE'].quantile(.75).rename('upper_quartile_MSE').reset_index()
        uq.to_csv(destination / 'harness_scores.csv', index=False)
        score_rows(pooled, ['model']).to_csv(destination / 'overall_scores.csv', index=False)
        config = dict(protocol=phase, test_years=list(range(2005, 2015)), targets=targets,
            evaluation_airports=TARGET_AIRPORTS, offsets=offsets, jobs=args.jobs,
            joint_training_airports=raw.airport.nunique(), info_days=15, forecast_days=[16,17,18,19,20],
            eligibility='LassoDepartureModel common means/none 15-day window, within-window forward fill limit 3',
            ben_training='original clean data; daily training examples; held-out year removed for every fit',
            models_outside_ben='read saved CSV summaries only; no refitting',
            differenced_forecast='recursive one-day model; future humidity carried from origin')
        (destination / 'run_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        print(f'Completed {phase}: {destination.resolve()}', flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", choices=("rstyle", "new", "old", "cv", "all", "chart"), default="rstyle")
    parser.add_argument("--models", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--random-seeds", nargs="*", type=int, default=[])
    parser.add_argument("--offsets", nargs="+", type=int, choices=(0, 5, 10, 15), default=[0, 5, 10, 15])
    parser.add_argument("--test-years", nargs="+", type=int, default=[2013, 2014])
    parser.add_argument("--rscript")
    parser.add_argument("--jobs", type=int, default=3, help="Concurrent R horizon fits (use 1 for minimum memory).")
    parser.add_argument('--then-expanded', action='store_true', help='After the chart comparison, run expanded shifted-window CV.')
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/ben_spencer_harness")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.metric == 'chart':
        if 0 not in args.offsets:
            parser.error('--offsets must include 0')
        run_chart_comparison(args)
        return
    if args.metric in ("new", "cv", "all") and 0 not in args.offsets:
        parser.error("--offsets must include 0 to report the standard monthly score.")
    panel = load_weather()[PANEL_COLUMNS].copy()
    rscript = find_rscript(args.rscript)
    subsets = make_airport_subsets(panel, seeds=tuple(args.random_seeds))
    metrics = ("rstyle", "new", "old") if args.metric == "all" else (("new", "old") if args.metric == 'cv' else (args.metric,))
    for metric in metrics:
        destination = args.output_dir / metric
        destination.mkdir(parents=True, exist_ok=True)
        summaries, horizon_frames, airport_frames, fold_frames, harness_scores = [], [], [], [], []
        for family in args.models:
            variants = [(True, True)] if family == "joint" else (
                [(False, False), (False, True)] if family == "differenced" else
                [(dew, season) for dew in (False, True) for season in (False, True)])
            for dew, season in variants:
                model = BenModel(panel, family, dew=dew, season=season,
                                 rscript=rscript, cache_dir=args.output_dir / "cache", jobs=args.jobs)
                print(f"Evaluating {model.name}: {metric}", flush=True)
                if metric == "rstyle":
                    results = {label: asdict(evaluate_r_style(model, panel, label, airports,
                                    test_years=tuple(args.test_years))) for label, airports in subsets.items()}
                    summary = {"model_name": model.name, "rstyle": results}
                    for label, values in results.items():
                        harness_scores.append(dict(model=model.name, airport_set=label,
                                                   overall_MSE=values["overall_mse"]))
                else:
                    result = evaluate(model, panel, subsets=subsets, run_old=metric == "old",
                                      run_new=metric == "new", new_offsets=tuple(args.offsets))
                    summary = asdict(result)
                    print(result.summary(), flush=True)
                    for label, values in result.old.items():
                        harness_scores.append(dict(model=model.name, airport_set=label, mean_year_MSE=values.mean_mse))
                    for label, values in result.new.items():
                        harness_scores.append(dict(model=model.name, airport_set=label,
                            upper_quartile_standard=values.upper_quartile_standard,
                            upper_quartile_offset=values.upper_quartile_offset))
                summaries.append(summary)
                model.save_outputs(destination)
                (destination / model.name / "harness_result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                predictions = pd.concat(model.prediction_frames, ignore_index=True)
                keys = ["model", "metric", "airport_set"]
                horizon_frames.append(score_rows(predictions, keys+["horizon"]))
                airport_frames.append(score_rows(predictions, keys+["airport", "horizon"]))
                fold_frames.append(score_rows(predictions, keys+["fold", "horizon"]))
                # Checkpoint after each completed model, so long runs are reviewable.
                pd.concat(horizon_frames).to_csv(destination / "mse_by_horizon.csv", index=False)
                pd.concat(airport_frames).to_csv(destination / "mse_by_airport_horizon.csv", index=False)
                pd.concat(fold_frames).to_csv(destination / "mse_by_fold_horizon.csv", index=False)
                pd.DataFrame(harness_scores).to_csv(destination / "harness_scores.csv", index=False)
                (destination / "harness_results.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
                print(horizon_frames[-1].to_string(index=False), flush=True)
        (destination / "run_config.json").write_text(json.dumps({
            "metric": metric, "families": args.models, "test_years": args.test_years,
            "offsets": args.offsets, "subsets": subsets, "joint_training_airports": panel["airport"].nunique(),
            "target": "tmean", "rscript": rscript,
            "jobs": args.jobs,
            "differenced_forecast": "recursive; humidity carried forward from origin",
            "missing_prediction_inputs": "training-only per-airport seasonal fallback",
        }, indent=2), encoding="utf-8")
        print(f"Saved results to {destination.resolve()}", flush=True)


if __name__ == "__main__":
    main()
