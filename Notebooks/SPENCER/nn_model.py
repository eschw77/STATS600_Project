"""Nearest-neighbors (analog) temperature forecaster -- v1, tmean only.

The single idea: describe each 15-day window by a compact tmean signature, and
forecast by averaging the realized continuations of the K most similar
historical windows.

Window signature and distance
-----------------------------
A window's signature is 6 numbers: the tmean of its 5 most recent days (newest
last) plus the MEAN tmean of the 10 days before those. Distance between two
windows is the sum of squared differences of these 6 numbers -- the recent 5
days are compared day by day, and the older stretch is compared only through
its 10-day average. This keeps the recent trajectory sharp while summarising
the slower background, and it is much cheaper than comparing all 15 days.

Candidate restriction
----------------------
Only windows whose end date lands within ``SEASON_DAYS`` (by day-of-year, so it
matches across years) of the query's origin date are considered. Forecasting is a
seasonal problem, so analogs from the same part of the calendar are the only
sensible matches, and the restriction shrinks the search set dramatically.

Forecasting a task (airport, origin_date, target_date, horizon)
---------------------------------------------------------------
  * The query signature is built from the tmean available at/before origin_date.
  * Among candidate windows within the seasonal band, take the K nearest
    by the distance above, then predict tmean at the task's horizon as the mean
    of those neighbors' realized tmean `horizon` days after their window end.

This covers both harness metrics with one code path: the OLD metric's 1-5 day
horizons and the NEW metric's days 16-20 (horizons 1-5 after the day-15 info
window) both reduce to "window ending at origin_date, predict `horizon` days
ahead". The harness hands us a train slice already masked for the fold, so we
never see neighbor outcomes dated after what the fold allows.

Missing-data choice: a candidate window is kept only if all 15 trajectory days
AND all 5 continuation days (horizons 1-5) are present. Windows with any NaN in
that 20-day span are dropped, so every neighbor can answer any horizon 1-5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_loader import TARGET_COLUMN
from model_interface import BaseModel, FitContext

WINDOW = 15          # length of the tmean trajectory a window summarises
RECENT = 5           # most-recent days compared day by day
MAX_HORIZON = 5      # continuations stored per window (days after window end)
SEASON_DAYS = 15     # candidates must end within this many day-of-year of query
K = 10               # number of neighbors averaged; fixed, no tuning in v1


def _signature(window: np.ndarray) -> np.ndarray:
    """Compact signature of a tmean window (oldest..newest).

    Returns the last RECENT daily values followed by the mean of the days
    before them. A short query (only the recent lags available) still yields a
    valid signature as long as it has at least RECENT days plus one older day.
    """
    recent = window[-RECENT:]
    older = window[:-RECENT]
    older_mean = float(np.mean(older)) if older.size else float(recent[0])
    return np.concatenate([recent, [older_mean]])


def _doy_distance(a: np.ndarray, b: int) -> np.ndarray:
    """Circular day-of-year distance (0..182) between array a and scalar b."""
    d = np.abs(a - b)
    return np.minimum(d, 365 - d)


# Across-fold window-bank cache, keyed by the frozen set of airports. The
# harness refits per leave-one-year-out fold; building the bank once and masking
# the held-out year per fold avoids ~37 full rebuilds per subset on the NEW
# metric. Cleared via ``clear_bank_cache`` (e.g. between unrelated runs/tests).
_BANK_CACHE: dict[frozenset, dict] = {}


def clear_bank_cache() -> None:
    """Drop the cached window banks (used by tests and between runs)."""
    _BANK_CACHE.clear()


def _build_bank(train: pd.DataFrame) -> dict:
    """Extract every gap-free 20-day window from the panel, once.

    Returns a dict of parallel numpy arrays plus the set of years covered. Each
    window records its signature, its 5-day continuation, its end day-of-year,
    its end YEAR, and the year of the LAST continuation day (``span_end_year``),
    so a fold can drop any window that touches a held-out year without a rebuild.
    """
    signatures, continuations = [], []
    end_doy, end_year, span_end_year = [], [], []
    span = WINDOW + MAX_HORIZON
    for _, g in train.groupby("airport", sort=False):
        g = g.sort_values("date")
        tmean = g[TARGET_COLUMN].to_numpy(dtype=float)
        dates = g["date"].to_numpy()
        idx = pd.DatetimeIndex(g["date"])
        doy = idx.day_of_year.to_numpy()
        year = idx.year.to_numpy()
        if len(tmean) < span:
            continue
        consecutive = np.diff(dates).astype("timedelta64[D]").astype(int) == 1
        for start in range(len(tmean) - span + 1):
            block = tmean[start : start + span]
            if np.isnan(block).any():
                continue
            if not consecutive[start : start + span - 1].all():
                continue
            signatures.append(_signature(block[:WINDOW]))
            continuations.append(block[WINDOW:])
            end_doy.append(doy[start + WINDOW - 1])
            end_year.append(year[start + WINDOW - 1])
            span_end_year.append(year[start + span - 1])
    return {
        "signatures": (
            np.asarray(signatures, dtype=float)
            if signatures
            else np.empty((0, RECENT + 1))
        ),
        "continuations": (
            np.asarray(continuations, dtype=float)
            if continuations
            else np.empty((0, MAX_HORIZON))
        ),
        "end_doy": np.asarray(end_doy, dtype=int),
        "end_year": np.asarray(end_year, dtype=int),
        "span_end_year": np.asarray(span_end_year, dtype=int),
        "global_mean": float(np.nanmean(train[TARGET_COLUMN].to_numpy(dtype=float))),
        "years": set(train["date"].dt.year.unique()),
    }


def _merge_banks(a: dict, b: dict) -> dict:
    """Union two banks, adding only b's windows from years a does not cover.

    Windows are deduplicated by end year: a window belongs to exactly one year
    (its end year), so taking a's windows plus b's windows whose end year is new
    reconstructs the full-panel bank without double-counting shared years.
    """
    new_years = b["years"] - a["years"]
    if not new_years:
        return a
    add = np.isin(b["end_year"], list(new_years))
    merged = {
        "signatures": np.vstack([a["signatures"], b["signatures"][add]]),
        "continuations": np.vstack([a["continuations"], b["continuations"][add]]),
        "end_doy": np.concatenate([a["end_doy"], b["end_doy"][add]]),
        "end_year": np.concatenate([a["end_year"], b["end_year"][add]]),
        "span_end_year": np.concatenate(
            [a["span_end_year"], b["span_end_year"][add]]
        ),
        "global_mean": a["global_mean"],
        "years": a["years"] | b["years"],
    }
    return merged


def _climatology(train: pd.DataFrame) -> dict[tuple[str, int], float]:
    """Per-airport, per-day-of-year mean tmean (the seasonal normal).

    Built only from the panel the fold is allowed to see, so it carries no
    future information. Used by the anomalies variant to center windows.
    """
    t = train[["airport", "date", TARGET_COLUMN]].dropna(subset=[TARGET_COLUMN]).copy()
    t["doy"] = t["date"].dt.day_of_year
    return t.groupby(["airport", "doy"])[TARGET_COLUMN].mean().to_dict()


class NearestNeighbors(BaseModel):
    """Analog forecaster: average the continuations of the K nearest windows.

    Two modes, set at construction:
      * anomalies=False (default): match and average on RAW tmean.
      * anomalies=True: subtract each airport's seasonal normal (per day-of-year)
        before building window signatures and continuations, average the K
        neighbors' ANOMALY continuations, then add the TARGET airport's own
        normal back for the forecast date. Uninformative neighbors average
        toward zero anomaly, so the forecast falls back to climatology instead
        of drifting -- the long-lead overshoot the raw model showed at days
        19-20.
    """

    def __init__(self, anomalies: bool = False) -> None:
        self.anomalies = anomalies
        self.name = "nearest_neighbors_anom" if anomalies else "nearest_neighbors"

    def fit(self, train: pd.DataFrame, context: FitContext) -> None:
        """Build the candidate window bank from the (already-masked) panel.

        For each airport we take every contiguous, gap-free 20-day stretch
        (15 trajectory days + 5 continuation days) with no missing tmean,
        storing the window SIGNATURE, the 5 continuation values, the window-end
        day-of-year, and the window-end YEAR (used only to drop the held-out
        year when the bank is served from the across-fold cache -- see below).

        Across-fold caching
        --------------------
        The harness refits the model once per leave-one-year-out fold, but the
        candidate windows barely change between folds: a fold simply removes
        the held-out year. Rebuilding the whole bank every fold is the dominant
        cost of the slow NEW metric (~37 folds per subset). So we build the bank
        ONCE per airport set, keyed by the frozen set of airports, and each fold
        just masks out the windows whose continuation touches the held-out year.
        A built-once bank keyed on the airport set is reused across every fold
        that shares those airports; a fold that legitimately contains a year the
        cache does not (e.g. the final all-years fit) rebuilds and recaches.
        """
        held = context.extra.get("held_out_year")
        train_years = set(train["date"].dt.year.unique())

        # Anomaly mode: center tmean on each airport's seasonal normal before
        # building the bank. Climatology is fit per fold (no future leakage) and
        # kept for predict, where the target airport's normal is added back.
        self._clim = _climatology(train) if self.anomalies else None
        if self.anomalies:
            train = train.copy()
            doy = train["date"].dt.day_of_year.to_numpy()
            aps = train["airport"].to_numpy()
            norm = np.array(
                [self._clim.get((a, d), np.nan) for a, d in zip(aps, doy)]
            )
            # NaN tmean (or a day-of-year with no normal) yields NaN here; such
            # windows are dropped downstream exactly like any other missing day.
            with np.errstate(invalid="ignore"):
                train[TARGET_COLUMN] = (
                    train[TARGET_COLUMN].to_numpy(dtype=float) - norm
                )

        # Cache is keyed by airport set AND mode, so raw and anomaly banks (which
        # store different values) never collide.
        airports_key = (frozenset(train["airport"].unique()), self.anomalies)
        cache = _BANK_CACHE.get(airports_key)

        # Each LOYO fold's `train` already excludes its own held-out year, so no
        # single fold sees the full panel. We therefore ACCUMULATE: the first
        # time we meet an airport set we build its bank and record the years it
        # covered; if a later fold contributes a year the cache is missing (the
        # previous fold's held-out year), we rebuild on the richer panel and
        # merge the covered-year set. After the second distinct fold the cache
        # holds every year, and all remaining folds are pure cache + mask.
        if cache is not None and train_years.issubset(cache["years"]):
            bank = cache
        else:
            bank = _build_bank(train)
            if cache is not None:
                bank = _merge_banks(cache, bank)
            _BANK_CACHE[airports_key] = bank

        # Mask the held-out year. A neighbor's continuation spans the 5 days
        # AFTER its window end, so a window ending in late December of year
        # held-1 would leak its continuation into the held-out year. Drop any
        # window whose end year OR whose continuation end year equals held.
        # Also handles the R-style multi-year exclusion via exclude_years.
        exclude = set()
        if held is not None:
            exclude.add(held)
        for y in context.extra.get("exclude_years", ()):
            exclude.add(y)

        if exclude:
            keep = np.ones(bank["signatures"].shape[0], dtype=bool)
            for y in exclude:
                keep &= (bank["end_year"] != y) & (bank["span_end_year"] != y)
        else:
            keep = np.ones(bank["signatures"].shape[0], dtype=bool)

        self._signatures = bank["signatures"][keep]
        self._continuations = bank["continuations"][keep]
        self._end_doy = bank["end_doy"][keep]

        # Per-day-of-year candidate index for the surviving windows.
        self._band_index: dict[int, np.ndarray] = {}
        if self._end_doy.size:
            for doy in range(1, 367):
                in_band = _doy_distance(self._end_doy, doy) <= SEASON_DAYS
                self._band_index[doy] = np.flatnonzero(in_band)

        # Per-airport tmean series for building query windows at predict time.
        self._series = {
            ap: g.sort_values("date").set_index("date")[TARGET_COLUMN]
            for ap, g in train.groupby("airport", sort=False)
        }
        self._global_mean = bank["global_mean"]

    def _query_matrix(self, tasks: pd.DataFrame) -> np.ndarray:
        """Build one query trajectory per task (rows = tasks, newest value last).

        Two information sources, both strictly at/before origin_date; a whole
        batch is one metric, so the source is uniform within a call:
          * OLD metric: the task rows carry ``temp_lag1..10`` = tmean at origin,
            origin-1, ..., origin-9. The harness drops the whole held-out year
            from the fit panel, so these lag columns are the only
            origin-anchored history available; they give a 10-day trajectory.
          * NEW metric: no lag columns, but the fit panel contains days 1-15 of
            the month, so we read the full 15-day trajectory from the series.
        Rows that cannot be built (missing data) come back as all-NaN and fall
        back to the global mean in ``predict``.
        """
        if "temp_lag1" in tasks.columns:
            lag_cols = [f"temp_lag{k}" for k in range(1, 11)]
            # lag1 is origin (newest); reverse columns so newest is last.
            return tasks[lag_cols[::-1]].to_numpy(dtype=float)

        rows = []
        for _, r in tasks.iterrows():
            s = self._series.get(r["airport"])
            if s is None:
                rows.append(np.full(WINDOW, np.nan))
                continue
            dates = pd.date_range(
                end=pd.Timestamp(r["origin_date"]), periods=WINDOW, freq="D"
            )
            rows.append(s.reindex(dates).to_numpy(dtype=float))
        return np.asarray(rows, dtype=float)

    def _target_normal(self, tasks: pd.DataFrame) -> np.ndarray:
        """Seasonal normal for each task's TARGET airport/date (anomaly mode).

        A fallback to the airport's annual mean, then the global raw mean,
        covers day-of-year gaps so a prediction is always finite.
        """
        tgt_doy = pd.DatetimeIndex(tasks["target_date"]).day_of_year.to_numpy()
        aps = tasks["airport"].to_numpy()
        out = np.array(
            [self._clim.get((a, int(d)), np.nan) for a, d in zip(aps, tgt_doy)]
        )
        if np.isnan(out).any():
            ser = pd.Series(self._clim)
            ap_mean = ser.groupby(level=0).mean().to_dict()
            glob = float(np.nanmean(list(self._clim.values())))
            for i, a in enumerate(aps):
                if np.isnan(out[i]):
                    out[i] = ap_mean.get(a, glob)
        return out

    def predict(self, tasks: pd.DataFrame, context: FitContext) -> np.ndarray:
        n = len(tasks)
        # In anomaly mode the fallback is each task's own seasonal normal (a
        # zero-anomaly forecast == climatology); in raw mode it is the global
        # mean. Compute the baseline first so empty/invalid rows fall back to it.
        if self.anomalies:
            baseline = self._target_normal(tasks)
        else:
            baseline = np.full(n, self._global_mean)

        if self._signatures.shape[0] == 0:
            return baseline

        queries = self._query_matrix(tasks)                       # (n, L)
        valid = ~np.isnan(queries).any(axis=1)
        recent = queries[:, -RECENT:]
        older = queries[:, :-RECENT]
        older_mean = (
            np.nanmean(older, axis=1) if older.shape[1] else recent[:, 0]
        )
        query_sigs = np.column_stack([recent, older_mean])        # (n, RECENT+1)

        origin_doy = pd.DatetimeIndex(tasks["origin_date"]).day_of_year.to_numpy()
        horizon = tasks["horizon"].to_numpy(dtype=int)

        preds = baseline.copy()
        for i in range(n):
            if not valid[i]:
                continue
            # Candidate indices precomputed per day-of-year keep this a cheap
            # lookup instead of a full-bank seasonal scan per task.
            cand_idx = self._band_index.get(int(origin_doy[i]))
            if cand_idx is None or cand_idx.size == 0:
                continue
            dist = np.sum((self._signatures[cand_idx] - query_sigs[i]) ** 2, axis=1)
            k = min(K, dist.size)
            nearest = cand_idx[np.argpartition(dist, k - 1)[:k]]
            neighbor_mean = float(
                np.mean(self._continuations[nearest, horizon[i] - 1])
            )
            # Raw mode: neighbor mean IS the forecast. Anomaly mode: neighbor
            # mean is an anomaly; add the target airport's own normal back.
            preds[i] = neighbor_mean + (baseline[i] if self.anomalies else 0.0)
        return preds


# ---------------------------------------------------------------------------
# Runnable entry points.
#   default            : FAST OLD metric (both variants), target-15 + random-15.
#   --new              : add the NEW-metric quartiles, OFFSET=0 only (fast
#                        iteration path; full offsets are slow).
#   --rstyle           : R-style per-lead MSE (2013-2014 holdout, origins on the
#                        15th, days 16-20) -- directly comparable to the R
#                        LASSO/forward-selection tables. Writes a CSV under
#                        outputs/nearest_neighbors/.
# Both the raw and anomalies variants are scored so the comparison is visible.
# ---------------------------------------------------------------------------
VARIANTS = (("raw", False), ("anomalies", True))


def run(run_new: bool = False) -> None:
    from data_loader import load_weather
    from harness import evaluate, make_airport_subsets

    df = load_weather()
    subsets = dict(make_airport_subsets(df, seeds=(0,)))
    for tag, anom in VARIANTS:
        clear_bank_cache()
        print(f"\n########## variant: {tag} ##########")
        result = evaluate(
            NearestNeighbors(anomalies=anom),
            df,
            subsets=subsets,
            run_old=True,
            run_new=run_new,
            new_offsets=(0,),  # fast iteration path; full offsets are slow.
        )
        print(result.summary())


def run_rstyle() -> None:
    """R-style per-lead scoring for both variants; prints and saves a CSV."""
    import os

    from data_loader import load_weather
    from harness import evaluate_r_style, make_airport_subsets

    df = load_weather()
    subsets = dict(make_airport_subsets(df, seeds=(0,)))
    rows = []
    for tag, anom in VARIANTS:
        for label, aps in subsets.items():
            clear_bank_cache()
            r = evaluate_r_style(NearestNeighbors(anomalies=anom), df, label, aps)
            print(f"\n[{tag}] {label} (test {r.test_years}):")
            for h in sorted(r.per_lead_mse):
                print(f"  h{h} (day {15 + h}): MSE={r.per_lead_mse[h]:.2f}")
            print(f"  overall: {r.overall_mse:.2f}")
            for h, mse in sorted(r.per_lead_mse.items()):
                rows.append(
                    {
                        "variant": tag,
                        "airport_set": label,
                        "lead": h,
                        "forecast_day": 15 + h,
                        "mse": mse,
                    }
                )
            rows.append(
                {
                    "variant": tag,
                    "airport_set": label,
                    "lead": "all",
                    "forecast_day": "all",
                    "mse": r.overall_mse,
                }
            )
    out_dir = os.path.join("..", "..", "outputs", "nearest_neighbors")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "rstyle_per_lead_mse.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nSaved R-style comparison to {out_path}")


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    if "--rstyle" in args:
        run_rstyle()
    else:
        run(run_new="--new" in args)
