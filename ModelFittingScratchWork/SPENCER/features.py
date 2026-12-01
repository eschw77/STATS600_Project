"""Forecast-example construction, matching the R convention exactly.

The OLD metric must be backwards-compatible with the existing R pipeline. The
authoritative definition of a forecast example lives in
``ModelFittingScratchWork/BEN/forward_selection_helpers.R`` (``make_forward_examples``). This
module reproduces that construction in pandas so Python models score on the
same examples and obey the same no-future-leakage rule.

R convention (per airport, for horizon h in 1..5), from make_forward_examples:
  - target_date = date, origin_date = date - h, tmean = airport_data$tmean
  - for k in 1..10, offset = h + k - 1:
        temp_lag{k}            = tmean    lagged by `offset` days
        humidity_lag{k}        = hum_mean/100 lagged by `offset` days
        dew_lag{k}             = dew_mean lagged by `offset` days
        temp_x_humidity_lag{k} = temp_lag{k} * humidity_lag{k}
    (lag by `offset` means the value from `offset` days before target_date,
     i.e. from `origin_date - (k - 1)`; all inputs are at or before the
     forecast origin, so no future information leaks in.)
  - annual_sin = sin(2*pi*days/365.25), annual_cos = cos(...),
    where days = target_date - 2005-01-01 (in days).

The per-airport series must be daily, ordered, and gap-free (the R code
asserts strictly consecutive dates); we assert the same.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("2005-01-01")

# Candidate feature families, matching the R `forward_*_candidates` vectors.
BASE_CANDIDATES = (
    [f"temp_lag{k}" for k in range(1, 11)]
    + [f"humidity_lag{k}" for k in range(1, 11)]
    + [f"temp_x_humidity_lag{k}" for k in range(1, 11)]
)
ALL_CANDIDATES = (
    BASE_CANDIDATES
    + [f"dew_lag{k}" for k in range(1, 11)]
    + ["annual_sin", "annual_cos"]
)


def _lag_daily(x: np.ndarray, k: int) -> np.ndarray:
    """Shift a contiguous daily series down by k (NaN-filled at the top).

    Mirrors the R ``lag_daily`` helper: ``c(rep(NA, k), head(x, -k))``.
    """
    out = np.empty_like(x, dtype=float)
    out[:k] = np.nan
    if k < len(x):
        out[k:] = x[:-k]
    return out


def make_forward_examples(airport_data: pd.DataFrame, h: int) -> pd.DataFrame:
    """Build horizon-h forecast examples for one airport.

    ``airport_data`` must contain ``date, tmean, hum_mean, dew_mean`` for a
    single airport. It is sorted by date here; the series must be daily and
    gap-free (asserted, matching the R code's stopifnot).

    Returns a DataFrame with columns: target_date, origin_date, tmean, the
    lag/interaction features, and annual_sin/annual_cos.
    """
    if h not in range(1, 6):
        raise ValueError(f"h must be in 1..5, got {h}")
    d = airport_data.sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(d["date"]).to_numpy()
    if len(d) <= 14:
        raise ValueError("need more than 14 rows per airport")
    if pd.Series(dates).duplicated().any():
        raise ValueError("duplicate dates in airport series")
    diffs = np.diff(dates).astype("timedelta64[D]").astype(int)
    if not np.all(diffs == 1):
        raise ValueError("airport series is not strictly daily/consecutive")

    tmean = d["tmean"].to_numpy(dtype=float)
    # NaNs in hum_mean/dew_mean are expected (cleaned panel still has gaps);
    # the resulting NaN features are dropped later as incomplete cases, so
    # silence the benign divide/multiply-with-NaN warnings.
    with np.errstate(invalid="ignore", divide="ignore"):
        hum = d["hum_mean"].to_numpy(dtype=float) / 100.0
    dew = d["dew_mean"].to_numpy(dtype=float)

    target_date = pd.to_datetime(d["date"])
    out = pd.DataFrame(
        {
            "target_date": target_date,
            "origin_date": target_date - pd.Timedelta(days=h),
            "tmean": tmean,
        }
    )
    for k in range(1, 11):
        offset = h + k - 1
        tl = _lag_daily(tmean, offset)
        hl = _lag_daily(hum, offset)
        dl = _lag_daily(dew, offset)
        out[f"temp_lag{k}"] = tl
        out[f"humidity_lag{k}"] = hl
        out[f"dew_lag{k}"] = dl
        with np.errstate(invalid="ignore"):
            out[f"temp_x_humidity_lag{k}"] = tl * hl

    days = (target_date - EPOCH).dt.days.to_numpy(dtype=float)
    out["annual_sin"] = np.sin(2 * np.pi * days / 365.25)
    out["annual_cos"] = np.cos(2 * np.pi * days / 365.25)
    return out
