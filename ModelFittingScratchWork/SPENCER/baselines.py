"""Trivial baseline models used to exercise the harness interface.

These are NOT the project's forecasting models. They exist only to prove the
``ForecastModel`` contract and the harness end to end:

  * ``Persistence``   - predict tmean at the target equals tmean at the origin.
  * ``Climatology``   - predict the day-of-year seasonal mean tmean learned
                        from the training panel (per airport).

Both obey the no-future-leakage rule: they use only information at or before
each task's ``origin_date``. For the OLD metric the forecast examples already
carry ``temp_lag1`` (tmean at the origin) and day-of-year can be derived from
dates; for the NEW metric the models fall back to looking up the origin value
from the training panel they were fit on, which the harness has already masked
to the allowed information set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_loader import TARGET_COLUMN
from model_interface import BaseModel, FitContext


class Persistence(BaseModel):
    """Predict tmean(t+h) = tmean(origin)."""

    name = "persistence"

    def fit(self, train: pd.DataFrame, context: FitContext) -> None:
        # Index the last-known tmean per airport/date for origin lookups.
        self._panel = train[["airport", "date", TARGET_COLUMN]].dropna(
            subset=[TARGET_COLUMN]
        )
        self._by_airport = {
            ap: g.sort_values("date")
            for ap, g in self._panel.groupby("airport", sort=False)
        }
        self._global_mean = float(self._panel[TARGET_COLUMN].mean())

    def _origin_value(self, airport: str, origin_date: pd.Timestamp) -> float:
        g = self._by_airport.get(airport)
        if g is None:
            return self._global_mean
        prior = g[g["date"] <= origin_date]
        if prior.empty:
            return self._global_mean
        return float(prior.iloc[-1][TARGET_COLUMN])

    def predict(self, tasks: pd.DataFrame, context: FitContext) -> np.ndarray:
        # Fast path: OLD-metric examples carry temp_lag1 == tmean at origin.
        if "temp_lag1" in tasks.columns and tasks["temp_lag1"].notna().all():
            return tasks["temp_lag1"].to_numpy(dtype=float)
        return np.array(
            [
                self._origin_value(r["airport"], r["origin_date"])
                for _, r in tasks.iterrows()
            ],
            dtype=float,
        )


class Climatology(BaseModel):
    """Predict the per-airport day-of-year mean tmean from the training panel."""

    name = "climatology"

    def fit(self, train: pd.DataFrame, context: FitContext) -> None:
        t = train[["airport", "date", TARGET_COLUMN]].dropna(subset=[TARGET_COLUMN]).copy()
        t["doy"] = t["date"].dt.dayofyear
        self._clim = (
            t.groupby(["airport", "doy"])[TARGET_COLUMN].mean().to_dict()
        )
        self._airport_mean = t.groupby("airport")[TARGET_COLUMN].mean().to_dict()
        self._global_mean = float(t[TARGET_COLUMN].mean())

    def _clim_value(self, airport: str, target_date: pd.Timestamp) -> float:
        doy = int(target_date.dayofyear)
        val = self._clim.get((airport, doy))
        if val is not None and not np.isnan(val):
            return float(val)
        return float(self._airport_mean.get(airport, self._global_mean))

    def predict(self, tasks: pd.DataFrame, context: FitContext) -> np.ndarray:
        return np.array(
            [
                self._clim_value(r["airport"], r["target_date"])
                for _, r in tasks.iterrows()
            ],
            dtype=float,
        )
