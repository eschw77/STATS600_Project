"""The model interface contract that every forecasting model must implement.

ONE interface serves both evaluation metrics and all four planned model
families (nearest-neighbors, lasso with interaction terms, wind/front
interpolation, shrinkage). The harness never inspects a model's internals; it
only calls the methods below.

Contract
--------
A model is any object with these two methods:

    fit(train: pd.DataFrame, context: FitContext) -> None
        Learn from the training panel. ``train`` is a slice of the raw
        ``weather_cleaned`` panel (all 32 columns) containing ONLY rows the
        model is allowed to see for this fold. The harness guarantees that
        ``train`` contains no future information relative to the forecasts it
        will subsequently be asked for (leave-one-year-out for the OLD metric;
        days 1-15 of the month for the NEW metric). ``context`` tells the model
        which metric/fold/airport-set it is being fit for, so a model can adapt
        its features or tuning per subset -- and so the harness can detect when
        it does (see robustness, below).

    predict(tasks: pd.DataFrame, context: FitContext) -> np.ndarray
        Return one tmean prediction per row of ``tasks`` (same order). Each
        task row describes a single forecast to make:
            airport      - airport code
            origin_date  - last date whose information may be used
            target_date  - date whose tmean is being predicted
            horizon      - target_date - origin_date, in days (OLD metric: 1..5)
        A model MUST NOT use any panel information dated after ``origin_date``
        for that task. The harness enforces the split at the data level, but
        the model is also contractually bound by origin_date.

Convenience base class
----------------------
``BaseModel`` gives default no-op ``fit`` and a ``selected_features`` /
``tuning_signature`` pair used by the robustness check. Subclasses that do
feature selection or tuning should override ``selected_features`` and/or
``tuning_signature`` to return something that reflects their choices; the
harness compares these across the target-15 and random-15 subsets and flags
any difference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd


@dataclass
class FitContext:
    """Describes the fold/subset a model is being fit or asked to predict for.

    metric       : "old" or "new".
    airport_set  : label of the airport subset, e.g. "target15" or "random15_seed0".
    airports     : the actual airport codes in this subset.
    fold         : human-readable fold id (e.g. held-out year, or year+offset).
    extra        : free-form dict for metric-specific detail.
    """

    metric: str
    airport_set: str
    airports: tuple[str, ...]
    fold: str
    extra: dict = field(default_factory=dict)


@runtime_checkable
class ForecastModel(Protocol):
    """Structural type for any model the harness can score."""

    def fit(self, train: pd.DataFrame, context: FitContext) -> None: ...

    def predict(self, tasks: pd.DataFrame, context: FitContext) -> np.ndarray: ...


class BaseModel:
    """Optional convenience base implementing the robustness hooks.

    Models need not inherit from this (the harness uses the structural
    ``ForecastModel`` protocol), but inheriting gives sensible defaults for the
    two robustness hooks.
    """

    #: Short name used in result tables.
    name: str = "base"

    def fit(self, train: pd.DataFrame, context: FitContext) -> None:
        """Default: learn nothing."""

    def predict(self, tasks: pd.DataFrame, context: FitContext) -> np.ndarray:
        raise NotImplementedError

    def selected_features(self, context: FitContext) -> tuple[str, ...]:
        """Feature NAMES this model would use for the given context.

        Return an empty tuple if the model does no feature selection. The
        harness flags a model whose selected features differ between the
        target-15 and a random-15 subset.
        """
        return ()

    def tuning_signature(self, context: FitContext) -> tuple:
        """A hashable summary of tuned hyperparameters for the given context.

        Return an empty tuple if the model has no tuning. The harness flags a
        model whose tuning signature differs between the target-15 and a
        random-15 subset.
        """
        return ()
