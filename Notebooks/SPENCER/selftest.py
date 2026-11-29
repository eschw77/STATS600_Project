"""Harness self-test: exercise the interface end to end on trivial baselines.

Runs the dual-metric harness on the Persistence and Climatology baselines for
the target-15 airports and one random-15 subset, printing BOTH the OLD metric
(10-year-averaged 1-5 day MSE) and the NEW metric (standard and offset-years
upper-quartile MSE), plus the computed robustness flags.

A tiny ``SubsetSensitiveClimatology`` is also scored to demonstrate the
robustness flag firing: it reports different selected features for the target-15
vs a random subset, so the harness marks it DIFFERS.

Run:  make selftest   (or: python selftest.py)
"""

from __future__ import annotations

import numpy as np

from baselines import Climatology, Persistence
from data_loader import load_weather
from harness import evaluate, make_airport_subsets
from model_interface import FitContext


class SubsetSensitiveClimatology(Climatology):
    """Climatology that *claims* different features per airport set.

    Only used in the self-test to show the robustness flag turning on. Its
    predictions are identical to Climatology; only the reported
    ``selected_features`` differ by subset, which is exactly what the harness
    is designed to catch.
    """

    name = "subset_sensitive_climatology"

    def selected_features(self, context: FitContext) -> tuple[str, ...]:
        if context.airport_set == "target15":
            return ("doy_mean",)
        return ("doy_mean", "airport_mean")  # pretend the random subset tunes differently


def main() -> None:
    df = load_weather()
    # One random subset keeps the self-test fast while still exercising the
    # subset machinery and robustness comparison.
    subsets = make_airport_subsets(df, seeds=(0,))

    for model in (Persistence(), Climatology(), SubsetSensitiveClimatology()):
        result = evaluate(model, df, subsets=subsets)
        print(result.summary())
        print()

    # Explicit assertions so the self-test fails loudly if the harness breaks.
    persistence_result = evaluate(Persistence(), df, subsets=subsets, run_new=False)
    for label, old in persistence_result.old.items():
        assert np.isfinite(old.mean_mse), f"OLD metric non-finite for {label}"
        assert len(old.per_year_mse) == 10, (
            f"expected 10 held-out years for {label}, got {len(old.per_year_mse)}"
        )

    new_only = evaluate(Climatology(), df, subsets=subsets, run_old=False)
    for label, new in new_only.new.items():
        assert np.isfinite(new.upper_quartile_standard), f"UQ(standard) NaN for {label}"
        assert np.isfinite(new.upper_quartile_offset), f"UQ(offset) NaN for {label}"
        # offset folds must be ~4x the standard folds (minus 2005's offsets).
        assert len(new.per_fold_mse_offset) > len(new.per_year_mse_standard), (
            f"offset folds should exceed standard folds for {label}"
        )
    print("Self-test assertions passed.")


if __name__ == "__main__":
    main()
