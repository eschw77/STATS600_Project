"""N_HARMONICS sweep for the LASSO temperature forecaster (local, R-style).

Sweeps the module-level ``lasso_model.N_HARMONICS`` over {1, 2, 3, 4} and, for
each count, scores BOTH model variants (per_airport, widened) for all three
targets (tmax, tmean, tmin) with the FAST R-style path
(``harness.evaluate_r_style`` on the target15 subset: single 2013-2014 holdout,
origins on the 15th, forecasting days 16-20, per-lead MSE).

The harmonic count is a module-level constant read dynamically by
``lasso_model.harmonics()`` (via ``range(1, N_HARMONICS + 1)``) and by the fit
cache key (``_fold_signature`` stores ``n_harmonics`` and ``_cache_path`` embeds
``h{N_HARMONICS}`` in the filename), so each setting lands in a DISTINCT cache
entry. We rebind the constant per sweep iteration WITHOUT touching the committed
default: the original value is restored when the sweep finishes. ``HARM_COLS``
(only referenced in a docstring, not the compute path) is rebound too so no
derived module state is left inconsistent within an iteration.

Writes ``outputs/lasso_pooled/harmonics_sweep.csv`` and prints a summary table
of overall R-style MSE vs n_harmonics per (target, model), minimum highlighted.
"""

from __future__ import annotations

import warnings

import pandas as pd

import lasso_model
from data_loader import TARGET_AIRPORTS
from harness import evaluate_r_style

HARMONIC_COUNTS = (1, 2, 3, 4)


def _set_n_harmonics(n: int) -> None:
    """Rebind the module-level harmonic count and its derived HARM_COLS.

    ``harmonics()`` reads ``lasso_model.N_HARMONICS`` at call time, so this is
    enough for feature construction, the seasonal design width, and the fit
    cache key to all use ``n`` consistently within the iteration.
    """
    lasso_model.N_HARMONICS = n
    lasso_model.HARM_COLS = [
        f"{trig}{k}" for k in range(1, n + 1) for trig in ("sin", "cos")
    ]


def run_sweep() -> pd.DataFrame:
    airports = tuple(TARGET_AIRPORTS)
    df = lasso_model._base_panel()
    rows: list[dict] = []
    cache_names: dict[tuple, str] = {}

    original = lasso_model.N_HARMONICS
    try:
        for n in HARMONIC_COUNTS:
            _set_n_harmonics(n)
            for target in lasso_model.TARGETS:
                for tag, cls in lasso_model.VARIANTS:
                    model = cls(target=target)
                    r = evaluate_r_style(model, df, "target15", airports)
                    # Record the fold's cache filename so we can verify the four
                    # harmonic settings used DISTINCT cache entries.
                    sig = model._fold_signature(
                        tuple(sorted(airports)), {2013, 2014}
                    )
                    cache_names[(n, target, tag)] = model._cache_path(sig).name
                    print(
                        f"[n_harmonics={n}][{target}][{tag}] target15 "
                        f"(test {r.test_years}): overall MSE={r.overall_mse:.2f}"
                    )
                    for h in sorted(r.per_lead_mse):
                        rows.append(
                            {
                                "n_harmonics": n,
                                "target": target,
                                "model": tag,
                                "airport_set": "target15",
                                "lead": h,
                                "forecast_day": 15 + h,
                                "mse": r.per_lead_mse[h],
                            }
                        )
                    rows.append(
                        {
                            "n_harmonics": n,
                            "target": target,
                            "model": tag,
                            "airport_set": "target15",
                            "lead": "all",
                            "forecast_day": "all",
                            "mse": r.overall_mse,
                        }
                    )
    finally:
        _set_n_harmonics(original)

    out = pd.DataFrame(rows)
    out_path = lasso_model.LASSO_POOLED_DIR / "harmonics_sweep.csv"
    lasso_model.LASSO_POOLED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"\nSaved harmonics sweep to {out_path}")

    _print_summary(out)
    _verify_distinct_cache(cache_names)
    return out


def _print_summary(out: pd.DataFrame) -> None:
    """Print overall R-style MSE vs n_harmonics per (target, model), min marked."""
    overall = out[out["lead"] == "all"].copy()
    print("\n=== Overall R-style MSE vs n_harmonics (target15; min = *) ===")
    header = "  target  model        " + "".join(
        f"  n={n:<8}" for n in HARMONIC_COUNTS
    ) + "  argmin"
    print(header)
    for target in lasso_model.TARGETS:
        for tag, _ in lasso_model.VARIANTS:
            sub = overall[(overall["target"] == target) & (overall["model"] == tag)]
            by_n = {int(r.n_harmonics): float(r.mse) for r in sub.itertuples()}
            best_n = min(by_n, key=by_n.get)
            cells = []
            for n in HARMONIC_COUNTS:
                v = by_n.get(n, float("nan"))
                mark = "*" if n == best_n else " "
                cells.append(f"  {v:8.2f}{mark}")
            print(f"  {target:<7} {tag:<12}" + "".join(cells) + f"   n={best_n}")


def _verify_distinct_cache(cache_names: dict[tuple, str]) -> None:
    """Confirm the four harmonic settings mapped to distinct cache entries.

    For a fixed (target, model) the only thing varying is the harmonic count, so
    the four fold-cache filenames must all differ (a k=2 fit must never be loaded
    for a k=3 run). Report per (target, model) and overall.
    """
    print("\n=== Cache-key isolation check (distinct entries per harmonic count) ===")
    all_ok = True
    for target in lasso_model.TARGETS:
        for tag, _ in lasso_model.VARIANTS:
            names = [cache_names[(n, target, tag)] for n in HARMONIC_COUNTS]
            ok = len(set(names)) == len(names)
            all_ok = all_ok and ok
            status = "OK (distinct)" if ok else "COLLISION"
            print(f"  {target:<7} {tag:<12}: {status}")
            for n, nm in zip(HARMONIC_COUNTS, names):
                print(f"      n={n}: {nm}")
    print(f"\n  overall: {'all distinct, no collisions' if all_ok else 'COLLISION DETECTED'}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="Objective did not converge")
    run_sweep()
