"""Data loader for the weather-temperature-forecasting project (Python side).

This module reads the cleaned R panel ``weather_cleaned`` from
``data/weather_clean.rda`` into a pandas DataFrame via pyreadr, and exposes
helpers to read the *names* of features selected by the existing R models
(lasso and forward selection). It is read-only with respect to everything
outside ``ModelFittingScratchWork/SPENCER/``.

The forecast target is ``tmean``. The panel is daily, 98 airports,
2005-01-01 to 2014-12-31, 357896 rows x 32 columns.
"""

from __future__ import annotations

import functools
from pathlib import Path

import pandas as pd
import pyreadr

# ---------------------------------------------------------------------------
# Paths. Resolved relative to this file so the module works regardless of the
# caller's working directory. ModelFittingScratchWork/SPENCER/ -> project root is two up.
# ---------------------------------------------------------------------------
SPENCER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SPENCER_DIR.parent.parent

WEATHER_RDA = PROJECT_ROOT / "data" / "weather_clean.rda"
LASSO_WEIGHTS_CSV = PROJECT_ROOT / "outputs" / "lasso_model" / "final_weights.csv"
FORWARD_COEFFS_CSV = (
    PROJECT_ROOT / "outputs" / "all_airports_forward_selection" / "coefficients.csv"
)
FORWARD_FORMULAS_CSV = (
    PROJECT_ROOT / "outputs" / "all_airports_forward_selection" / "model_formulas.csv"
)

# Established project facts, used by the round-trip check.
EXPECTED_ROWS = 357896
EXPECTED_N_AIRPORTS = 98
EXPECTED_DATE_MIN = pd.Timestamp("2005-01-01")
EXPECTED_DATE_MAX = pd.Timestamp("2014-12-31")
EXPECTED_COLUMNS = [
    "date", "airport", "lat", "lon", "tmax", "tmean", "tmin",
    "dew_max", "dew_mean", "dew_min", "hum_max", "hum_mean", "hum_min",
    "slp_max", "slp_mean", "slp_min", "vis_max", "vis_mean", "vis_min",
    "wind_max", "wind_mean", "gust_max", "precip", "cloud", "wind_dir",
    "precip_trace", "fog", "rain", "snow", "thunderstorm", "hail", "tornado",
]

# The 15 "target" airports the project cares about most.
TARGET_AIRPORTS = [
    "ABQ", "ATL", "BOS", "DEN", "DFW", "DLH", "DTW", "EYW",
    "IAD", "LAN", "LAX", "SEA", "SFO", "SLC", "TVC",
]

TARGET_COLUMN = "tmean"


@functools.lru_cache(maxsize=1)
def load_weather(rda_path: str | Path | None = None) -> pd.DataFrame:
    """Load the ``weather_cleaned`` panel into a pandas DataFrame.

    ``date`` is parsed to datetime64; ``airport`` is left as a string column.
    The result is cached so repeated calls in a single process are cheap.
    The returned frame is a copy-safe view; callers should not mutate it in
    place if they rely on the cache.
    """
    path = Path(rda_path) if rda_path is not None else WEATHER_RDA
    if not path.exists():
        raise FileNotFoundError(f"Weather .rda not found at {path}")
    result = pyreadr.read_r(str(path))
    if "weather_cleaned" not in result:
        raise KeyError(
            f"'weather_cleaned' object not found in {path}; "
            f"available objects: {list(result.keys())}"
        )
    df = result["weather_cleaned"].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["airport"] = df["airport"].astype(str)
    return df


def check_roundtrip(df: pd.DataFrame | None = None) -> dict:
    """Verify the loaded panel matches the established project facts.

    Raises ``AssertionError`` loudly on any mismatch. Returns a dict summary
    on success so callers (and the Makefile target) can print it.
    """
    if df is None:
        df = load_weather()

    problems = []
    if df.shape[0] != EXPECTED_ROWS:
        problems.append(f"row count {df.shape[0]} != {EXPECTED_ROWS}")

    cols = list(df.columns)
    if cols != EXPECTED_COLUMNS:
        missing = set(EXPECTED_COLUMNS) - set(cols)
        extra = set(cols) - set(EXPECTED_COLUMNS)
        problems.append(
            f"columns mismatch (missing={sorted(missing)}, extra={sorted(extra)}, "
            f"order_ok={cols == EXPECTED_COLUMNS})"
        )

    n_airports = df["airport"].nunique()
    if n_airports != EXPECTED_N_AIRPORTS:
        problems.append(f"airport count {n_airports} != {EXPECTED_N_AIRPORTS}")

    dmin, dmax = df["date"].min(), df["date"].max()
    if dmin != EXPECTED_DATE_MIN:
        problems.append(f"date min {dmin} != {EXPECTED_DATE_MIN}")
    if dmax != EXPECTED_DATE_MAX:
        problems.append(f"date max {dmax} != {EXPECTED_DATE_MAX}")

    if problems:
        raise AssertionError("Round-trip check FAILED: " + "; ".join(problems))

    return {
        "rows": df.shape[0],
        "columns": len(cols),
        "airports": n_airports,
        "date_min": str(dmin.date()),
        "date_max": str(dmax.date()),
        "tmean_na": int(df[TARGET_COLUMN].isna().sum()),
    }


# ---------------------------------------------------------------------------
# Selected-feature NAME readers. These read the R model outputs read-only and
# return feature/term names only (no re-running of R).
# ---------------------------------------------------------------------------
def lasso_selected_terms(
    csv_path: str | Path | None = None,
    *,
    airport: str | None = None,
    target: str | None = None,
    h: int | None = None,
    drop_intercept: bool = True,
) -> list[str]:
    """Return the unique term NAMES selected by the R lasso model.

    The lasso output (``final_weights.csv``) has columns including
    ``dataset, airport, target, h, rule, lambda, term, estimate``. Optional
    filters narrow to a specific airport/target/horizon. Intercept-like terms
    (``(Intercept)`` and its ``.sNN`` variants) are dropped by default.
    """
    path = Path(csv_path) if csv_path is not None else LASSO_WEIGHTS_CSV
    df = pd.read_csv(path)
    if airport is not None:
        df = df[df["airport"] == airport]
    if target is not None:
        df = df[df["target"] == target]
    if h is not None:
        df = df[df["h"] == h]
    terms = df["term"].astype(str)
    if drop_intercept:
        terms = terms[~terms.str.startswith("(Intercept)")]
    # Preserve first-seen order while de-duplicating.
    return list(dict.fromkeys(terms.tolist()))


def forward_selected_terms(
    csv_path: str | Path | None = None,
    *,
    airport: str | None = None,
    model_id: str | None = None,
    drop_intercept: bool = True,
) -> list[str]:
    """Return the unique term NAMES from the R forward-selection coefficients.

    Reads ``coefficients.csv`` (columns include ``airport, id, horizon,
    variant, term, estimate, ...``). Optional filters narrow to an airport or
    a specific model id (e.g. ``h1_dew_season``).
    """
    path = Path(csv_path) if csv_path is not None else FORWARD_COEFFS_CSV
    df = pd.read_csv(path)
    if airport is not None:
        df = df[df["airport"] == airport]
    if model_id is not None:
        df = df[df["id"] == model_id]
    terms = df["term"].astype(str)
    if drop_intercept:
        terms = terms[terms != "(Intercept)"]
    return list(dict.fromkeys(terms.tolist()))


def forward_formulas(
    csv_path: str | Path | None = None,
    *,
    airport: str | None = None,
) -> pd.DataFrame:
    """Return the forward-selection model formulas table (names/text only).

    Reads ``model_formulas.csv`` with columns ``airport, id, formula, AIC``.
    """
    path = Path(csv_path) if csv_path is not None else FORWARD_FORMULAS_CSV
    df = pd.read_csv(path)
    if airport is not None:
        df = df[df["airport"] == airport]
    return df.reset_index(drop=True)


if __name__ == "__main__":
    summary = check_roundtrip()
    print("Round-trip check PASSED:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
