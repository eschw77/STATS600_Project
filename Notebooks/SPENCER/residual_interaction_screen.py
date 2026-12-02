"""Residual-correlation screen for the `full` LASSO weather model.

Tests how strongly the held-out (leave-one-year-out, LOYO) residuals of the
project's best model -- the ``full`` LASSO from
``Notebooks/EVAN/LassoFullNetworkModel.ipynb`` -- correlate with two families
of cross-airport interaction features built from fold-matched temperature and
pressure departures:

  family1:  dep_tmean[a, o-i]  x  dep_tmean[b, o-j]
  family2:  dep_tmean[a, o-i]  x  dep_slp_mean[b, o-j]

for every ordered pair (a, b) of the 15 target airports and every (i, j) in
{0,1,2}^2. This is a "full screen": all ordered pairs, all lags, pooled over
the 15 residual series, reported pooled over horizons and per horizon h=1..5.

Everything this script reads outside ``Notebooks/SPENCER/`` is read-only:
  - residual forecasts: outputs/lasso_full_network/loyo/<AIRPORT>.csv
  - pooled lambda choice: outputs/lasso_full_network/lambda_choice.csv
  - daily panel: data/weather_clean_collin_none.rda  (object `weather_cleaned`)

The departure (climatology) construction reproduces the R convention from
``Notebooks/EVAN/lasso_departure_helpers.R`` (functions ``harmonics``,
``season_basis``, ``fit_normals``, ``normal_at``, ``departures``;
``n_harmonics = 2``): a 2-harmonic (annual, k=1 and k=2 sine/cosine) ordinary
least-squares fit on day-of-year, fitted per airport/variable on the days
whose year != the held-out year, then departure = raw - normal.

Run:  Notebooks/SPENCER/.venv/bin/python residual_interaction_screen.py
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
from scipy import stats

from data_loader import TARGET_AIRPORTS

# ---------------------------------------------------------------------------
# Paths, resolved relative to this file (Notebooks/SPENCER -> root is two up).
# ---------------------------------------------------------------------------
SPENCER_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SPENCER_DIR.parent.parent

WEATHER_RDA = PROJECT_ROOT / "data" / "weather_clean_collin_none.rda"
LOYO_DIR = PROJECT_ROOT / "outputs" / "lasso_full_network" / "loyo"
LAMBDA_CHOICE_CSV = PROJECT_ROOT / "outputs" / "lasso_full_network" / "lambda_choice.csv"

OUT_DIR = SPENCER_DIR / "outputs" / "residual_interaction_screen"

MODEL = "full"
TARGET = "tmean"
HORIZONS = (1, 2, 3, 4, 5)
LAGS = (0, 1, 2)
N_HARMONICS = 2  # matches lasso_departure_helpers.R

# ---------------------------------------------------------------------------
# Climatology / departures -- the R convention from lasso_departure_helpers.R.
# ---------------------------------------------------------------------------
def season_basis(dates: pd.Series) -> np.ndarray:
    """Harmonic design matrix: [intercept, sin1, cos1, sin2, cos2].

    Matches ``season_basis``/``harmonics`` in lasso_departure_helpers.R:
    ``w = 2*pi*yday(date)/365.25`` and columns sin(k w), cos(k w) for
    k = 1..n_harmonics.
    """
    yday = pd.to_datetime(dates).dt.day_of_year.to_numpy(dtype=float)
    w = 2.0 * np.pi * yday / 365.25
    cols = [np.ones_like(w)]
    for k in range(1, N_HARMONICS + 1):
        cols.append(np.sin(k * w))
        cols.append(np.cos(k * w))
    return np.column_stack(cols)


def fit_normal_coefs(dates: pd.Series, values: np.ndarray, excl_year: int) -> np.ndarray:
    """OLS harmonic coefficients from days whose year != excl_year and value
    is not NaN. Matches ``fit_normals`` (least squares via qr.coef)."""
    years = pd.to_datetime(dates).dt.year.to_numpy()
    basis = season_basis(dates)
    keep = (years != excl_year) & ~np.isnan(values)
    coefs, *_ = np.linalg.lstsq(basis[keep], values[keep], rcond=None)
    return coefs


def departures_for_fold(
    dates: pd.Series, values: np.ndarray, excl_year: int
) -> np.ndarray:
    """raw - normal, where the harmonic normal is fitted excluding excl_year.

    Matches ``departures(d, fit_normals(d, v, excl = excl_year))``.
    """
    coefs = fit_normal_coefs(dates, values, excl_year)
    normal = season_basis(dates) @ coefs
    # NaNs in the raw series are expected (e.g. EYW is sometimes missing in the
    # network block); the resulting NaN departures are dropped pairwise later.
    with np.errstate(invalid="ignore"):
        return values - normal


# ---------------------------------------------------------------------------
# Residuals.
# ---------------------------------------------------------------------------
def load_lambda_choice() -> pd.DataFrame:
    lc = pd.read_csv(LAMBDA_CHOICE_CSV)
    lc = lc[(lc["model"] == MODEL) & (lc["target"] == TARGET)]
    return lc[["h", "test_year", "i_loyo"]].copy()


def load_residuals(lambda_choice: pd.DataFrame) -> pd.DataFrame:
    """Build the held-out residual table for model=full, target=tmean, all 15
    target airports and h=1..5.

    residual = actual - forecast at column p{i_loyo:02d}, where i_loyo is the
    pooled LOYO grid position for that (h, test_year) from lambda_choice.csv.
    """
    frames = []
    for airport in TARGET_AIRPORTS:
        csv = LOYO_DIR / f"{airport}.csv"
        df = pd.read_csv(csv)
        df = df[(df["model"] == MODEL) & (df["target"] == TARGET)].copy()
        df["origin"] = pd.to_datetime(df["origin"])
        frames.append(df)
    res = pd.concat(frames, ignore_index=True)
    res = res.merge(lambda_choice, on=["h", "test_year"], how="left")
    if res["i_loyo"].isna().any():
        missing = res[res["i_loyo"].isna()][["h", "test_year"]].drop_duplicates()
        raise ValueError(f"missing i_loyo for folds:\n{missing}")

    # Pick the forecast at p{i_loyo:02d} for each row (1-based -> column name).
    i = res["i_loyo"].to_numpy(dtype=int)
    pcols = [f"p{k:02d}" for k in range(1, 17)]
    pvals = res[pcols].to_numpy(dtype=float)
    forecast = pvals[np.arange(len(res)), i - 1]
    res["forecast"] = forecast
    res["residual"] = res["actual"].to_numpy(dtype=float) - forecast
    return res[
        ["airport", "h", "test_year", "origin", "actual", "forecast", "residual", "i_loyo"]
    ]


# ---------------------------------------------------------------------------
# Fold-matched departures, indexed by (airport, held-out year, date).
# ---------------------------------------------------------------------------
def build_departure_lookup(
    weather: pd.DataFrame, held_out_years: list[int]
) -> dict[tuple[str, int], pd.DataFrame]:
    """Return {(airport, excl_year): frame indexed by date with columns
    dep_tmean, dep_slp_mean}. Departures use the climatology fitted with
    excl_year held out, matching how the model's own features were built.
    """
    lookup: dict[tuple[str, int], pd.DataFrame] = {}
    for airport in TARGET_AIRPORTS:
        d = weather[weather["airport"] == airport].sort_values("date")
        dates = d["date"]
        tmean = d["tmean"].to_numpy(dtype=float)
        slp = d["slp_mean"].to_numpy(dtype=float)
        for y in held_out_years:
            dep_t = departures_for_fold(dates, tmean, y)
            dep_s = departures_for_fold(dates, slp, y)
            frame = pd.DataFrame(
                {"dep_tmean": dep_t, "dep_slp_mean": dep_s},
                index=pd.DatetimeIndex(dates.to_numpy(), name="date"),
            )
            lookup[(airport, y)] = frame
    return lookup


def lagged_departure(
    lookup: dict[tuple[str, int], pd.DataFrame],
    airport: str,
    year: int,
    origin: pd.DatetimeIndex,
    lag: int,
    column: str,
) -> np.ndarray:
    """Departure value on day (origin - lag) for the given airport/fold.

    `origin` is a DatetimeIndex (one per residual row); returns an array
    aligned to it, NaN where the date is missing from the airport series.
    """
    frame = lookup[(airport, year)]
    want = origin - pd.Timedelta(days=lag)
    return frame["dep_tmean" if column == "tmean" else "dep_slp_mean"].reindex(want).to_numpy()


# ---------------------------------------------------------------------------
# Correlation screen.
# ---------------------------------------------------------------------------
def _corr(residual: np.ndarray, feature: np.ndarray) -> tuple[float, float, float, int]:
    """Pearson r, Spearman rho, and n over pairwise non-missing rows.

    Returns (pearson, spearman, n). NaN correlations when n < 3 or a series
    is constant.
    """
    ok = np.isfinite(residual) & np.isfinite(feature)
    n = int(ok.sum())
    if n < 3:
        return (np.nan, np.nan, n)
    r_res = residual[ok]
    r_feat = feature[ok]
    if np.ptp(r_res) == 0 or np.ptp(r_feat) == 0:
        return (np.nan, np.nan, n)
    pearson = stats.pearsonr(r_res, r_feat).statistic
    spearman = stats.spearmanr(r_res, r_feat).statistic
    return (float(pearson), float(spearman), n)


def run_family(
    family: str,
    b_column: str,
    residuals: pd.DataFrame,
    lookup: dict[tuple[str, int], pd.DataFrame],
) -> pd.DataFrame:
    """Screen one interaction family against the pooled residuals.

    family1: a_column=tmean, b_column=tmean
    family2: a_column=tmean, b_column=slp_mean

    For every ordered pair (a, b) and (i, j) in {0,1,2}^2, compute the pooled
    (all horizons) and per-horizon Pearson/Spearman correlation of the
    residual with the interaction feature dep_tmean[a, o-i] * dep_x[b, o-j].
    Returns a long table with one row per (feature, grouping).
    """
    origins = pd.DatetimeIndex(residuals["origin"].to_numpy())
    years = residuals["test_year"].to_numpy()
    hs = residuals["h"].to_numpy()
    resid = residuals["residual"].to_numpy(dtype=float)

    # Cache lagged departures per (airport, lag, column); each is aligned to
    # the residual rows using that row's own held-out year.
    uniq_years = np.unique(years)

    def lagged_all(airport: str, lag: int, column: str) -> np.ndarray:
        out = np.full(len(residuals), np.nan)
        for y in uniq_years:
            mask = years == y
            out[mask] = lagged_departure(
                lookup, airport, int(y), origins[mask], lag, column
            )
        return out

    cache: dict[tuple[str, int, str], np.ndarray] = {}

    def get(airport: str, lag: int, column: str) -> np.ndarray:
        key = (airport, lag, column)
        if key not in cache:
            cache[key] = lagged_all(airport, lag, column)
        return cache[key]

    records = []
    pairs = list(itertools.product(TARGET_AIRPORTS, TARGET_AIRPORTS))
    lag_pairs = list(itertools.product(LAGS, LAGS))
    for a, b in pairs:
        for i, j in lag_pairs:
            dep_a = get(a, i, "tmean")
            dep_b = get(b, j, b_column)
            feature = dep_a * dep_b
            same_airport = a == b

            # pooled over horizons
            p, s, n = _corr(resid, feature)
            records.append(
                dict(family=family, a=a, i=i, b=b, j=j, b_var=b_column,
                     same_airport=same_airport, grouping="pooled", h="all",
                     pearson=p, spearman=s, n=n)
            )
            # per horizon
            for h in HORIZONS:
                hmask = hs == h
                p, s, n = _corr(resid[hmask], feature[hmask])
                records.append(
                    dict(family=family, a=a, i=i, b=b, j=j, b_var=b_column,
                         same_airport=same_airport, grouping="per_h", h=str(h),
                         pearson=p, spearman=s, n=n)
                )
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# Sanity checks.
# ---------------------------------------------------------------------------
def sanity_residual(residuals: pd.DataFrame) -> str:
    """Independently recompute one residual from the raw loyo CSV and confirm
    it matches the residual used."""
    row = residuals[
        (residuals["airport"] == "DEN")
        & (residuals["h"] == 1)
        & (residuals["test_year"] == 2013)
    ].iloc[0]
    raw = pd.read_csv(LOYO_DIR / "DEN.csv")
    raw = raw[
        (raw["model"] == MODEL)
        & (raw["target"] == TARGET)
        & (raw["h"] == 1)
        & (raw["test_year"] == 2013)
        & (raw["origin"] == str(pd.Timestamp(row["origin"]).date()))
    ].iloc[0]
    i_loyo = int(row["i_loyo"])
    recomputed = float(raw["actual"]) - float(raw[f"p{i_loyo:02d}"])
    ok = abs(recomputed - float(row["residual"])) < 1e-9
    return (
        f"residual sanity: DEN h=1 test_year=2013 origin={pd.Timestamp(row['origin']).date()} "
        f"i_loyo={i_loyo} actual={float(raw['actual'])} p{i_loyo:02d}={float(raw[f'p{i_loyo:02d}'])} "
        f"recomputed={recomputed:.6f} stored={float(row['residual']):.6f} match={ok}"
    )


def sanity_departure(
    weather: pd.DataFrame, lookup: dict[tuple[str, int], pd.DataFrame]
) -> str:
    """Cross-check departures against the EVAN notebook's worked DEN example:
    DEN tmean 15 Mar 2013 (2013 fold) l0=22.12, l2=4.62;
    DEN slp_mean 15 Mar 2013 (2013 fold) l0=-0.08, l2=0.29.
    """
    frame = lookup[("DEN", 2013)]
    o = pd.Timestamp("2013-03-15")
    t_l0 = frame.loc[o, "dep_tmean"]
    t_l2 = frame.loc[o - pd.Timedelta(days=2), "dep_tmean"]
    s_l0 = frame.loc[o, "dep_slp_mean"]
    s_l2 = frame.loc[o - pd.Timedelta(days=2), "dep_slp_mean"]
    checks = {
        "tmean_l0": (t_l0, 22.12),
        "tmean_l2": (t_l2, 4.62),
        "slp_l0": (s_l0, -0.08),
        "slp_l2": (s_l2, 0.29),
    }
    parts = []
    all_ok = True
    for name, (got, expect) in checks.items():
        ok = abs(round(got, 2) - expect) < 0.01
        all_ok &= ok
        parts.append(f"{name}={got:.2f}(exp {expect:+.2f}:{ok})")
    return "departure sanity (DEN 2013 fold, 15 Mar 2013): " + " ".join(parts) + f" | all_match={all_ok}"


# ---------------------------------------------------------------------------
# Output / reporting.
# ---------------------------------------------------------------------------
def multiple_testing_note(n_features: int) -> dict:
    """Bonferroni threshold for alpha=0.05 across the tested features."""
    alpha = 0.05
    bonf = alpha / n_features
    return {"alpha": alpha, "n_features": n_features, "bonferroni_threshold": bonf}


def write_outputs(fam1: pd.DataFrame, fam2: pd.DataFrame, summaries: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sort_cols = ["grouping", "h"]
    for fam, name in ((fam1, "family1"), (fam2, "family2")):
        fam_sorted = fam.assign(abs_pearson=fam["pearson"].abs()).sort_values(
            sort_cols + ["abs_pearson"], ascending=[True, True, False]
        )
        fam_sorted.to_csv(OUT_DIR / f"{name}_full.csv", index=False)
        # pooled-only convenience table, Pearson- and Spearman-sorted views.
        pooled = fam[fam["grouping"] == "pooled"].copy()
        pooled.assign(abs_pearson=pooled["pearson"].abs()).sort_values(
            "abs_pearson", ascending=False
        ).drop(columns="abs_pearson").to_csv(
            OUT_DIR / f"{name}_pooled_by_pearson.csv", index=False
        )
        pooled.assign(abs_spearman=pooled["spearman"].abs()).sort_values(
            "abs_spearman", ascending=False
        ).drop(columns="abs_spearman").to_csv(
            OUT_DIR / f"{name}_pooled_by_spearman.csv", index=False
        )

    (OUT_DIR / "SUMMARY.md").write_text("\n".join(summaries) + "\n")


def _top_table(fam: pd.DataFrame, n: int = 50) -> str:
    pooled = fam[fam["grouping"] == "pooled"].copy()
    pooled["abs_pearson"] = pooled["pearson"].abs()
    top = pooled.sort_values("abs_pearson", ascending=False).head(n)
    lines = ["| rank | a | i | b | j | same_airport | pearson | spearman | n |",
             "|---|---|---|---|---|---|---|---|---|"]
    for rank, (_, r) in enumerate(top.iterrows(), 1):
        lines.append(
            f"| {rank} | {r.a} | {r.i} | {r.b} | {r.j} | {r.same_airport} | "
            f"{r.pearson:+.4f} | {r.spearman:+.4f} | {int(r.n)} |"
        )
    return "\n".join(lines)


def main() -> None:
    print("Loading daily panel (weather_cleaned) ...")
    rda = pyreadr.read_r(str(WEATHER_RDA))
    if "weather_cleaned" not in rda:
        raise KeyError(f"'weather_cleaned' not in {WEATHER_RDA}; keys={list(rda.keys())}")
    weather = rda["weather_cleaned"].copy()
    weather["date"] = pd.to_datetime(weather["date"])
    weather["airport"] = weather["airport"].astype(str)
    weather = weather[weather["airport"].isin(TARGET_AIRPORTS)][
        ["date", "airport", "tmean", "slp_mean"]
    ].copy()

    print("Building residual table ...")
    lambda_choice = load_lambda_choice()
    residuals = load_residuals(lambda_choice)
    n_resid = len(residuals)
    n_resid_nonmissing = int(residuals["residual"].notna().sum())

    held_out_years = sorted(residuals["test_year"].unique().tolist())
    print(f"Building fold-matched departures for {len(held_out_years)} held-out years ...")
    lookup = build_departure_lookup(weather, held_out_years)

    # Sanity checks before the heavy screen.
    s_resid = sanity_residual(residuals)
    s_dep = sanity_departure(weather, lookup)
    print(s_resid)
    print(s_dep)

    print("Screening family 1 (tmean x tmean) ...")
    fam1 = run_family("family1_tmean_x_tmean", "tmean", residuals, lookup)
    print("Screening family 2 (tmean x slp_mean) ...")
    fam2 = run_family("family2_tmean_x_slp_mean", "slp_mean", residuals, lookup)

    # Number of features tested = ordered pairs * lag pairs, per family.
    n_feat_per_family = len(TARGET_AIRPORTS) ** 2 * len(LAGS) ** 2
    mt = multiple_testing_note(n_feat_per_family)

    summaries = []
    summaries.append("# Residual-interaction correlation screen\n")
    summaries.append(
        "Screen of the held-out (leave-one-year-out) residuals of the `full` "
        "LASSO model (model=full, target=tmean, from "
        "`Notebooks/EVAN/LassoFullNetworkModel.ipynb`) against two families of "
        "cross-airport interaction features built from fold-matched "
        "temperature/pressure departures.\n"
    )
    summaries.append("## Method\n")
    summaries.append(
        "- Residual = `actual` - forecast at the pooled LOYO grid position "
        "`i_loyo` (column `p{i_loyo:02d}`) from `lambda_choice.csv`, for each "
        "(h, test_year). Model=full, target=tmean, all 15 target airports, "
        "h=1..5.\n"
        "- Departures reproduce the R convention in "
        "`Notebooks/EVAN/lasso_departure_helpers.R`: a 2-harmonic (annual, "
        "k=1,2 sin/cos) OLS seasonal normal fitted per airport/variable on days "
        "whose year != the held-out year; departure = raw - normal. Each "
        "residual row's features use the climatology fitted with that row's own "
        "`test_year` held out (fold-matched).\n"
        "- `lag i` for origin date o = departure on day o-i. Lags i,j in {0,1,2}.\n"
        "- family1 feature = dep_tmean[a, o-i] * dep_tmean[b, o-j]; "
        "family2 feature = dep_tmean[a, o-i] * dep_slp_mean[b, o-j], for every "
        "ordered pair (a,b) of the 15 target airports. a==b rows are kept and "
        "flagged with `same_airport=True`.\n"
        "- Correlation = Pearson and Spearman of the pooled residual series "
        "against each interaction feature, over pairwise non-missing rows.\n"
    )
    summaries.append("## Residual counts\n")
    summaries.append(
        f"- Residual rows (full/tmean, 15 airports x 12 months x 10 years x 5 "
        f"horizons): {n_resid}\n"
        f"- Non-missing residuals: {n_resid_nonmissing}\n"
    )
    summaries.append("## Sanity checks\n")
    summaries.append(f"- {s_resid}\n- {s_dep}\n")
    summaries.append("## Multiple-testing caveat\n")
    summaries.append(
        f"- Features tested per family: {mt['n_features']} "
        f"(= 15^2 ordered airport pairs x 3^2 lag pairs). Each is screened "
        f"pooled and per-horizon, so thousands of correlations are computed.\n"
        f"- Bonferroni threshold at alpha={mt['alpha']}: a per-test p-value "
        f"must be below {mt['bonferroni_threshold']:.3e} to be family-wise "
        f"significant. Because this is a large multiple-comparison screen, a "
        f"single large correlation should not be over-interpreted; treat the "
        f"ranked tables as hypothesis-generating. Benjamini-Hochberg (BH) FDR "
        f"control is a less conservative alternative if the reader wants to "
        f"flag a set of candidates rather than individual family-wise hits.\n"
    )
    summaries.append("## Family 1 (tmean x tmean): top 50 pooled by |Pearson|\n")
    summaries.append(_top_table(fam1, 50) + "\n")
    summaries.append("## Family 2 (tmean x slp_mean): top 50 pooled by |Pearson|\n")
    summaries.append(_top_table(fam2, 50) + "\n")

    print("Writing outputs ...")
    write_outputs(fam1, fam2, summaries)

    print(f"Done. Residual rows: {n_resid} (non-missing {n_resid_nonmissing}). "
          f"Features/family: {n_feat_per_family}. Outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
