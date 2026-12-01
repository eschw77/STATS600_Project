#!/usr/bin/env python
"""Extract interpretable coefficients from cached LASSO fits (.joblib) into CSVs.

Each cached file is a dict ``{"signature", "models", "wide_airports", ...}`` where
``models`` is ``{airport: {horizon: _HorizonLasso}}``. Every ``_HorizonLasso``
carries, after ``finalize()``:

  seasonal_coef  : [intercept, sin1, cos1, sin2, cos2, sin3, cos3, sin4, cos4]
                   the UNPENALIZED seasonal baseline (OLS on harmonics)
  feat_intercept : scalar added on the original feature scale
  beta           : original-scale coefficients for the window features
                   (72 for per-airport; 72*n_wide_airports for widened)
  lam            : the selected lambda (penalty)
  n_kept         : count of non-zero window coefficients

This reads the pickles only; it does NOT import lasso_model (so it never loads
the .rda). Feature-name lists are duplicated here to match the trained order.

Usage:
    .venv/bin/python extract_lasso_weights.py \
        --cache-dir outputs/lasso_cache \
        --out-dir   outputs/lasso_weights
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# The cached objects are pickled instances of _HorizonLasso. They were written by
# running lasso_model.py AS A SCRIPT, so pickle recorded the class under the
# module name "__main__", not "lasso_model". To let joblib.load resolve it we
# import the class and alias it into this process's __main__ namespace. Importing
# lasso_model is side-effect-free (the .rda is read lazily, only on an actual
# fit), so this does NOT trigger a data load.
import lasso_model

_HorizonLasso = lasso_model._HorizonLasso
sys.modules["__main__"]._HorizonLasso = _HorizonLasso  # satisfy pickles written by the script run

# --- feature ordering, copied verbatim from lasso_model.py ------------------
N_HARMONICS = 4
VARS = ["tmax", "tmean", "tmin",
        "dew_mean", "hum_mean", "slp_mean", "vis_mean", "wind_mean",
        "precip", "cloud", "wind_ns", "wind_ew"]
_SUMMARIES = ["_l0", "_l1", "_l2", "_avg5", "_avg10", "_avg15"]
FEATURE_COLS = [v + s for v in VARS for s in _SUMMARIES]        # 72
HARM_COLS = [f"{trig}{k}" for k in range(1, N_HARMONICS + 1)
             for trig in ("sin", "cos")]                        # 8
SEASONAL_COLS = ["(Intercept)"] + HARM_COLS                     # 9


def _feature_names_for(beta_len: int, wide_airports) -> list[str]:
    """Label a beta vector: 72 per-airport names, or per-airport prefixed by
    source airport for the widened design (72 * n_wide)."""
    n_base = len(FEATURE_COLS)
    if beta_len == n_base:
        return list(FEATURE_COLS)
    if wide_airports and beta_len == n_base * len(wide_airports):
        return [f"{src}:{feat}" for src in wide_airports for feat in FEATURE_COLS]
    # Unknown layout: fall back to positional names so nothing is silently dropped.
    return [f"feat_{i}" for i in range(beta_len)]


def extract_file(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (feature_coefs, seasonal_coefs, summary_row) for one cached fit."""
    payload = joblib.load(path)
    if not isinstance(payload, dict) or "models" not in payload:
        raise ValueError(f"{path.name}: not a recognized cache payload")

    sig = payload.get("signature", {}) or {}
    models = payload["models"]
    wide_airports = tuple(payload.get("wide_airports", ()) or ())

    variant = sig.get("variant", "widened" if wide_airports else "per_airport")
    target = sig.get("target", "tmean")
    n_harm = sig.get("n_harmonics", N_HARMONICS)
    exclude = sig.get("exclude_years", ())

    feat_rows: list[dict] = []
    seas_rows: list[dict] = []
    n_models = 0

    for airport, by_h in models.items():
        for h, m in by_h.items():
            n_models += 1
            beta = getattr(m, "beta", None)
            seasonal = getattr(m, "seasonal_coef", None)
            if beta is None or seasonal is None:
                # Not finalized (shouldn't happen for cached fits) -- skip cleanly.
                continue

            names = _feature_names_for(len(beta), wide_airports)
            for name, b in zip(names, np.asarray(beta, dtype=float)):
                if b == 0.0:
                    continue  # LASSO zeros: omit so the table shows only kept terms
                feat_rows.append({
                    "file": path.name, "variant": variant, "target": target,
                    "airport": str(airport), "horizon": int(h),
                    "forecast_day": 15 + int(h),
                    "feature": name, "coefficient": b,
                })

            seas = np.asarray(seasonal, dtype=float)
            for name, c in zip(SEASONAL_COLS[:len(seas)], seas):
                seas_rows.append({
                    "file": path.name, "variant": variant, "target": target,
                    "airport": str(airport), "horizon": int(h),
                    "forecast_day": 15 + int(h),
                    "term": name, "coefficient": float(c),
                    "feat_intercept": float(getattr(m, "feat_intercept", 0.0)),
                    "lambda": float(getattr(m, "lam", float("nan"))),
                    "n_kept": int(getattr(m, "n_kept", 0)),
                })

    summary = {
        "file": path.name, "variant": variant, "target": target,
        "n_harmonics": n_harm, "exclude_years": str(exclude),
        "n_airports": len(models), "n_models": n_models,
        "n_wide_airports": len(wide_airports),
    }
    return pd.DataFrame(feat_rows), pd.DataFrame(seas_rows), summary


def summarize(feat_df: pd.DataFrame, summ_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Collapse the per-model coefficient table into interpretable rankings.

    Returns a dict of named DataFrames, each suitable for a writeup:

      feature_importance : per (variant, target, feature), how often the feature
          is KEPT and how large it is. ``n_kept`` counts the airport x horizon
          models (across all folds of that variant+target) with a non-zero
          coefficient; ``n_models`` is the total such models; ``select_freq`` is
          their ratio. ``mean_abs_coef`` / ``mean_coef`` average over the KEPT
          occurrences only (a zeroed model contributes no row, by construction).
          Sorted by select_freq then mean_abs_coef, so the top rows are the
          features the LASSO relies on most.

      feature_by_horizon : same, but also split by forecast horizon, so you can
          see own-airport/short-lag terms dominating at h=1 and fading by h=5.

      top_per_airport : the single strongest-magnitude feature per
          (variant, target, airport), averaged over folds and horizons.
    """
    out: dict[str, pd.DataFrame] = {}
    if feat_df.empty:
        return out

    # Base feature name without the widened "AIRPORT:" source prefix, so widened
    # and per-airport tables rank the same 72 variables comparably. Keep the
    # prefixed name too (as source_airport) for the widened breakdown.
    f = feat_df.copy()
    has_prefix = f["feature"].str.contains(":", regex=False)
    # Widened names look like "ABQ:tmax_l0"; per-airport names like "tmax_l0".
    f["source_airport"] = np.where(
        has_prefix, f["feature"].str.split(":", n=1).str[0], "")
    f["feature_base"] = np.where(
        has_prefix, f["feature"].str.split(":", n=1).str[1], f["feature"])
    f["abs_coef"] = f["coefficient"].abs()

    # Denominator: total airport x horizon models per (variant, target), summed
    # across every fold-file of that combination. summ_df.n_models is per file.
    denom = (summ_df.groupby(["variant", "target"])["n_models"].sum()
             .rename("n_models").reset_index())

    # For widened fits each feature_base has one slot per SOURCE airport inside
    # every model, so the number of possible (model x source) slots -- the
    # denominator for selection frequency -- is n_models times the source count.
    # Per-airport fits have exactly one slot per model (source count = 1).
    n_src = (f.groupby(["variant", "target"])["source_airport"].nunique()
             .rename("n_src").reset_index())
    n_src["n_src"] = n_src["n_src"].clip(lower=1)  # per-airport: "" -> nunique 1

    # --- feature_importance -------------------------------------------------
    grp = f.groupby(["variant", "target", "feature_base"])
    imp = grp.agg(
        n_kept=("coefficient", "size"),
        mean_coef=("coefficient", "mean"),
        mean_abs_coef=("abs_coef", "mean"),
        max_abs_coef=("abs_coef", "max"),
    ).reset_index()
    imp = imp.merge(denom, on=["variant", "target"], how="left")
    imp = imp.merge(n_src, on=["variant", "target"], how="left")
    imp["n_slots"] = imp["n_models"] * imp["n_src"]
    imp["select_freq"] = imp["n_kept"] / imp["n_slots"]
    imp = imp.sort_values(["variant", "target", "select_freq", "mean_abs_coef"],
                          ascending=[True, True, False, False]).reset_index(drop=True)
    out["feature_importance"] = imp[[
        "variant", "target", "feature_base", "n_kept", "n_slots",
        "select_freq", "mean_coef", "mean_abs_coef", "max_abs_coef",
    ]]

    # --- feature_by_horizon -------------------------------------------------
    grp_h = f.groupby(["variant", "target", "horizon", "feature_base"])
    imp_h = grp_h.agg(
        n_kept=("coefficient", "size"),
        mean_coef=("coefficient", "mean"),
        mean_abs_coef=("abs_coef", "mean"),
    ).reset_index()
    imp_h = imp_h.sort_values(
        ["variant", "target", "horizon", "mean_abs_coef"],
        ascending=[True, True, True, False]).reset_index(drop=True)
    out["feature_by_horizon"] = imp_h

    # --- top_per_airport ----------------------------------------------------
    grp_a = f.groupby(["variant", "target", "airport", "feature_base"]).agg(
        mean_abs_coef=("abs_coef", "mean"),
        mean_coef=("coefficient", "mean"),
        n_kept=("coefficient", "size"),
    ).reset_index()
    top = (grp_a.sort_values("mean_abs_coef", ascending=False)
           .groupby(["variant", "target", "airport"], as_index=False).head(1)
           .sort_values(["variant", "target", "airport"]).reset_index(drop=True))
    out["top_per_airport"] = top

    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", default="outputs/lasso_cache")
    ap.add_argument("--out-dir", default="outputs/lasso_weights")
    ap.add_argument("--glob", default="*.joblib")
    ap.add_argument("--summarize", action="store_true",
                    help="also write collapsed feature-importance rankings")
    ap.add_argument("--top", type=int, default=20,
                    help="rows per (variant,target) to print for --summarize")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(cache_dir.glob(args.glob))
    if not files:
        print(f"No files matching {args.glob} in {cache_dir}", file=sys.stderr)
        return 1

    all_feat, all_seas, summaries = [], [], []
    for p in files:
        try:
            feat, seas, summ = extract_file(p)
        except Exception as e:  # keep going; report which file failed
            print(f"  SKIP {p.name}: {e}", file=sys.stderr)
            continue
        all_feat.append(feat)
        all_seas.append(seas)
        summaries.append(summ)
        print(f"  {p.name}: {summ['variant']}/{summ['target']} "
              f"{summ['n_airports']} airports, {summ['n_models']} horizon-models, "
              f"{len(feat)} non-zero feature coefs")

    feat_df = pd.concat(all_feat, ignore_index=True) if all_feat else pd.DataFrame()
    seas_df = pd.concat(all_seas, ignore_index=True) if all_seas else pd.DataFrame()
    summ_df = pd.DataFrame(summaries)

    feat_path = out_dir / "feature_coefficients.csv"
    seas_path = out_dir / "seasonal_coefficients.csv"
    summ_path = out_dir / "fits_summary.csv"
    feat_df.to_csv(feat_path, index=False)
    seas_df.to_csv(seas_path, index=False)
    summ_df.to_csv(summ_path, index=False)

    print(f"\nWrote:\n  {feat_path}  ({len(feat_df)} rows)"
          f"\n  {seas_path}  ({len(seas_df)} rows)"
          f"\n  {summ_path}  ({len(summ_df)} files)")

    if args.summarize:
        tables = summarize(feat_df, summ_df)
        if not tables:
            print("\n--summarize: no feature coefficients to summarize.",
                  file=sys.stderr)
            return 0
        print("\nSummaries:")
        for name, df in tables.items():
            path = out_dir / f"summary_{name}.csv"
            df.to_csv(path, index=False)
            print(f"  {path}  ({len(df)} rows)")

        # Console preview: the top features per (variant, target).
        imp = tables["feature_importance"]
        for (variant, target), sub in imp.groupby(["variant", "target"]):
            print(f"\n== {variant} / {target}: top {args.top} features "
                  f"(by selection frequency) ==")
            view = sub.head(args.top)[
                ["feature_base", "select_freq", "mean_coef", "mean_abs_coef"]
            ].copy()
            view["select_freq"] = view["select_freq"].map(lambda x: f"{x:.2f}")
            view["mean_coef"] = view["mean_coef"].map(lambda x: f"{x:+.4f}")
            view["mean_abs_coef"] = view["mean_abs_coef"].map(lambda x: f"{x:.4f}")
            print(view.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
