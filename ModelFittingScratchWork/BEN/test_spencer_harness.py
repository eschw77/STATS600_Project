"""Integration and leakage checks: python -m unittest discover -s ModelFittingScratchWork/BEN -p test_spencer_harness.py"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_with_spencer import BenModel, complete_window_mask, find_rscript, task_features
from harness import evaluate_r_style
from model_interface import FitContext


def synthetic_panel():
    rng = np.random.default_rng(600)
    dates = pd.date_range("2005-01-01", "2007-12-31")
    parts = []
    for i, airport in enumerate(("DTW", "SEA")):
        season = np.sin(2*np.pi*np.arange(len(dates))/365.25)
        temp = np.zeros(len(dates))
        humidity = rng.uniform(25, 95, len(dates))
        for j in range(1, len(dates)):
            temp[j] = 0.6*temp[j-1]+3*season[j]+rng.normal(0, 3)
        parts.append(pd.DataFrame(dict(airport=airport, date=dates,
            tmean=temp+40+10*i, hum_mean=humidity, dew_mean=temp+20+rng.normal(0, 4, len(dates)))))
    return pd.concat(parts, ignore_index=True)


class HarnessIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = synthetic_panel()
        cls.rscript = find_rscript()

    def test_calendar_lookups_and_future_invariance(self):
        task = pd.DataFrame(dict(airport=["DTW"], origin_date=[pd.Timestamp("2007-01-15")],
                                 target_date=[pd.Timestamp("2007-01-20")], horizon=[5]))
        f = task_features(self.panel, task)
        d = self.panel[self.panel.airport == "DTW"].set_index("date")
        self.assertAlmostEqual(f.temp_lag1[0], d.loc["2007-01-15", "tmean"])
        self.assertAlmostEqual(f.change_lag10[0], d.loc["2007-01-06", "tmean"]-d.loc["2007-01-05", "tmean"])
        changed = self.panel.copy()
        changed.loc[changed.date > task.origin_date[0], ["tmean", "hum_mean", "dew_mean"]] = 1e9
        pd.testing.assert_frame_equal(f, task_features(changed, task))
        missing = self.panel[~((self.panel.airport == "DTW") & (self.panel.date == pd.Timestamp("2007-01-14")))]
        g = task_features(missing, task)
        self.assertTrue(np.isnan(g.temp_lag2[0]))
        self.assertTrue(np.isnan(g.temp_avg10[0]))
        self.assertEqual(g.temp_lag3[0], d.loc["2007-01-13", "tmean"])

    def test_reference_window_mask_matches_within_window_fill(self):
        rng = np.random.default_rng(41)
        values = rng.normal(size=(70, 4))
        values[rng.random(values.shape) < .15] = np.nan
        values[20:23, 0] = np.nan
        values[40:44, 1] = np.nan
        expected = [pd.DataFrame(values[start:start+15]).ffill(limit=3).notna().all().all()
                    for start in range(len(values)-14)]
        np.testing.assert_array_equal(complete_window_mask(np.isnan(values)), expected)

    def test_all_families_through_real_harness_and_r(self):
        with tempfile.TemporaryDirectory() as temporary:
            for family in ("forward", "joint", "average", "differenced"):
                with self.subTest(family=family):
                    model = BenModel(self.panel, family, dew=True, season=True,
                                     rscript=self.rscript, cache_dir=Path(temporary), jobs=2)
                    result = evaluate_r_style(model, self.panel, "target15", ("DTW",), test_years=(2007,))
                    self.assertEqual(set(result.per_lead_mse), set(range(1, 6)))
                    self.assertTrue(np.isfinite(result.overall_mse))
                    output = model.prediction_frames[-1]
                    self.assertEqual(len(output), 60)
                    self.assertEqual(output.fallback.sum(), 0)
                    self.assertTrue(output.target_date.dt.day.between(16, 20).all())
                    trained = pd.concat(model.fit_frames)
                    self.assertTrue((trained.training_airports == (2 if family == "joint" else 1)).all())
                    fitted_horizons = set(trained.loc[trained.horizon > 0, "horizon"])
                    self.assertEqual(fitted_horizons, {1} if family == "differenced" else set(range(1, 6)))
                    for frame in model.path_frames:
                        for _, path in frame.groupby(["airport", "horizon"]):
                            self.assertTrue((path.loc[path.accepted, "AIC"].diff().dropna() < 0).all())
                    ctx = FitContext("new", "target15", ("DTW",), "rstyle_2007",
                                     {"r_style": True, "exclude_years": (2007,)})
                    tasks = output.rename(columns={"actual": "tmean"})
                    expected = model.predict(tasks, ctx)
                    changed_tasks = tasks.copy()
                    changed_tasks["tmean"] = -1e9
                    np.testing.assert_array_equal(expected, model.predict(changed_tasks, ctx))
                    # Even exposed later-month info must not enter an earlier query.
                    first = tasks[tasks.target_date.dt.month == 1].reset_index(drop=True)
                    before = model.predict(first, ctx)
                    model.history.loc[model.history.date > first.origin_date.iloc[0],
                                      ["tmean", "hum_mean", "dew_mean"]] = 1e9
                    np.testing.assert_array_equal(before, model.predict(first, ctx))
                    if family != "differenced":
                        origin = first.origin_date.iloc[0]
                        model.history.loc[model.history.date.between(origin-pd.Timedelta(days=10), origin),
                                          ["tmean", "hum_mean", "dew_mean"]] = np.nan
                        self.assertTrue(np.isfinite(model.predict(first, ctx)).all())
                        self.assertTrue(model.prediction_frames[-1].fallback.all())


if __name__ == "__main__":
    unittest.main()
