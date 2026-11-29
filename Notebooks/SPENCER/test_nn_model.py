"""Unit test for the nearest-neighbors analog forecaster.

Checks the signature-distance / averaging logic on a tiny synthetic panel: a
query window whose exact copies exist in the training set (in the same seasonal
band) are retrieved as nearest neighbors and predict their continuation, while
a seasonally and numerically distant decoy is never selected.

Pytest-style (``test_*`` functions), but also runnable as a plain script so it
works with the repo's assert-based convention when pytest is absent:
    python test_nn_model.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from model_interface import FitContext
from nn_model import K, MAX_HORIZON, WINDOW, NearestNeighbors


def _airport_frame(airport: str, start: str, tmeans) -> pd.DataFrame:
    dates = pd.date_range(start=start, periods=len(tmeans), freq="D")
    return pd.DataFrame({"airport": airport, "date": dates, "tmean": tmeans})


def test_exact_copy_is_nearest_neighbor() -> None:
    span = WINDOW + MAX_HORIZON
    traj = np.sin(np.arange(WINDOW) / 2.0) * 10.0 + 50.0  # the query trajectory
    cont = np.array([70.0, 71.0, 72.0, 73.0, 74.0])       # its known continuation

    # The query airport A holds the trajectory exactly once (plus its own tail).
    train_a = _airport_frame("A", "2005-01-01", np.concatenate([traj, cont]))

    # K near-matches: K airports each storing an exact copy of the trajectory
    # followed by the SAME known continuation, all starting in early January of
    # different years so their window-end day-of-year sits in the query's
    # seasonal band. With K distance-0 neighbors available, the K nearest are
    # these copies and the prediction is `cont`.
    frames = [train_a]
    airports = ["A"]
    for i in range(K):
        ap = f"M{i}"
        frames.append(
            _airport_frame(ap, f"{2006 + i}-01-01", np.concatenate([traj, cont]))
        )
        airports.append(ap)

    # A decoy in a different season with far-off values: excluded by both the
    # seasonal band and the distance, so it must never be selected.
    frames.append(_airport_frame("D", "2005-06-01", np.full(span, -100.0)))
    airports.append("D")

    train = pd.concat(frames, ignore_index=True)
    model = NearestNeighbors()
    ctx = FitContext(metric="old", airport_set="t", airports=tuple(airports), fold="f")
    model.fit(train, ctx)

    origin = pd.Timestamp("2005-01-01") + pd.Timedelta(days=WINDOW - 1)
    tasks = pd.DataFrame(
        [
            {"airport": "A", "origin_date": origin,
             "target_date": origin + pd.Timedelta(days=h), "horizon": h}
            for h in range(1, MAX_HORIZON + 1)
        ]
    )
    preds = model.predict(tasks, ctx)

    # Every one of the K nearest neighbors continues with `cont`, so the mean is
    # exactly `cont`; the distant decoy is excluded.
    assert np.allclose(preds, cont), f"{preds} != {cont}"


if __name__ == "__main__":
    test_exact_copy_is_nearest_neighbor()
    print("test_nn_model: all assertions passed.")
