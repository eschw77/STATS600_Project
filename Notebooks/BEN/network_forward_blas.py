"""Numerical backend for the network forward extended-BIC (EBIC) model.

R writes column-major float64 arrays. This backend uses in-place BLAS updates
on a disk-backed residual matrix instead of allocating a new enormous matrix
at each projection. It implements the same Gaussian BIC and two-pass
orthogonalisation as network_forward_selection.R. No existing model is used.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

# Rank-one operations are bandwidth limited; avoid launching 20 BLAS threads
# for every matrix-vector product on a desktop with limited free memory.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.linalg import blas, lstsq, qr
from scipy.special import gammaln


def bic(rss: float | np.ndarray, n: int, rank: int, p: int = 0,
        fixed_p: int | None = None, gamma: float = 1.0):
    """Extended BIC: Gaussian BIC + 2*gamma*log(choose(p, k)), k = rank - fixed_p."""
    k = 0 if fixed_p is None else rank - fixed_p
    log_choose = gammaln(p + 1) - gammaln(k + 1) - gammaln(p - k + 1) if p else 0.0
    return (n * (np.log(2 * np.pi) + 1 + np.log(rss / n)) + np.log(n) * (rank + 1)
            + 2 * gamma * log_choose)


def forward(directory: Path, progress: Path | None = None) -> None:
    settings = json.loads((directory / "settings.json").read_text())
    n, p, fixed_p = (settings[k] for k in ("n", "p", "fixed_p"))
    limit = settings["max_terms"]
    gamma = float(settings.get("gamma", 1.0))
    limit = p if limit is None else int(limit)
    raw = np.memmap(directory / "x.bin", dtype="<f8", mode="r", shape=(n, p), order="F")
    fixed = np.fromfile(directory / "fixed.bin", dtype="<f8").reshape((n, fixed_p), order="F")
    y = np.fromfile(directory / "y.bin", dtype="<f8")
    q_fixed, _ = qr(fixed, mode="economic", check_finite=True)
    residual = y - q_fixed @ (q_fixed.T @ y)
    matrix = np.memmap(directory / "residual.bin", dtype="<f8", mode="w+", shape=(n, p), order="F")
    valid = np.zeros(p, dtype=bool)
    for start in range(0, p, 256):
        end = min(p, start + 256)
        x = np.asarray(raw[:, start:end])
        if not np.isfinite(x).all():
            raise ValueError("Non-finite source input")
        z = x - q_fixed @ (q_fixed.T @ x)
        scales = np.linalg.norm(z, axis=0)
        usable = scales > np.sqrt(np.finfo(float).eps) * np.maximum(1, np.linalg.norm(x, axis=0))
        valid[start:end] = usable
        z /= np.where(usable, scales, 1)
        matrix[:, start:end] = z
    rank = fixed_p
    rss = float(residual @ residual)
    if rss <= np.finfo(float).eps * max(1, float(y @ y)):
        raise ValueError("Response has essentially no variation beyond seasonality")
    current = float(bic(rss, n, rank, p, fixed_p, gamma))
    path = [[0, -1, rank, rss, current, True]]
    selected: list[int] = []
    reason = "no_candidates"
    started = time.monotonic()

    def report(status: str) -> None:
        if progress is None:
            return
        row = {"selected_terms": len(selected), "rank": rank, "train_n": n,
               "candidates": p, "RSS": rss, "BIC": current,
               "elapsed_seconds": time.monotonic() - started, "status": status}
        temporary = progress.with_suffix(".tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        temporary.replace(progress)

    report("selecting")
    while valid.any():
        if len(selected) >= limit:
            reason = "max_terms"
            break
        if n - rank <= 2:
            reason = "residual_df_limit"
            break
        norm2 = np.einsum("ij,ij->j", matrix, matrix, optimize=False)
        valid &= norm2 > 1e-12
        if not valid.any():
            reason = "rank_exhausted"
            break
        products = blas.dgemv(1.0, matrix, residual, trans=1)
        candidate_rss = np.full(p, np.inf)
        candidate_rss[valid] = np.maximum(np.finfo(float).tiny,
            rss - products[valid] ** 2 / norm2[valid])
        proposed = bic(candidate_rss, n, rank + 1, p, fixed_p, gamma)
        index = int(np.argmin(proposed))
        accept = bool(np.isfinite(proposed[index]) and proposed[index] < current)
        path.append([len(selected) + 1, index, rank + 1,
                     float(candidate_rss[index]), float(proposed[index]), accept])
        if not accept:
            reason = "BIC_did_not_decrease"
            break
        q = np.array(matrix[:, index] / np.sqrt(norm2[index]), copy=True)
        for _ in range(2):
            residual -= q * (q @ residual)
        for _ in range(2):
            projection = blas.dgemv(1.0, matrix, q, trans=1)
            updated = blas.dger(-1.0, q, projection, a=matrix, overwrite_a=1)
            if not np.shares_memory(updated, matrix):
                raise RuntimeError("BLAS did not update the residual matrix in place")
        selected.append(index)
        valid[index] = False
        rank += 1
        rss = float(residual @ residual)
        current = float(bic(rss, n, rank, p, fixed_p, gamma))
        path[-1][3:5] = [rss, current]
        if len(selected) == 5 or len(selected) % 10 == 0:
            report("selecting")
    design = np.column_stack((fixed, np.asarray(raw[:, selected])))
    coefficients, _, actual_rank, _ = lstsq(design, y, cond=1e-7,
        lapack_driver="gelsy", check_finite=True)
    if actual_rank != rank:
        raise ValueError(f"Final selected design lost rank: {actual_rank} != {rank}")
    final_residual = y - design @ coefficients
    final_rss = float(final_residual @ final_residual)
    final_bic = float(bic(final_rss, n, rank, p, fixed_p, gamma))
    if abs(final_bic - current) >= 1e-5 * max(1, abs(final_bic)):
        raise ValueError("Forward-path BIC differs from final least-squares BIC")
    with (directory / "path.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "index", "rank", "RSS", "BIC", "accepted"])
        writer.writerows(path)
    np.savetxt(directory / "coefficients.txt", coefficients, fmt="%.17g")
    (directory / "result.json").write_text(json.dumps(dict(
        selected=selected, rank=rank, n=n, RSS=final_rss, BIC=final_bic,
        stop_reason=reason)))
    with (directory / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rank", "n", "RSS", "BIC", "stop_reason"])
        writer.writerow([rank, n, final_rss, final_bic, reason])
    report("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--progress", type=Path)
    args = parser.parse_args()
    forward(args.directory, args.progress)
