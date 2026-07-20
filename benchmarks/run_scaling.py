"""Depth sweep on synthetic data (fully reproducible, no downloads).

Speedup vs tree depth, on **LightGBM** (leaf-wise growth). The fast sweep cost grows
with node count (K, tied here to depth via num_leaves) while the brute force grows
only linearly in depth, so the advantage narrows as trees deepen -- shown to be honest
about where the method is less dramatic. Data-size scaling is covered by the three
real datasets (Table 1), so there is no n-sweep here.

Usage:
    python -m benchmarks.run_scaling
    python -m benchmarks.run_scaling --depths 3 6 9 --n-fixed 5000
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.common import (
    default_metric, estimate_naive_seconds, machine_spec, max_abs_error,
    run_full_naive, time_fast, train_lgb,
)

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)


def make_regression(n, n_features, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    y = (np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] ** 2 - X[:, 2] * (X[:, 0] > 0)
         + 0.3 * X[:, 3] + 0.1 * rng.normal(size=n))
    return X, y


def sweep_depth(depths, n, n_features, n_trees, naive_budget):
    rows = []
    metric = default_metric("regression")
    X, y = make_regression(n, n_features)
    for depth in depths:
        model = train_lgb(X, y, "regression", n_estimators=n_trees, max_depth=depth)
        fast_seconds, fast_imp = time_fast(model, X, y, metric)
        est_naive = estimate_naive_seconds(model, X, y, metric).seconds
        measured, err = None, float("nan")
        if est_naive <= naive_budget:
            measured, naive_imp = run_full_naive(model, X, y, metric)
            err = max_abs_error(fast_imp, naive_imp)
        naive_seconds = measured if measured is not None else est_naive
        rows.append(dict(max_depth=depth, n=n, n_features=n_features, n_trees=n_trees,
                         fast_seconds=fast_seconds, naive_seconds=naive_seconds,
                         naive_estimated=measured is None, speedup=naive_seconds / fast_seconds,
                         max_abs_error=err))
        print(f"  depth={depth:>2d}  fast={fast_seconds:8.3f}s  naive={naive_seconds:11.1f}s"
              f"{'*' if measured is None else ' '}  speedup={naive_seconds / fast_seconds:8.0f}x")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--depths", type=int, nargs="*", default=[3, 6, 9, 12, 15, 18, 21, 24, 27, 30])
    p.add_argument("--features", type=int, default=10)
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--n-fixed", type=int, default=10000, help="fixed n for the depth-sweep")
    p.add_argument("--naive-budget", type=float, default=90.0)
    args = p.parse_args()

    print(f"machine: {machine_spec()}\n")
    print(f"sweep depth (LightGBM, n={args.n_fixed}, features={args.features}, trees={args.trees}):")
    rows = sweep_depth(args.depths, args.n_fixed, args.features, args.trees, args.naive_budget)

    fields = ["n", "n_features", "n_trees", "max_depth", "fast_seconds", "naive_seconds",
              "naive_estimated", "speedup", "max_abs_error"]
    out = RESULTS / "scaling_depth.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
