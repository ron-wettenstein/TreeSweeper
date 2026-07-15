"""Table 1: exact EFPI on real datasets -- fastefpi vs the exact brute force.

Datasets span size regimes (see ``datasets.py``):
  * diabetes, california  (tier "exact")    -- the full brute force is run; the
    speedup and the machine-precision agreement are both measured.
  * miniboone, yearmsd, higgs (tier "estimate") -- the O(n^2) brute force is
    infeasible, so its time is a cost-counting lower-bound estimate (marked with *).

The ``sk_fpi(s)`` column reports the wall-clock time for one vanilla scikit-learn
``permutation_importance`` with ``n_repeats=1`` (a baseline score plus one permuted
re-score per feature) -- the everyday sklearn feature importance, timed for a single
repetition so it lines up with one ``FastEFPI`` pass. Measured for every dataset except
HIGGS, whose 11M rows make even one pass impractical.

Usage:
    python -m benchmarks.run_datasets                     # all three
    python -m benchmarks.run_datasets --only diabetes
    python -m benchmarks.run_datasets --higgs-rows 2000000
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks import datasets
from benchmarks.common import (
    BenchRow, default_metric, estimate_naive_seconds, machine_spec,
    max_abs_error, run_full_naive, time_fast, time_sklearn_fpi_seconds, train_xgb,
)

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)


def bench_dataset(name, X, y, task, tier, n_trees, max_depth, measure_sklearn=True,
                  approach="fast") -> BenchRow:
    model = train_xgb(X, y, task, n_estimators=n_trees, max_depth=max_depth)
    metric = default_metric(task)

    fast_seconds, fast_imp = time_fast(model, X, y, metric, approach=approach)
    est_naive = estimate_naive_seconds(model, X, y, metric)

    # Vanilla scikit-learn permutation_importance, one repetition -- the baseline a
    # practitioner runs. Skipped for HIGGS (11M rows makes even one pass impractical).
    sklearn_fpi = (
        time_sklearn_fpi_seconds(model, X, y, task) if measure_sklearn else float("nan")
    )

    measured, err = None, float("nan")
    if tier == "exact":
        if est_naive > 120:
            print(f"  (running full brute force for '{name}' -- estimated ~{est_naive:.0f}s)")
        measured, naive_imp = run_full_naive(model, X, y, metric)
        err = max_abs_error(fast_imp, naive_imp)

    naive_seconds = measured if measured is not None else est_naive
    return BenchRow(
        name=name, task=task, n=X.shape[0], n_features=X.shape[1],
        n_trees=n_trees, max_depth=max_depth,
        fast_seconds=fast_seconds, naive_seconds=naive_seconds,
        naive_estimated=measured is None,
        speedup=naive_seconds / fast_seconds, max_abs_error=err,
        sklearn_fpi_seconds=sklearn_fpi,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", help="explicit dataset names")
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--higgs-rows", type=int, default=None,
                   help="cap HIGGS rows (default: full 11M)")
    p.add_argument("--approach", default="fast",
                   choices=["auto", "fast", "path_sweep", "single_ensemble"],
                   help="FastEFPI engine to benchmark (default: fast)")
    args = p.parse_args()

    names = args.only or list(datasets.REGISTRY)

    print(f"machine: {machine_spec()}")
    print(f"model: XGBoost, {args.trees} trees, depth {args.depth} | approach={args.approach}\n")
    header = f"{'dataset':14s}{'task':7s}{'n':>10s}{'F':>4s}{'fast(s)':>10s}{'naive(s)':>13s}{'speedup':>10s}{'sk_fpi(s)':>11s}{'max|err|':>11s}"
    print(header); print("-" * len(header))

    rows = []
    for name in names:
        load_kwargs = {"max_rows": args.higgs_rows} if name == "higgs" else {}
        X, y, task = datasets.load(name, **load_kwargs)
        tier = datasets.REGISTRY[name][1]
        row = bench_dataset(name, X, y, task, tier, args.trees, args.depth,
                            measure_sklearn=(name != "higgs"), approach=args.approach)
        rows.append(row)
        flag = "*" if row.naive_estimated else " "
        err = "-" if np.isnan(row.max_abs_error) else f"{row.max_abs_error:.1e}"
        sk = "-" if np.isnan(row.sklearn_fpi_seconds) else f"{row.sklearn_fpi_seconds:.3f}"
        print(f"{row.name:14s}{row.task:7s}{row.n:>10d}{row.n_features:>4d}"
              f"{row.fast_seconds:>10.3f}{row.naive_seconds:>12.1f}{flag}"
              f"{row.speedup:>9.0f}x{sk:>11s}{err:>11s}")

    out = RESULTS / "datasets.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "task", "n", "n_features", "n_trees", "max_depth",
                    "fast_seconds", "naive_seconds", "naive_estimated", "speedup",
                    "sklearn_fpi_seconds", "max_abs_error"])
        for r in rows:
            w.writerow([r.name, r.task, r.n, r.n_features, r.n_trees, r.max_depth,
                        f"{r.fast_seconds:.6f}", f"{r.naive_seconds:.6f}", r.naive_estimated,
                        f"{r.speedup:.3f}", f"{r.sklearn_fpi_seconds:.6f}", f"{r.max_abs_error:.3e}"])
    print(f"\n* = brute force estimated (cost-counting lower bound). wrote {out}")


if __name__ == "__main__":
    main()
