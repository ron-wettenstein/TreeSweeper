"""Benchmark: the single compiled multi-target ensemble vs the current per-feature
GTIL sweep, for computing the full split-prediction stream.

  current : SplitValuePredictor.iter_split_predictions        (GTIL, per feature)
  new     : SingleEnsemblePredictor.iter_split_predictions    (future_work.single_ensemble;
            one tl2cgen-compiled multi-target ensemble, predict + reconstruct)

For each dataset we (1) confirm the two streams agree on a subsample, then (2) time a
full-data sweep. The new path's one-time build+compile cost is reported separately from
its per-sweep predict cost, since it is paid once and amortized across sweeps.

Usage:
    python -m fastefpi.future_work.benchmark_single_ensemble
    python -m fastefpi.future_work.benchmark_single_ensemble --only california --trees 100 --depth 6
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# fastefpi/future_work/ -> fastefpi/ -> repo root (for `benchmarks` and `fastefpi`)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks import datasets
from benchmarks.common import machine_spec, train_xgb
from fastefpi.future_work.single_ensemble import SingleEnsemblePredictor
from fastefpi.model_io import load_model
from fastefpi.tree_operations import SplitValuePredictor


def consume(iterator) -> float:
    """Fully drain a SplitPrediction stream, touching every prediction so the work
    is actually performed (returns a cheap checksum)."""
    total = 0.0
    for split_pred in iterator:
        total += float(split_pred.predictions.sum())
    return total


def max_stream_diff(a_stream, b_stream) -> float:
    err = 0.0
    for a, b in zip(a_stream, b_stream):
        assert a.feature == b.feature and a.interval_index == b.interval_index
        err = max(err, float(np.max(np.abs(a.predictions - b.predictions))))
    return err


def bench(name: str, X, y, task: str, trees: int, depth: int, check_rows: int) -> None:
    print(f"\n=== {name}: n={X.shape[0]:,}  F={X.shape[1]}  task={task} ===")
    model = train_xgb(X, y, task, n_estimators=trees, max_depth=depth)
    ens = load_model(model)

    # ---- correctness on a subsample ----
    X_check = X[:check_rows]
    svp = SplitValuePredictor(ens)
    sep = SingleEnsemblePredictor(ens)
    err = max_stream_diff(
        svp.iter_split_predictions(X_check),
        sep.iter_split_predictions(X_check),
    )
    print(f"correctness (first {X_check.shape[0]:,} rows): max abs diff = {err:.2e}")

    # ---- current path: full sweep (GTIL, rebuilds sub-models each call) ----
    svp_current = SplitValuePredictor(ens)
    t0 = time.perf_counter()
    consume(svp_current.iter_split_predictions(X))
    t_current = time.perf_counter() - t0

    # ---- new path: one-time build+compile, then full-sweep predict ----
    single_ensemble = SingleEnsemblePredictor(ens)
    t0 = time.perf_counter()
    _, targets = single_ensemble.compile()
    t_compile = time.perf_counter() - t0

    n = X.shape[0]
    t0 = time.perf_counter()
    consume(single_ensemble.iter_split_predictions(X))
    t_predict = time.perf_counter() - t0

    print(f"single ensemble: {targets.num_target:,} targets, "
          f"prediction matrix = {n * targets.num_target:,} cells")
    print(f"{'current (GTIL sweep)':30s}: {t_current:8.2f} s")
    print(f"{'new build+compile (one-time)':30s}: {t_compile:8.2f} s")
    print(f"{'new predict+reconstruct sweep':30s}: {t_predict:8.2f} s")
    print(f"{'new total (compile + 1 sweep)':30s}: {t_compile + t_predict:8.2f} s")
    print(f"speedup, per-sweep only   (current / new_predict): {t_current / t_predict:6.1f}x")
    print(f"speedup, incl. one compile (current / new_total) : {t_current / (t_compile + t_predict):6.1f}x")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=["california", "miniboone"])
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--check-rows", type=int, default=2000)
    args = p.parse_args()

    print(f"machine: {machine_spec()}")
    print(f"model: XGBoost, {args.trees} trees, depth {args.depth}")
    for name in args.only:
        X, y, task = datasets.load(name)
        bench(name, X, y, task, args.trees, args.depth, args.check_rows)


if __name__ == "__main__":
    main()
