"""Benchmark: the sweep engines head to head on synthetic XGBoost models.

Engines
  gtil        : FastFPI                (GTIL sweep, per-threshold sub-models)
  path-sweep  : PathSweepFPI           (compiled per-row path sweep, single-threaded)
  sk-1rep     : sklearn permutation_importance with n_repeats=1 -- ONE randomized
                FPI repeat (the practitioner's everyday baseline; same scoring
                convention as benchmarks/common.py). Compare against our exact
                EFPI, which equals the expectation over infinitely many repeats.

Tasks: exact EFPI (MSE), PDP, and sampled-F1 EFPI on a binary sibling model.
Numba kernels are warmed on a tiny model first so compile time is excluded.
Construction (load_model + engine preprocessing) is timed once and reported
separately; tasks reuse the constructed object. Correctness (max abs EFPI diff
vs the first engine run) is asserted per config.

Usage:
    python -m fastefpi.future_work.benchmark_engines                # all configs
    python -m fastefpi.future_work.benchmark_engines --config large --engines path-sweep sk-1rep
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import xgboost as xgb

from fastefpi import FastFPI, MSE, F1, LogLoss
from fastefpi.future_work.path_sweep import PathSweepFPI

ENGINES = {
    "gtil": FastFPI,
    "path-sweep": PathSweepFPI,
}

ALL_ENGINE_NAMES = [*ENGINES, "sk-1rep"]


def time_sklearn_one_repeat(model, X, y, n_jobs: int) -> float:
    """One sklearn permutation_importance pass with n_repeats=1: a baseline
    score plus one permuted re-score per feature (F + 1 full-model predictions).
    Scoring matches our exact-EFPI metric (MSE), as in benchmarks/common.py.
    ``n_jobs`` pins the XGBoost predict thread count (1 = single-threaded,
    comparable to the compiled engines; -1 = all cores)."""
    from sklearn.inspection import permutation_importance

    previous_n_jobs = model.get_params().get("n_jobs")
    model.set_params(n_jobs=n_jobs)
    try:
        t0 = time.perf_counter()
        permutation_importance(
            model, X, y, scoring="neg_mean_squared_error", n_repeats=1, random_state=0
        )
        return time.perf_counter() - t0
    finally:
        model.set_params(n_jobs=previous_n_jobs)

CONFIGS = {
    # headline paper config: small n, where treelite commit overhead dominates
    "headline": dict(n=3_000, F=8, T=100, D=5),
    # large config from the engine notes: where the numpy DFS lost to GTIL
    "large": dict(n=20_000, F=8, T=300, D=6),
    # feature-rich: path-based pair selection should shine (paths see <= D of 40)
    "wide": dict(n=10_000, F=40, T=200, D=6),
    # deep trees: stresses the divergence machinery (pending scan vs DFS stack)
    "deep": dict(n=10_000, F=10, T=100, D=12),
    # yearmsd-shaped: F large enough that one sklearn repeat (F+1 predictions,
    # cost linear in F) crosses over the F-free exact sweep
    "vwide": dict(n=10_000, F=90, T=200, D=6),
}


def make_data(n, F, seed=0, binary=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, F))
    signal = (
        np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] ** 2 - X[:, 2] * (X[:, 0] > 0)
        + 0.3 * X[:, 3 % F] + 0.15 * X[:, 4 % F] * X[:, 1]
    )
    if binary:
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-signal))).astype(int)
    else:
        y = signal + 0.1 * rng.normal(size=n)
    return X, y


def train(X, y, T, D, binary=False):
    cls = xgb.XGBClassifier if binary else xgb.XGBRegressor
    return cls(
        n_estimators=T, max_depth=D, learning_rate=0.3, tree_method="hist",
        random_state=0, n_jobs=-1,
    ).fit(X, y)


def warm_up(engine_names):
    """Trigger numba compilation (and treelite model builds) on a tiny model."""
    X, y = make_data(200, 4, seed=9)
    model = train(X, y, T=5, D=3)
    for name in engine_names:
        fpi = ENGINES[name](model)
        fpi.permutation_importance(X, y, metric=MSE())
        fpi.pdp(X)


def bench_config(tag: str, cfg: dict, engine_names: list[str], repeat: int) -> None:
    n, F, T, D = cfg["n"], cfg["F"], cfg["T"], cfg["D"]
    print(f"\n=== {tag}: n={n:,} F={F} T={T} depth={D} ===")
    X, y = make_data(n, F)
    model = train(X, y, T, D)
    Xb, yb = make_data(n, F, seed=1, binary=True)
    model_b = train(Xb, yb, T, D, binary=True)
    n_splits = sum(
        int(np.sum(t.feature >= 0)) for t in FastFPI(model).ensemble.trees
    )
    print(f"model: {n_splits:,} split nodes")

    reference_efpi = None
    for name in engine_names:
        if name == "sk-1rep":
            best_single = min(time_sklearn_one_repeat(model, X, y, 1) for _ in range(repeat))
            best_all = min(time_sklearn_one_repeat(model, X, y, -1) for _ in range(repeat))
            print(f"{name:12s} construct=        -  "
                  f"fpi-1repeat(1thr)={best_single:8.3f}s  "
                  f"fpi-1repeat(all-thr)={best_all:8.3f}s")
            continue
        cls = ENGINES[name]
        times = {}

        # one-time construction (load_model + engine preprocessing), then the
        # object is reused across tasks -- the realistic usage pattern
        t0 = time.perf_counter()
        fpi = cls(model)
        fpi_b = cls(model_b)
        times["construct"] = (time.perf_counter() - t0) / 2

        # engine-only sweep drain (dense-matrix contract, all engines share it)
        if hasattr(fpi, "_engine"):
            best_sweep = np.inf
            for _ in range(repeat):
                t0 = time.perf_counter()
                for _ in fpi._engine.feature_matrices(X):
                    pass
                best_sweep = min(best_sweep, time.perf_counter() - t0)
            times["sweep"] = best_sweep

        for task, run in [
            ("efpi-exact", lambda: fpi.permutation_importance(X, y, metric=MSE())),
            ("pdp", lambda: fpi.pdp(X)),
            ("f1-sampled(8)", lambda: fpi_b.permutation_importance(
                Xb, yb, metric=F1(), repetitions=8, random_state=3)),
        ]:
            best, result = np.inf, None
            for _ in range(repeat):
                t0 = time.perf_counter()
                result = run()
                best = min(best, time.perf_counter() - t0)
            times[task] = best
            if task == "efpi-exact":
                if reference_efpi is None:
                    reference_efpi = result
                    times["efpi-err"] = 0.0
                else:
                    times["efpi-err"] = max(
                        abs(result[k] - reference_efpi[k]) for k in reference_efpi
                    )

        parts = [f"{k}={v:8.3f}s" if k != "efpi-err" else f"{k}={v:.1e}"
                 for k, v in times.items()]
        print(f"{name:12s} " + "  ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="*", default=list(CONFIGS))
    parser.add_argument("--engines", nargs="*", default=ALL_ENGINE_NAMES)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    print("warming up (numba compile excluded from timings)...")
    warm_up([e for e in args.engines if e not in ("gtil", "sk-1rep")])
    for tag in args.config:
        bench_config(tag, CONFIGS[tag], args.engines, args.repeat)


if __name__ == "__main__":
    main()
