"""Experiment: is it worth *compiling* a treelite model to native C (via tl2cgen)
instead of predicting through GTIL (Treelite's C++ tree-inference interpreter)?

Three prediction backends are compared on subtrees of a single feature drawn
from a depth-6 100-tree XGBoost model:

  "python"   -- pure-Python node-list walk (no treelite at all); reference only
  "gtil"     -- ModelBuilder.commit() [~ms] + treelite.gtil.predict (interpreter)
  "compiled" -- ModelBuilder.commit() + tl2cgen.export_lib (gcc) [~seconds!] +
                tl2cgen.Predictor.predict (native compiled C)

For each backend and dataset size n we report the one-time build/compile cost
and the per-predict time (including tl2cgen.DMatrix construction for the compiled
path, since the FPI sweep rebuilds the probe matrix every call), then the
crossover n at which the compiled path's up-front cost is repaid by faster
per-row prediction.

NOTE: the previous version of this file labelled "gtil" as "compiled". That was
wrong -- GTIL is an interpreter and never invokes a C compiler, which is why it
ran without tl2cgen installed. This version measures *actual* C compilation.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tl2cgen

from fastefpi.model_io import load_model
from fastefpi.core.model_operations import SubtreeBuilder, gtil_predict
from benchmarks.common import machine_spec

TOOLCHAIN = "gcc"


# ---------------------------------------------------------------------------
# Pure-Python prediction on SubtreeBuilder node-list dicts
# ---------------------------------------------------------------------------
def predict_from_node_lists(
    node_lists: list[list[dict]], X: np.ndarray, comparison_op: str
) -> np.ndarray:
    """Walk each subtree's node-list in pure Python and accumulate leaf values."""
    n = X.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for nodes in node_lists:
        for i in range(n):
            k = 0
            while not nodes[k]["leaf"]:
                nd = nodes[k]
                x = X[i, nd["feature"]]
                if np.isnan(x):
                    go_left = nd["default_left"]
                elif comparison_op == "<":
                    go_left = x < nd["threshold"]
                else:
                    go_left = x <= nd["threshold"]
                k = nd["left"] if go_left else nd["right"]
            out[i] += nodes[k]["value"]
    return out


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
def median_time(fn: Callable[[], object], n_rep: int = 10, n_warm: int = 2) -> float:
    """Median wall-clock time in seconds over n_rep timed runs."""
    for _ in range(n_warm):
        fn()
    times = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def compile_model(model, libpath: str) -> float:
    """Compile a treelite model to a native shared library via tl2cgen + gcc.
    Returns the wall-clock compile time in seconds."""
    t0 = time.perf_counter()
    tl2cgen.export_lib(model, toolchain=TOOLCHAIN, libpath=libpath, verbose=False)
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Crossover helpers
# ---------------------------------------------------------------------------
def fit_slope(ns: list[int], times: dict[int, float], min_n: int = 1000) -> float | None:
    """Seconds-per-row from OLS slope over points with n >= min_n (where per-row
    scaling dominates fixed per-call overhead). None if < 2 qualifying points."""
    xs = np.array([n for n in ns if n in times and n >= min_n], dtype=float)
    if xs.size < 2:
        return None
    ys = np.array([times[n] for n in xs.astype(int)])
    a, _ = np.polyfit(xs, ys, 1)
    return float(a)


def crossover_n(
    fast_slope: float | None,
    slow_slope: float | None,
    fast_overhead: float,
    slow_overhead: float,
    fast_buildtime: float = 0.0,
) -> str:
    """Smallest n at which the (per-row) *fast* backend's total cost undercuts the
    *slow* one, given fast's extra up-front build/compile cost.

        fast_total(n) = fast_buildtime + fast_overhead + fast_slope * n
        slow_total(n) =                  slow_overhead + slow_slope * n
        n = (fast_buildtime + fast_overhead - slow_overhead) / (slow_slope - fast_slope)
    """
    if fast_slope is None or slow_slope is None:
        return "insufficient data"
    per_row_gain = slow_slope - fast_slope  # > 0 => 'fast' really is faster per row
    if per_row_gain <= 0:
        return "never (not faster per row)"
    upfront_extra = fast_buildtime + fast_overhead - slow_overhead
    if upfront_extra <= 0:
        return "n = 0 (always worth it)"
    return f"n ~ {int(upfront_extra / per_row_gain):,}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"machine: {machine_spec()}")
    print(f"tl2cgen {tl2cgen.__version__}, toolchain={TOOLCHAIN}\n")
    rng = np.random.default_rng(42)
    tmpdir = tempfile.mkdtemp(prefix="compile_vs_gtil_")

    # --- Train ---
    N_TRAIN, N_FEATURES = 5_000, 20
    X_train = rng.standard_normal((N_TRAIN, N_FEATURES)).astype(np.float32)
    y_train = X_train[:, 0] * 2 + X_train[:, 1] + 0.1 * rng.standard_normal(N_TRAIN)
    bst = xgb.train(
        {"max_depth": 6, "tree_method": "hist", "verbosity": 0},
        xgb.DMatrix(X_train, label=y_train),
        num_boost_round=100,
    )
    print("model: depth=6, 100 trees, XGBoost")

    ensemble = load_model(bst)
    builder = SubtreeBuilder(ensemble)
    op = ensemble.comparison_op

    splits_by_f = ensemble.splits_by_feature()
    feature = max(splits_by_f, key=lambda f: len(splits_by_f[f]))
    print(f"feature {feature}: {len(splits_by_f[feature])} total split nodes "
          f"(most of any feature)")

    # --- Build node lists: seed model + one single subtree ---
    seed_node_lists: list[list[dict]] = []
    for sn in splits_by_f[feature]:
        t = ensemble.trees[sn.tree_idx]
        if not t.has_feature_ancestor(sn.node_id, feature):
            seed_node_lists.append(builder._subtree_node_list(t, sn.node_id))
    single_node_list = [seed_node_lists[0]]
    print(f"seed model: {len(seed_node_lists)} topmost subtrees | "
          f"single subtree: {len(single_node_list[0])} nodes\n")

    cases = [("seed", seed_node_lists), ("single", single_node_list)]

    # --- One-time build/compile costs ---
    print("=== one-time build / compile cost ===")
    models: dict[str, object] = {}
    predictors: dict[str, tl2cgen.Predictor] = {}
    commit_t: dict[str, float] = {}
    compile_t: dict[str, float] = {}
    for name, node_lists in cases:
        commit_t[name] = median_time(
            lambda nl=node_lists: builder._build_model(nl), n_rep=5, n_warm=1
        )
        models[name] = builder._build_model(node_lists)
        libpath = os.path.join(tmpdir, f"{name}.so")
        compile_t[name] = compile_model(models[name], libpath)
        predictors[name] = tl2cgen.Predictor(libpath)
        print(f"  {name:7s}: ModelBuilder.commit = {commit_t[name]*1000:8.2f} ms | "
              f"tl2cgen compile = {compile_t[name]:7.2f} s "
              f"({compile_t[name]/max(commit_t[name],1e-9):,.0f}x the commit)")
    print()

    # --- Correctness cross-check ---
    Xc = ensemble.prepare_input(rng.standard_normal((500, N_FEATURES)).astype(np.float32))
    for name, node_lists in cases:
        g = gtil_predict(models[name], Xc)
        c = predictors[name].predict(tl2cgen.DMatrix(Xc)).reshape(-1)
        assert np.max(np.abs(g - c)) < 1e-10, f"{name}: compiled != gtil"
    print("correctness: compiled-C matches GTIL to <1e-10 on all cases\n")

    # --- Sweep n ---
    PY_MAX = 3_000
    N_REP = 15
    ns_all = [10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 100_000]
    ns_py = [n for n in ns_all if n <= PY_MAX]

    times: dict[str, dict[str, dict[int, float]]] = {
        name: {"python": {}, "gtil": {}, "compiled": {}} for name, _ in cases
    }

    for name, node_lists in cases:
        model = models[name]
        predictor = predictors[name]
        print(f"=== per-predict time (ms) -- {name} model ===")
        header = f"{'n':>8} | {'python':>10} {'gtil':>10} {'compiled':>10}"
        print(header)
        print("-" * len(header))
        for n in ns_all:
            X = rng.standard_normal((n, N_FEATURES)).astype(np.float32)
            Xp = ensemble.prepare_input(X)

            tg = median_time(lambda: gtil_predict(model, Xp), n_rep=N_REP)
            # compiled path pays DMatrix construction each call, as the sweep would
            tc = median_time(
                lambda: predictor.predict(tl2cgen.DMatrix(Xp)), n_rep=N_REP
            )
            times[name]["gtil"][n] = tg
            times[name]["compiled"][n] = tc

            py_str = "   n/a   "
            if n in ns_py:
                tp = median_time(
                    lambda: predict_from_node_lists(node_lists, Xp, op),
                    n_rep=max(3, N_REP // 5),
                )
                times[name]["python"][n] = tp
                py_str = f"{tp*1000:9.3f}"
            print(f"{n:>8} | {py_str:>10} {tg*1000:>10.3f} {tc*1000:>10.3f}")
        print()

    # --- Crossover analysis ---
    print("=== per-row slopes (us/row, fit from n >= 1000) ===")
    slopes: dict[str, dict[str, float | None]] = {}
    for name, _ in cases:
        slopes[name] = {
            b: fit_slope(ns_all, times[name][b]) for b in ("python", "gtil", "compiled")
        }
        s = slopes[name]
        fmt = lambda v: f"{v*1e6:.4f}" if v is not None else "n/a"
        print(f"  {name:7s}: python={fmt(s['python'])}  "
              f"gtil={fmt(s['gtil'])}  compiled={fmt(s['compiled'])}")
    print()

    def overhead(t: dict[int, float]) -> float:
        return t[min(t)] if t else 0.0

    print("=== crossover: does COMPILING (tl2cgen) beat GTIL? ===")
    print("(fast=compiled, slow=gtil; compiled's up-front extra = its compile time)")
    for name, _ in cases:
        s = slopes[name]
        n_cross = crossover_n(
            s["compiled"], s["gtil"],
            overhead(times[name]["compiled"]), overhead(times[name]["gtil"]),
            fast_buildtime=compile_t[name],
        )
        print(f"  {name:7s}: {n_cross}")
    print()

    print("=== crossover: does GTIL beat pure Python? (reference) ===")
    for name, _ in cases:
        s = slopes[name]
        n_cross = crossover_n(
            s["gtil"], s["python"],
            overhead(times[name]["gtil"]), overhead(times[name]["python"]),
            fast_buildtime=commit_t[name],
        )
        print(f"  {name:7s}: {n_cross}")


if __name__ == "__main__":
    main()
