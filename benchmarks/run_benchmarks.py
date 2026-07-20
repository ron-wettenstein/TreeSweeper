"""Three cross-dataset comparison tables, one XGBoost model per dataset shared
across all three:

  Table 1 -- Exact EFPI: fastefpi "fast" (v1) vs "path_sweep" (v2) vs brute-force
    naive, using R2 (regression) / Accuracy (classification).
  Table 2 -- Sampled FPI, 5 repeats: v1 vs v2 vs scikit-learn's
    ``permutation_importance``, using F1 (classification) / Pearson correlation
    (regression).
  Table 3 -- Full PDP: v1 vs v2 vs scikit-learn (brute force, using woodelf's exact
    split-threshold grid as ``custom_values``) vs woodelf itself (skipped for
    classifiers, which it doesn't support). Scikit-learn's brute-force full PDP is
    infeasible to actually run on the large-tier datasets (one full-data predict per
    grid point), so it is estimated there via cost counting instead; woodelf and our
    own engines are fast closed-form algorithms and are always measured directly.

Every dataset in ``benchmarks/datasets.py`` is run through all three tables. The
"exact"-tier datasets (breast_cancer, california) are small enough that the brute-force
EFPI oracle and scikit-learn's brute-force PDP are actually run; the "estimate"-tier
datasets (miniboone, yearmsd) use cost-counting estimates for those two.

Usage:
    python -m benchmarks.run_benchmarks                     # all 4 datasets
    python -m benchmarks.run_benchmarks --only breast_cancer california
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks import datasets
from benchmarks.common import (
    estimate_naive_seconds, estimate_sklearn_pdp_seconds, exact_efpi_metric,
    machine_spec, max_abs_error, run_full_naive, sampled_fpi_metric,
    sklearn_fpi_scoring, time_fast, time_pdp, to_feature_frame, train_xgb,
)
from fastefpi.reference import SklearnReference

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)


# --------------------------------------------------------------------------- #
# Table 1: exact EFPI
# --------------------------------------------------------------------------- #
def bench_exact_efpi(name, model, X, y, task, tier, force_estimate_naive: bool = False) -> dict:
    metric = exact_efpi_metric(task)

    v1_seconds, v1_imp = time_fast(model, X, y, metric, approach="fast")
    v2_seconds, v2_imp = time_fast(model, X, y, metric, approach="path_sweep")
    v1_vs_v2 = max_abs_error(v1_imp, v2_imp)

    est_naive = estimate_naive_seconds(model, X, y, metric)
    measured_naive, v1_err, v2_err = None, float("nan"), float("nan")
    if tier == "exact" and not force_estimate_naive:
        measured_naive, naive_imp = run_full_naive(model, X, y, metric)
        v1_err = max_abs_error(v1_imp, naive_imp)
        v2_err = max_abs_error(v2_imp, naive_imp)
    naive_seconds = measured_naive if measured_naive is not None else est_naive

    return dict(
        dataset=name, task=task, n=X.shape[0], n_features=X.shape[1],
        v1_seconds=v1_seconds, v2_seconds=v2_seconds, naive_seconds=naive_seconds,
        naive_estimated=measured_naive is None,
        v1_speedup=naive_seconds / v1_seconds, v2_speedup=naive_seconds / v2_seconds,
        v1_max_abs_err=v1_err, v2_max_abs_err=v2_err, v1_vs_v2_max_abs_diff=v1_vs_v2,
    )


# --------------------------------------------------------------------------- #
# Table 2: sampled FPI, 5 repeats
# --------------------------------------------------------------------------- #
def bench_fpi_repeats(name, model, X, y, task, repetitions, seed) -> dict:
    metric = sampled_fpi_metric(task)

    v1_seconds, v1_imp = time_fast(model, X, y, metric, approach="fast",
                                    repetitions=repetitions, random_state=seed)
    v2_seconds, v2_imp = time_fast(model, X, y, metric, approach="path_sweep",
                                    repetitions=repetitions, random_state=seed)
    v1_vs_v2 = max_abs_error(v1_imp, v2_imp)

    scoring = sklearn_fpi_scoring(task)
    start = time.perf_counter()
    skl_imp = SklearnReference.permutation_importance(
        model, X, y, scoring=scoring, n_repeats=repetitions, random_state=seed
    )
    sklearn_seconds = time.perf_counter() - start
    skl_by_feature = {f: skl_imp[f] for f in range(len(skl_imp))}

    return dict(
        dataset=name, task=task, n=X.shape[0], n_features=X.shape[1],
        v1_seconds=v1_seconds, v2_seconds=v2_seconds, sklearn_seconds=sklearn_seconds,
        v1_vs_sklearn_gap=max_abs_error(v1_imp, skl_by_feature),
        v2_vs_sklearn_gap=max_abs_error(v2_imp, skl_by_feature),
        v1_vs_v2_max_abs_diff=v1_vs_v2,
    )


# --------------------------------------------------------------------------- #
# Table 3: full PDP
# --------------------------------------------------------------------------- #
def _pdp_curve_diff(features, evaluate_a, curve_b, grid_b) -> float:
    """max |curve diff|, offset-removed (shape only), over ``features`` (indices)."""
    worst = 0.0
    for f in features:
        grid = grid_b(f)
        cb = np.asarray(curve_b(f), dtype=np.float64).reshape(-1)
        ca = evaluate_a(f, grid)
        diff = (ca - ca[0]) - (cb - cb[0])
        worst = max(worst, float(np.max(np.abs(diff))))
    return worst


def bench_full_pdp(name, model, X_df, task, tier) -> dict:
    from woodelf.pdp import build_points_for_full_pdp, woodelf_pdp

    v1_seconds, v1_pdp = time_pdp(model, X_df, approach="fast")
    v2_seconds, v2_pdp = time_pdp(model, X_df, approach="path_sweep")
    v1_vs_v2 = max(
        float(np.max(np.abs(v1_pdp[f].values - v2_pdp[f].values))) for f in v1_pdp
    )

    feature_names = list(X_df.columns)
    name_to_index = {n: i for i, n in enumerate(feature_names)}
    threshold_points = build_points_for_full_pdp(X_df, model, as_df=False)  # unpadded
    feature_points = {
        name_to_index[f]: np.asarray(vals, dtype=np.float64)
        for f, vals in threshold_points.items() if len(vals) > 0
    }

    response_method = "predict_proba" if task == "binary" else "auto"

    if tier == "exact":
        start = time.perf_counter()
        skl_full = SklearnReference.full_pdp(model, X_df, feature_points, response_method=response_method)
        sklearn_seconds = time.perf_counter() - start
        v1_vs_sklearn = _pdp_curve_diff(
            sorted(feature_points),
            evaluate_a=lambda f, grid: v1_pdp[f].evaluate(grid),
            curve_b=lambda f: skl_full[f]["average"],
            grid_b=lambda f: np.asarray(skl_full[f]["grid_values"][0], dtype=np.float64),
        )
        sklearn_estimated = False
    else:
        sklearn_seconds = estimate_sklearn_pdp_seconds(
            model, X_df, feature_points, response_method=response_method
        )
        v1_vs_sklearn = float("nan")
        sklearn_estimated = True

    woodelf_seconds, v1_vs_woodelf = float("nan"), float("nan")
    if task != "binary":  # woodelf doesn't support classifiers
        start = time.perf_counter()
        woodelf_values, _woodelf_points = woodelf_pdp(model, X_df, full_pdp=True)
        woodelf_seconds = time.perf_counter() - start

        # woodelf pads every column to a common length; truncate back to the real
        # (unpadded) per-feature threshold count computed above. woodelf's grid point k
        # is exactly our engine's threshold[k] (the point where the feature is set to
        # that value), which under our "<" step convention is our values[k+1] -- NOT
        # values[k] and NOT PDPResult.evaluate(threshold[k]), which lands one bucket
        # short because woodelf's own re-derived threshold copy differs from ours in
        # the ~1e-7 ULPs, enough to flip which side of the boundary searchsorted lands
        # on. Comparing values[1:n+1] positionally sidesteps that boundary ambiguity
        # entirely (verified bit-for-bit, ~1e-15, against woodelf on a smoke test).
        worst = 0.0
        for f_name, f_idx in name_to_index.items():
            if f_idx not in feature_points:
                continue
            n_real = len(feature_points[f_idx])
            w_curve = np.asarray(woodelf_values[f_name], dtype=np.float64)[:n_real]
            our_curve = v1_pdp[f_idx].values[1: n_real + 1]
            diff = (our_curve - our_curve[0]) - (w_curve - w_curve[0])
            worst = max(worst, float(np.max(np.abs(diff))))
        v1_vs_woodelf = worst

    return dict(
        dataset=name, task=task, n=X_df.shape[0], n_features=X_df.shape[1],
        v1_seconds=v1_seconds, v2_seconds=v2_seconds, sklearn_seconds=sklearn_seconds,
        sklearn_estimated=sklearn_estimated, woodelf_seconds=woodelf_seconds,
        v1_vs_sklearn=v1_vs_sklearn, v1_vs_woodelf=v1_vs_woodelf, v1_vs_v2_max_abs_diff=v1_vs_v2,
    )


# --------------------------------------------------------------------------- #
# Printing / CSV
# --------------------------------------------------------------------------- #
def _print_row(row, fields, formats):
    print("".join(formats[f](row[f]) for f in fields))


def _print_table(title, rows, fields, formats):
    print(f"\n{title}")
    header = "".join(f"{f:>14s}" for f in fields)
    print(header)
    print("-" * len(header))
    for r in rows:
        _print_row(r, fields, formats)


def _append_row_csv(path, row, fields):
    """Append one row, writing the header only if the file doesn't exist yet.
    Appending immediately (rather than batching all rows to write once at the very
    end) means a crash/kill partway through a slow dataset (e.g. yearmsd/miniboone's
    "estimate"-tier cost-counting passes) doesn't lose already-computed rows from
    earlier datasets in this run -- and running separate ``--only`` invocations across
    sessions naturally accumulates into the same CSV."""
    is_new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if is_new:
            w.writeheader()
        w.writerow(row)


FMT_S = lambda v: f"{v:14.3f}"
FMT_X = lambda v: f"{v:13.0f}x"
FMT_E = lambda v: f"{v:14.2e}" if not np.isnan(v) else f"{'-':>14s}"
FMT_B = lambda v: f"{str(v):>14s}"
FMT_I = lambda v: f"{v:14d}"
FMT_STR = lambda v: f"{v:>14s}"

T1_FIELDS = ["dataset", "task", "n", "n_features", "v1_seconds", "v2_seconds",
             "naive_seconds", "naive_estimated", "v1_speedup", "v2_speedup",
             "v1_max_abs_err", "v2_max_abs_err", "v1_vs_v2_max_abs_diff"]
T1_FORMATS = {
    "dataset": FMT_STR, "task": FMT_STR, "n": FMT_I, "n_features": FMT_I,
    "v1_seconds": FMT_S, "v2_seconds": FMT_S, "naive_seconds": FMT_S,
    "naive_estimated": FMT_B, "v1_speedup": FMT_X, "v2_speedup": FMT_X,
    "v1_max_abs_err": FMT_E, "v2_max_abs_err": FMT_E, "v1_vs_v2_max_abs_diff": FMT_E,
}

T2_FIELDS = ["dataset", "task", "n", "n_features", "v1_seconds", "v2_seconds",
             "sklearn_seconds", "v1_vs_sklearn_gap", "v2_vs_sklearn_gap",
             "v1_vs_v2_max_abs_diff"]
T2_FORMATS = {
    "dataset": FMT_STR, "task": FMT_STR, "n": FMT_I, "n_features": FMT_I,
    "v1_seconds": FMT_S, "v2_seconds": FMT_S, "sklearn_seconds": FMT_S,
    "v1_vs_sklearn_gap": FMT_E, "v2_vs_sklearn_gap": FMT_E,
    "v1_vs_v2_max_abs_diff": FMT_E,
}

T3_FIELDS = ["dataset", "task", "n", "n_features", "v1_seconds", "v2_seconds",
             "sklearn_seconds", "sklearn_estimated", "woodelf_seconds",
             "v1_vs_sklearn", "v1_vs_woodelf", "v1_vs_v2_max_abs_diff"]
T3_FORMATS = {
    "dataset": FMT_STR, "task": FMT_STR, "n": FMT_I, "n_features": FMT_I,
    "v1_seconds": FMT_S, "v2_seconds": FMT_S, "sklearn_seconds": FMT_S,
    "sklearn_estimated": FMT_B, "woodelf_seconds": FMT_S,
    "v1_vs_sklearn": FMT_E, "v1_vs_woodelf": FMT_E, "v1_vs_v2_max_abs_diff": FMT_E,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", help="explicit dataset names")
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=5, help="FPI repetitions for table 2")
    p.add_argument("--fresh", action="store_true",
                   help="start the 3 CSVs from scratch instead of appending to existing ones")
    p.add_argument("--estimate-naive-for", nargs="*", default=[],
                   help="dataset names whose Table 1 naive EFPI is cost-counting "
                        "*estimated* instead of run exactly, even on an 'exact'-tier "
                        "dataset (e.g. california, whose real brute force takes ~4.7h)")
    p.add_argument("--naive-only", action="store_true",
                   help="skip v1/v2/table2/table3 entirely; just run and print the "
                        "exact brute-force naive EFPI (Table 1) for the requested "
                        "dataset(s) -- for a dedicated slow run (e.g. california's "
                        "~4.7h naive computation) decoupled from the rest")
    args = p.parse_args()

    names = args.only or list(datasets.REGISTRY)
    csv_paths = {
        1: RESULTS / "table1_exact_efpi.csv",
        2: RESULTS / "table2_fpi_repeats.csv",
        3: RESULTS / "table3_full_pdp.csv",
        "naive_only": RESULTS / "table1_naive_only.csv",
    }
    if args.fresh:
        for path in csv_paths.values():
            path.unlink(missing_ok=True)

    print(f"machine: {machine_spec()}")
    print(f"model: XGBoost, {args.trees} trees, depth {args.depth}\n")

    table1, table2, table3 = [], [], []
    for name in names:
        X, y, task = datasets.load(name)
        tier = datasets.REGISTRY[name][1]
        X_df = to_feature_frame(X)
        print(f"=== {name} ({task}, n={X.shape[0]}, F={X.shape[1]}, tier={tier}) ===")
        model = train_xgb(X_df, y, task, n_estimators=args.trees, max_depth=args.depth)

        if args.naive_only:
            metric = exact_efpi_metric(task)
            print(f"  running exact brute-force naive EFPI for {name} (this is the slow one)...")
            naive_seconds, naive_imp = run_full_naive(model, X_df, y, metric)
            row = dict(dataset=name, task=task, n=X_df.shape[0], n_features=X_df.shape[1],
                       naive_seconds=naive_seconds)
            print(f"  {name}: naive_seconds={naive_seconds:.3f}")
            print(f"  importance: {naive_imp}")
            _append_row_csv(csv_paths["naive_only"], row,
                             ["dataset", "task", "n", "n_features", "naive_seconds"])
            continue

        row1 = bench_exact_efpi(name, model, X_df, y, task, tier,
                                 force_estimate_naive=name in args.estimate_naive_for)
        table1.append(row1)
        _print_row(row1, T1_FIELDS, T1_FORMATS)
        _append_row_csv(csv_paths[1], row1, T1_FIELDS)

        row2 = bench_fpi_repeats(name, model, X_df, y, task, args.repeats, args.seed)
        table2.append(row2)
        _print_row(row2, T2_FIELDS, T2_FORMATS)
        _append_row_csv(csv_paths[2], row2, T2_FIELDS)

        row3 = bench_full_pdp(name, model, X_df, task, tier)
        table3.append(row3)
        _print_row(row3, T3_FIELDS, T3_FORMATS)
        _append_row_csv(csv_paths[3], row3, T3_FIELDS)

    if args.naive_only:
        print(f"\n  wrote {csv_paths['naive_only']}")
        return

    _print_table("Table 1: Exact EFPI", table1, T1_FIELDS, T1_FORMATS)
    print(f"  wrote {csv_paths[1]}")

    _print_table("Table 2: Sampled FPI (5 repeats)", table2, T2_FIELDS, T2_FORMATS)
    print(f"  wrote {csv_paths[2]}")

    _print_table("Table 3: Full PDP", table3, T3_FIELDS, T3_FORMATS)
    print(f"  wrote {csv_paths[3]}")


if __name__ == "__main__":
    main()
