"""Three cross-dataset comparison tables, one XGBoost model per dataset shared
across all three:

  Table 1 -- Exact EFPI: treesweeper "fast" (v1) vs "path_sweep" (v2) vs brute-force
    naive, using R2 (regression) / Accuracy (classification). A companion Table 1b
    (``table1b_efpi_estimation.csv``) carries the detail behind each naive baseline --
    the per-unit costs and operation count that produce its lower-bound estimate, plus
    the measured time and validation gap where the real brute force ran -- so the main
    table stays lean.
  Table 2 -- Sampled FPI, 5 repeats: v1 vs v2 vs scikit-learn's
    ``permutation_importance``, using F1 (classification) / Pearson correlation
    (regression).
  Table 3 -- Full PDP: v1 vs v2 vs scikit-learn (brute force, using woodelf's exact
    split-threshold grid as ``custom_values``) vs woodelf itself (skipped for
    classifiers, which it doesn't support). Our own engines and woodelf are fast
    closed-form algorithms and are always measured; scikit-learn's brute-force full
    PDP (one full-data predict per grid point) is measured too, but on the two large
    datasets it is slow, so it is skipped unless ``--run_slow_naive_approaches``.

Every dataset in ``benchmarks/datasets.py`` is run through all three tables. Two
brute-force reference measurements are slow enough to gate behind
``--run_slow_naive_approaches`` (which turns on all three of them):
  * Table 1 naive EFPI on california (real O(n^2) brute force, ~4.7h) -- otherwise a
    cost-counting *estimate* is reported instead;
  * Table 3 sklearn brute-force PDP on miniboone and yearmsd -- otherwise skipped
    (the sklearn column is left blank; v1/v2/woodelf are still measured).
Everything else (the fast engines, small-dataset references) is always run for real.

Usage:
    python -m benchmarks.run_benchmarks                          # fast: all 4 datasets,
                                                                 #   slow refs skipped/estimated
    python -m benchmarks.run_benchmarks --run_slow_naive_approaches   # + the 3 slow refs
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
    estimate_naive_seconds, exact_efpi_metric, machine_spec, max_abs_error,
    run_full_naive, sampled_fpi_metric, sklearn_fpi_scoring, time_fast, time_pdp,
    to_feature_frame, train_xgb,
)
from treesweeper.reference import SklearnReference

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)


# --------------------------------------------------------------------------- #
# Table 1: exact EFPI
# --------------------------------------------------------------------------- #
def bench_exact_efpi(name, model, X, y, task, naive_mode, run_slow) -> dict:
    metric = exact_efpi_metric(task)

    v1_seconds, v1_imp = time_fast(model, X, y, metric, approach="fast")
    v2_seconds, v2_imp = time_fast(model, X, y, metric, approach="path_sweep")
    v1_vs_v2 = max_abs_error(v1_imp, v2_imp)

    # The cost-counting lower-bound estimate is cheap, so always compute it (it feeds
    # the companion estimation table and is the reported baseline whenever the real
    # brute force isn't run).
    est = estimate_naive_seconds(model, X, y, metric)

    run_real_naive = naive_mode == "run" or (naive_mode == "slow" and run_slow)
    measured_naive, v1_err, v2_err = None, float("nan"), float("nan")
    if run_real_naive:
        measured_naive, naive_imp = run_full_naive(model, X, y, metric)
        v1_err = max_abs_error(v1_imp, naive_imp)
        v2_err = max_abs_error(v2_imp, naive_imp)

    naive_seconds = measured_naive if measured_naive is not None else est.seconds
    # validation gap: how far the (lower-bound) estimate undershoots the real time.
    # >= 1 by construction; only defined where we actually ran the brute force.
    naive_validation_ratio = (measured_naive / est.seconds
                              if measured_naive is not None else float("nan"))

    # One row dict feeds both the main Table 1 (T1_FIELDS) and the companion
    # estimation Table 1b (TE_FIELDS); each CSV/print picks out just its own columns.
    return dict(
        dataset=name, task=task, n=X.shape[0], n_features=X.shape[1],
        v1_seconds=v1_seconds, v2_seconds=v2_seconds, naive_seconds=naive_seconds,
        naive_estimated=measured_naive is None,
        v1_speedup=naive_seconds / v1_seconds, v2_speedup=naive_seconds / v2_seconds,
        v1_max_abs_err=v1_err, v2_max_abs_err=v2_err, v1_vs_v2_max_abs_diff=v1_vs_v2,
        # estimation-detail columns (Table 1b):
        n_active=est.n_active, t_predict=est.t_predict, t_metric=est.t_metric,
        est_naive_seconds=est.seconds,
        measured_naive_seconds=(measured_naive if measured_naive is not None else float("nan")),
        naive_validation_ratio=naive_validation_ratio,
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


def bench_full_pdp(name, model, X_df, task, pdp_mode, run_slow) -> dict:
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

    # scikit-learn's brute-force full PDP (one full-data predict per grid point) is run
    # for real when feasible; on the large datasets it is slow, so it is skipped unless
    # --run_slow_naive_approaches. There is no cost-counting estimate any more.
    run_sklearn = pdp_mode == "run" or (pdp_mode == "slow" and run_slow)
    if run_sklearn:
        start = time.perf_counter()
        skl_full = SklearnReference.full_pdp(model, X_df, feature_points, response_method=response_method)
        sklearn_seconds = time.perf_counter() - start
        v1_vs_sklearn = _pdp_curve_diff(
            sorted(feature_points),
            evaluate_a=lambda f, grid: v1_pdp[f].evaluate(grid),
            curve_b=lambda f: skl_full[f]["average"],
            grid_b=lambda f: np.asarray(skl_full[f]["grid_values"][0], dtype=np.float64),
        )
    else:
        sklearn_seconds, v1_vs_sklearn = float("nan"), float("nan")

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
        sklearn_skipped=not run_sklearn, woodelf_seconds=woodelf_seconds,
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


def _print_estimation_table(rows):
    """Companion to Table 1: how each naive-EFPI baseline was estimated (kept out of
    the main table so it stays readable). Shows the measured per-unit costs, the exact
    operation count, the resulting lower-bound estimate, and -- where the real brute
    force ran -- the measured time and the validation gap (measured / estimate)."""
    _print_table(
        "Table 1b: EFPI brute-force estimation "
        "(est_naive_seconds = n * n_active * (t_predict + t_metric), a lower bound)",
        rows, TE_FIELDS, TE_FORMATS,
    )
    validated = [r for r in rows if not r["naive_estimated"]]
    if validated:
        ratios = [r["naive_validation_ratio"] for r in validated]
        names = ", ".join(r["dataset"] for r in validated)
        print(f"  validated on {names}: the real brute force is "
              f"{min(ratios):.2f}x-{max(ratios):.2f}x the estimate, confirming the "
              f"estimate is a lower bound (so every reported speedup is conservative).")
    else:
        print("  (no dataset ran the real brute force this run, so there is no "
              "validation gap; pass --run_slow_naive_approaches to validate on california.)")


def _append_row_csv(path, row, fields):
    """Append one row, writing the header only if the file doesn't exist yet.
    Appending immediately (rather than batching all rows to write once at the very
    end) means a crash/kill partway through a slow dataset (e.g. a
    ``--run_slow_naive_approaches`` brute-force pass) doesn't lose already-computed
    rows from earlier datasets in this run -- and running separate ``--only``
    invocations across sessions naturally accumulates into the same CSV."""
    is_new = not path.exists()
    with open(path, "a", newline="") as fh:
        # extrasaction="ignore": a row dict may carry more keys than this CSV's
        # ``fields`` (e.g. the Table 1 row also carries the Table 1b estimation columns).
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if is_new:
            w.writeheader()
        w.writerow(row)


FMT_S = lambda v: f"{v:14.3f}"
FMT_S6 = lambda v: f"{v:14.6f}"
FMT_X = lambda v: f"{v:13.0f}x"
FMT_E = lambda v: f"{v:14.2e}" if not np.isnan(v) else f"{'-':>14s}"
FMT_R = lambda v: f"{v:14.3f}" if not np.isnan(v) else f"{'-':>14s}"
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

# Table 1b: estimation detail behind each Table 1 naive-EFPI baseline (own table so
# the main results table stays lean). Shares Table 1's row dicts.
TE_FIELDS = ["dataset", "n", "n_features", "n_active", "t_predict", "t_metric",
             "est_naive_seconds", "measured_naive_seconds", "naive_validation_ratio"]
TE_FORMATS = {
    "dataset": FMT_STR, "n": FMT_I, "n_features": FMT_I, "n_active": FMT_I,
    "t_predict": FMT_S6, "t_metric": FMT_S6, "est_naive_seconds": FMT_S,
    "measured_naive_seconds": FMT_R, "naive_validation_ratio": FMT_R,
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
             "sklearn_seconds", "sklearn_skipped", "woodelf_seconds",
             "v1_vs_sklearn", "v1_vs_woodelf", "v1_vs_v2_max_abs_diff"]
T3_FORMATS = {
    "dataset": FMT_STR, "task": FMT_STR, "n": FMT_I, "n_features": FMT_I,
    "v1_seconds": FMT_S, "v2_seconds": FMT_S, "sklearn_seconds": FMT_S,
    "sklearn_skipped": FMT_B, "woodelf_seconds": FMT_S,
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
                   help="start the output CSVs from scratch instead of appending to existing ones")
    p.add_argument("--run_slow_naive_approaches", action="store_true",
                   help="also run the 3 slow brute-force references: Table 1 naive EFPI "
                        "on california (~4.7h; otherwise cost-counting estimated) and "
                        "Table 3 sklearn full PDP on miniboone + yearmsd (otherwise "
                        "skipped). The fast engines and small-dataset references are "
                        "always run either way.")
    args = p.parse_args()

    names = args.only or list(datasets.REGISTRY)
    csv_paths = {
        1: RESULTS / "table1_exact_efpi.csv",
        2: RESULTS / "table2_fpi_repeats.csv",
        3: RESULTS / "table3_full_pdp.csv",
        "est": RESULTS / "table1b_efpi_estimation.csv",
    }
    if args.fresh:
        for path in csv_paths.values():
            path.unlink(missing_ok=True)

    print(f"machine: {machine_spec()}")
    print(f"model: XGBoost, {args.trees} trees, depth {args.depth}")
    print(f"slow brute-force references: {'ON' if args.run_slow_naive_approaches else 'OFF'} "
          f"(--run_slow_naive_approaches)\n")

    table1, table2, table3 = [], [], []
    for name in names:
        X, y, task = datasets.load(name)
        naive_mode = datasets.naive_efpi_mode(name)
        pdp_mode = datasets.pdp_mode(name)
        X_df = to_feature_frame(X)
        print(f"=== {name} ({task}, n={X.shape[0]}, F={X.shape[1]}, "
              f"naive_efpi={naive_mode}, pdp={pdp_mode}) ===")
        model = train_xgb(X_df, y, task, n_estimators=args.trees, max_depth=args.depth)

        # Each dataset streams all three tables' rows as it finishes. The three rows have
        # different columns, so each is printed with its own labeled header (via
        # _print_table on the single row) rather than as a bare, unlabeled line.
        row1 = bench_exact_efpi(name, model, X_df, y, task, naive_mode,
                                 run_slow=args.run_slow_naive_approaches)
        table1.append(row1)
        _print_table("Table 1: Exact EFPI", [row1], T1_FIELDS, T1_FORMATS)
        _append_row_csv(csv_paths[1], row1, T1_FIELDS)
        _append_row_csv(csv_paths["est"], row1, TE_FIELDS)  # same row, estimation columns

        row2 = bench_fpi_repeats(name, model, X_df, y, task, args.repeats, args.seed)
        table2.append(row2)
        _print_table("Table 2: Sampled FPI (5 repeats)", [row2], T2_FIELDS, T2_FORMATS)
        _append_row_csv(csv_paths[2], row2, T2_FIELDS)

        row3 = bench_full_pdp(name, model, X_df, task, pdp_mode,
                               run_slow=args.run_slow_naive_approaches)
        table3.append(row3)
        _print_table("Table 3: Full PDP", [row3], T3_FIELDS, T3_FORMATS)
        _append_row_csv(csv_paths[3], row3, T3_FIELDS)

    _print_table("Table 1: Exact EFPI", table1, T1_FIELDS, T1_FORMATS)
    print(f"  wrote {csv_paths[1]}")

    _print_table("Table 2: Sampled FPI (5 repeats)", table2, T2_FIELDS, T2_FORMATS)
    print(f"  wrote {csv_paths[2]}")

    _print_table("Table 3: Full PDP", table3, T3_FIELDS, T3_FORMATS)
    print(f"  wrote {csv_paths[3]}")

    _print_estimation_table(table1)
    print(f"  wrote {csv_paths['est']}")


if __name__ == "__main__":
    main()
