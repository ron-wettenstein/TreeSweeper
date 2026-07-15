"""Table 2: the other two implemented tasks, timed against scikit-learn (the
baseline practitioners actually use) on binary-classification datasets.

  * PDP (classifier) vs ``sklearn.inspection.partial_dependence``. We produce a
    full-resolution PDP (every split point) plus the sigmoid link; sklearn produces
    a fixed grid. Agreement is measured by evaluating our step function at sklearn's
    grid and comparing the curves offset-removed (sklearn's PDP is not centered like
    ours, and only the shape is model-meaningful).
  * Sampled F1 EFPI vs ``sklearn.inspection.permutation_importance`` at the same
    ``n_repeats``. Both are randomized estimators with independent RNG streams, so
    agreement is convergent (loose), not exact -- we report the gap between the mean
    importances.

Runs on the binary classifier (HIGGS), subsampled to ``--max-rows`` so the sklearn
baseline is tractable (its brute PDP / permutation importance is what we are beating).

Usage:
    python -m benchmarks.run_sklearn                      # higgs, 200k-row subsample
    python -m benchmarks.run_sklearn --max-rows 500000 --repeats 10
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastefpi import F1, FastEFPI
from fastefpi.reference import SklearnReference
from benchmarks import datasets
from benchmarks.common import best_of, machine_spec, train_xgb

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)


def bench_pdp(model, X, grid_resolution, repeats, approach="fast"):
    fpi = FastEFPI(model, approach=approach)
    fpi.pdp(X)  # warmup
    fast_seconds = best_of(lambda: fpi.pdp(X), repeats)
    fast = fpi.pdp(X)

    features = sorted(fast)
    skl_seconds = best_of(
        lambda: SklearnReference.pdp(model, X, features, grid_resolution=grid_resolution), 1
    )
    skl = SklearnReference.pdp(model, X, features, grid_resolution=grid_resolution)

    # agreement: our step function at sklearn's grid, both offset-removed (curve shape)
    worst = 0.0
    for f in features:
        grid = np.asarray(skl[f]["grid_values"][0], dtype=np.float64)
        skl_curve = np.asarray(skl[f]["average"], dtype=np.float64).reshape(-1)
        ours = fast[f].evaluate(grid)
        diff = (ours - ours[0]) - (skl_curve - skl_curve[0])
        worst = max(worst, float(np.max(np.abs(diff))))
    return fast_seconds, skl_seconds, worst


def bench_sampled_f1(model, X, y, repeats, seed, approach="fast"):
    fpi = FastEFPI(model, approach=approach)
    fpi.permutation_importance(X, y, metric=F1(), repetitions=repeats, random_state=seed)  # warmup
    fast_seconds = best_of(
        lambda: fpi.permutation_importance(X, y, metric=F1(), repetitions=repeats, random_state=seed), 3
    )
    fast = fpi.permutation_importance(X, y, metric=F1(), repetitions=repeats, random_state=seed)

    skl_seconds = best_of(
        lambda: SklearnReference.permutation_importance(
            model, X, y, scoring="f1", n_repeats=repeats, random_state=seed), 1
    )
    skl = SklearnReference.permutation_importance(
        model, X, y, scoring="f1", n_repeats=repeats, random_state=seed)

    features = sorted(fast)
    gap = float(max(abs(fast[f] - skl[f]) for f in features))  # convergent, not exact
    return fast_seconds, skl_seconds, gap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=["higgs"])
    p.add_argument("--max-rows", type=int, default=200_000,
                   help="subsample rows for the sklearn comparison")
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--repeats", type=int, default=10, help="n_repeats for the sampled comparison")
    p.add_argument("--grid", type=int, default=100, help="sklearn PDP grid_resolution")
    p.add_argument("--pdp-repeats", type=int, default=3, help="timing repeats for our PDP")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--approach", default="fast",
                   choices=["auto", "fast", "path_sweep", "single_ensemble"],
                   help="FastEFPI engine to benchmark (default: fast)")
    args = p.parse_args()

    names = args.only

    print(f"machine: {machine_spec()}")
    print(f"model: XGBoost, {args.trees} trees, depth {args.depth} | "
          f"n_repeats={args.repeats}, grid={args.grid}, max_rows={args.max_rows}, "
          f"approach={args.approach}\n")
    header = (f"{'dataset':14s}{'task':21s}{'ours(s)':>10s}{'sklearn(s)':>12s}"
              f"{'speedup':>10s}{'agreement':>12s}")
    print(header); print("-" * len(header))

    rows = []
    for name in names:
        load_kwargs = {"max_rows": args.max_rows} if name == "higgs" else {}
        X, y, task = datasets.load(name, **load_kwargs)
        if task != "binary":
            continue  # both comparisons are on classifiers
        model = train_xgb(X, y, task, n_estimators=args.trees, max_depth=args.depth)

        f_pdp, s_pdp, agree_pdp = bench_pdp(model, X, args.grid, args.pdp_repeats,
                                            approach=args.approach)
        rows.append([name, "PDP (classifier)", f_pdp, s_pdp, s_pdp / f_pdp, agree_pdp])
        print(f"{name:14s}{'PDP (classifier)':21s}{f_pdp:>10.3f}{s_pdp:>12.3f}"
              f"{s_pdp / f_pdp:>9.1f}x{agree_pdp:>12.1e}")

        f_f1, s_f1, gap_f1 = bench_sampled_f1(model, X, y, args.repeats, args.seed,
                                              approach=args.approach)
        rows.append([name, "sampled F1 EFPI", f_f1, s_f1, s_f1 / f_f1, gap_f1])
        print(f"{name:14s}{'sampled F1 EFPI':21s}{f_f1:>10.3f}{s_f1:>12.3f}"
              f"{s_f1 / f_f1:>9.1f}x{gap_f1:>12.1e}")

    out = RESULTS / "sklearn_tasks.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "task", "ours_seconds", "sklearn_seconds", "speedup",
                    "agreement"])
        for r in rows:
            w.writerow([r[0], r[1], f"{r[2]:.6f}", f"{r[3]:.6f}", f"{r[4]:.3f}", f"{r[5]:.3e}"])
    print(f"\nagreement: PDP = max |curve diff| (offset-removed, prob units); "
          f"F1 = max |mean-importance gap| (convergent). wrote {out}")


if __name__ == "__main__":
    main()
