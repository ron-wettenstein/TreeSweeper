"""Depth experiment on real data: how the EFPI runtime scales with tree depth, per
engine, on california + miniboone.

  * datasets: california (regression), miniboone (binary).
  * engines:  both measured at every depth {3, 6, 9, 12, 15, 20, 30}.
      - v1 / "fast" (GTIL sweep): scales much worse with depth, so its deep points
        (esp. miniboone d20/d30) are the slow part of the run -- but they are measured.
      - v2 / "path_sweep" (compiled per-row sweep).
  * models:   LightGBM, 10 trees, leaf budget tied to the depth ("any # leaves":
      num_leaves = 2**depth - 1), so trees grow as complex as the depth (and the
      data) allow.

Runtime is a single measured ``permutation_importance`` call (warmed up first), using
R2 (regression) / Accuracy (classification) as the metric.

Output:
  * ``results/depth_runtime.csv``       -- tidy, one row per dataset x engine x depth;
  * ``results/depth_runtime_table.csv`` -- the runtime table printed to the console,
    columns ``dataset, v1/v2, 3, 6, 9, 12, 15, 20, 30``. (A depth is only NaN if you
    restrict an engine's depths via the flags below.)
  * ``results/depth_leaves_table.csv``  -- the companion leaves table: average leaves
    per tree, one row per dataset, one column per depth.

Everything is printed to the screen as it runs (flushed per line).

Usage:
    python -m benchmarks.run_depth_scaling
    python -m benchmarks.run_depth_scaling --only california --v1-depths 3 6 9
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
    exact_efpi_metric, machine_spec, time_fast, to_feature_frame, train_lgb,
)

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)

DATASET_NAMES = ["california", "miniboone"]
# Both engines are measured over the full depth grid (v1 included at every depth).
DEFAULT_DEPTHS = [3, 6, 9, 12, 15, 20, 30]
DEFAULT_V2_DEPTHS = DEFAULT_DEPTHS
DEFAULT_V1_DEPTHS = DEFAULT_DEPTHS


def _mean_leaves(model) -> float:
    """Mean realized leaf count per tree (LightGBM), so the CSV records the *actual*
    tree complexity -- which saturates below 2**depth once depth outgrows what the
    data supports."""
    tree_info = model.booster_.dump_model()["tree_info"]
    return float(np.mean([t["num_leaves"] for t in tree_info]))


def run_experiment(dataset_names, engines, n_trees, seed):
    """``engines`` is a list of ``(label, approach, depths)``. Returns
    ``results[(dataset, label)] = {depth: seconds}``, ``leaves[(dataset, depth)] =
    mean leaves`` (engine-independent), the tidy rows, and the sorted union of all
    depths (the table's columns)."""
    results = {}
    leaves = {}
    tidy_rows = []
    all_depths = sorted({d for _label, _approach, depths in engines for d in depths})
    for name in dataset_names:
        X, y, task = datasets.load(name)
        X_df = to_feature_frame(X)
        metric = exact_efpi_metric(task)
        print(f"\n=== {name} ({task}, n={X.shape[0]}, F={X.shape[1]}) ===", flush=True)
        for label, approach, depths in engines:
            results[(name, label)] = {}
            for depth in depths:
                model = train_lgb(X_df, y, task, n_estimators=n_trees, max_depth=depth,
                                  seed=seed, num_leaves=None)
                mean_leaves = _mean_leaves(model)
                leaves[(name, depth)] = mean_leaves  # same model per depth for every engine
                seconds, _imp = time_fast(model, X_df, y, metric, approach=approach)
                results[(name, label)][depth] = seconds
                tidy_rows.append(dict(
                    dataset=name, task=task, engine=label, approach=approach,
                    depth=depth, n_trees=n_trees, n=int(X.shape[0]),
                    n_features=int(X.shape[1]), mean_leaves=mean_leaves, seconds=seconds,
                ))
                print(f"  {label}  depth={depth:>2d}  mean_leaves={mean_leaves:>7.1f}  "
                      f"{label}_efpi={seconds:8.3f}s", flush=True)
    return results, leaves, tidy_rows, all_depths


# --------------------------------------------------------------------------- #
# Output tables (both keyed by depth columns): runtime [dataset, v1/v2, ...] and
# leaves [dataset, ...]
# --------------------------------------------------------------------------- #
def _results_table(results, dataset_names, engines, all_depths):
    header = ["dataset", "v1/v2", *[str(d) for d in all_depths]]
    rows = []
    for name in dataset_names:
        for label, _approach, _depths in engines:
            cells = [
                f"{results[(name, label)][d]:.3f}" if d in results[(name, label)] else "NaN"
                for d in all_depths
            ]
            rows.append([name, label, *cells])
    return header, rows


def _leaves_table(leaves, dataset_names, all_depths):
    header = ["dataset", *[str(d) for d in all_depths]]
    rows = []
    for name in dataset_names:
        cells = [
            f"{leaves[(name, d)]:.0f}" if (name, d) in leaves else "NaN"
            for d in all_depths
        ]
        rows.append([name, *cells])
    return header, rows


def _print_table(title, header, rows):
    widths = [max(12, len(header[0]))] + [10] * (len(header) - 1)
    print(f"\n{title}", flush=True)
    line = "".join(f"{str(c):>{w}s}" for c, w in zip(header, widths))
    print(line, flush=True)
    print("-" * len(line), flush=True)
    for row in rows:
        print("".join(f"{str(c):>{w}s}" for c, w in zip(row, widths)), flush=True)


def _write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", help="explicit dataset names (default: both)")
    p.add_argument("--v2-depths", type=int, nargs="*", default=DEFAULT_V2_DEPTHS)
    p.add_argument("--v1-depths", type=int, nargs="*", default=DEFAULT_V1_DEPTHS)
    p.add_argument("--trees", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    dataset_names = args.only or DATASET_NAMES
    engines = [  # order fixes the row/line order: v1 then v2 per dataset
        ("v1", "fast", args.v1_depths),
        ("v2", "path_sweep", args.v2_depths),
    ]

    print(f"machine: {machine_spec()}", flush=True)
    print(f"model: LightGBM, {args.trees} trees; "
          f"v2 depths={args.v2_depths}; v1 depths={args.v1_depths}", flush=True)

    results, leaves, tidy_rows, all_depths = run_experiment(
        dataset_names, engines, args.trees, args.seed
    )

    # tidy CSV (one row per dataset x engine x depth)
    tidy_fields = ["dataset", "task", "engine", "approach", "depth", "n_trees", "n",
                   "n_features", "mean_leaves", "seconds"]
    tidy_path = RESULTS / "depth_runtime.csv"
    with open(tidy_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tidy_fields)
        w.writeheader()
        w.writerows(tidy_rows)

    # paper-layout tables: runtime (dataset, v1/v2, <depths>) and leaves (dataset, <depths>)
    runtime_header, runtime_rows = _results_table(results, dataset_names, engines, all_depths)
    _print_table("Depth experiment: EFPI runtime (seconds)", runtime_header, runtime_rows)
    runtime_path = RESULTS / "depth_runtime_table.csv"
    _write_csv(runtime_path, runtime_header, runtime_rows)

    leaves_header, leaves_rows = _leaves_table(leaves, dataset_names, all_depths)
    _print_table("Depth experiment: avg leaves per tree", leaves_header, leaves_rows)
    leaves_path = RESULTS / "depth_leaves_table.csv"
    _write_csv(leaves_path, leaves_header, leaves_rows)

    print(f"\n  wrote {tidy_path}", flush=True)
    print(f"  wrote {runtime_path}", flush=True)
    print(f"  wrote {leaves_path}", flush=True)


if __name__ == "__main__":
    main()
