"""Peak RAM usage of our own engines (v1 "fast" / v2 "path_sweep"), on the same
datasets and same three tasks as ``run_benchmarks.py`` -- but measuring memory
instead of wall-clock time. Naive brute force / scikit-learn / woodelf are not
measured here; this script is only about our own engines' memory footprint.

Why subprocesses: most of the interesting memory lives in C/C++ extensions (XGBoost,
treelite GTIL, numba's JIT-compiled kernels), which Python-level tools like
``tracemalloc`` can't see (they only track Python object allocations). Instead each
(dataset, table, approach) triple runs in its own fresh subprocess, and we read the
OS-tracked peak RSS right after it finishes (``ru_maxrss`` on Linux -- the peak RSS
the kernel has recorded for that process since it started, precise and not subject to
polling-interval sampling gaps).
Subprocess isolation also matters for *correctness*: Python (and Linux's allocator)
essentially never return freed memory to the OS, so measuring a second task in the same
process would see a peak inflated by the first task, not its own.

Two numbers per (dataset, table, approach): ``peak_mb`` (the process's total peak --
data load + model train + the one treesweeper call, including numba's one-time JIT
compile for path_sweep on its first use) and ``baseline_mb`` (peak right after data
load + model train, before touching treesweeper at all). ``delta_mb = peak - baseline``
approximates the engine call's own incremental contribution.

Usage:
    python -m benchmarks.run_ram_benchmarks                     # all 4 datasets
    python -m benchmarks.run_ram_benchmarks --only breast_cancer california
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks import datasets
from benchmarks.common import (
    exact_efpi_metric, machine_spec, sampled_fpi_metric, to_feature_frame, train_xgb,
)

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)

TABLE_NAMES = {1: "Exact EFPI", 2: "Sampled FPI (5 repeats)", 3: "Full PDP"}


def _peak_mb(proc) -> float:
    """OS-tracked peak RSS in MB. Uses psutil's Windows-only ``peak_wset`` when it is
    present; on Linux/macOS reads the kernel's peak counter through
    ``resource.getrusage`` (``ru_maxrss``). Both are running maxima over the process
    lifetime, so -- because each measurement runs in its own fresh subprocess -- they
    capture transient peaks (e.g. the O(nTK) repeats cache, freed before the call
    returns) that a plain current-RSS reading would miss. Only if neither peak counter
    is reachable do we fall back to current RSS, which understates the true peak."""
    mem = proc.memory_info()
    peak_bytes = getattr(mem, "peak_wset", None)
    if peak_bytes is None:
        try:
            import resource
            ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # ru_maxrss units: bytes on macOS, kilobytes on Linux.
            peak_bytes = ru_maxrss if sys.platform == "darwin" else ru_maxrss * 1024
        except Exception:
            peak_bytes = mem.rss
    return peak_bytes / 1e6


# --------------------------------------------------------------------------- #
# Subprocess worker: runs ONE (dataset, table, approach) combination in a fresh
# process so its peak-RSS reading can't be contaminated by any other measurement.
# --------------------------------------------------------------------------- #
def _measure_worker(dataset_name, table_id, approach, trees, depth, seed, repeats, queue):
    try:
        import psutil
        from treesweeper import FastEFPI

        proc = psutil.Process(os.getpid())
        X, y, task = datasets.load(dataset_name)
        X_df = to_feature_frame(X)
        model = train_xgb(X_df, y, task, n_estimators=trees, max_depth=depth)
        baseline_mb = _peak_mb(proc)

        fpi = FastEFPI(model, approach=approach)
        if table_id == 1:
            fpi.permutation_importance(X_df, y, metric=exact_efpi_metric(task))
        elif table_id == 2:
            fpi.permutation_importance(X_df, y, metric=sampled_fpi_metric(task),
                                        repetitions=repeats, random_state=seed)
        elif table_id == 3:
            fpi.pdp(X_df)
        else:
            raise ValueError(f"unknown table_id {table_id!r}")

        queue.put(dict(status="ok", task=task, n=int(X_df.shape[0]), n_features=int(X_df.shape[1]),
                        baseline_mb=baseline_mb, peak_mb=_peak_mb(proc)))
    except Exception as e:
        queue.put(dict(status="error", error=f"{type(e).__name__}: {e}",
                        traceback=traceback.format_exc()))


def _measure(dataset_name, table_id, approach, trees, depth, seed, repeats) -> dict:
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    p = ctx.Process(
        target=_measure_worker,
        args=(dataset_name, table_id, approach, trees, depth, seed, repeats, queue),
    )
    p.start()
    p.join()  # the child only exits after queue.put(), so join first avoids a hang
    if queue.empty():
        raise RuntimeError(
            f"{dataset_name} table{table_id} {approach}: subprocess exited "
            f"without a result (exit code {p.exitcode})"
        )
    result = queue.get()
    if result["status"] == "error":
        raise RuntimeError(
            f"{dataset_name} table{table_id} {approach}: {result['error']}\n{result['traceback']}"
        )
    return result


def bench_ram_table(name, table_id, trees, depth, seed, repeats) -> dict:
    v1 = _measure(name, table_id, "fast", trees, depth, seed, repeats)
    v2 = _measure(name, table_id, "path_sweep", trees, depth, seed, repeats)
    return dict(
        dataset=name, task=v1["task"], n=v1["n"], n_features=v1["n_features"],
        v1_baseline_mb=v1["baseline_mb"], v1_peak_mb=v1["peak_mb"],
        v1_delta_mb=v1["peak_mb"] - v1["baseline_mb"],
        v2_baseline_mb=v2["baseline_mb"], v2_peak_mb=v2["peak_mb"],
        v2_delta_mb=v2["peak_mb"] - v2["baseline_mb"],
    )


# --------------------------------------------------------------------------- #
# Printing / CSV
# --------------------------------------------------------------------------- #
FIELDS = ["dataset", "task", "n", "n_features",
          "v1_baseline_mb", "v1_peak_mb", "v1_delta_mb",
          "v2_baseline_mb", "v2_peak_mb", "v2_delta_mb"]
FORMATS = {
    "dataset": lambda v: f"{v:>14s}", "task": lambda v: f"{v:>14s}",
    "n": lambda v: f"{v:14d}", "n_features": lambda v: f"{v:14d}",
    "v1_baseline_mb": lambda v: f"{v:14.1f}", "v1_peak_mb": lambda v: f"{v:14.1f}",
    "v1_delta_mb": lambda v: f"{v:14.1f}",
    "v2_baseline_mb": lambda v: f"{v:14.1f}", "v2_peak_mb": lambda v: f"{v:14.1f}",
    "v2_delta_mb": lambda v: f"{v:14.1f}",
}


def _print_row(row):
    print("".join(FORMATS[f](row[f]) for f in FIELDS))


def _print_table(title, rows):
    print(f"\n{title}")
    header = "".join(f"{f:>14s}" for f in FIELDS)
    print(header)
    print("-" * len(header))
    for r in rows:
        _print_row(r)


def _append_row_csv(path, row):
    is_new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if is_new:
            w.writeheader()
        w.writerow(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", help="explicit dataset names")
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=5, help="FPI repetitions for table 2")
    p.add_argument("--fresh", action="store_true",
                   help="start the 3 CSVs from scratch instead of appending to existing ones")
    p.add_argument("--tables", type=int, nargs="*", choices=[1, 2, 3], default=[1, 2, 3],
                   help="which table(s) to run (default: all 3) -- e.g. to resume just "
                        "the one table left over from an interrupted run, without "
                        "re-running (and duplicating) the ones that already finished")
    args = p.parse_args()

    names = args.only or list(datasets.REGISTRY)
    csv_paths = {
        1: RESULTS / "ram_table1_exact_efpi.csv",
        2: RESULTS / "ram_table2_fpi_repeats.csv",
        3: RESULTS / "ram_table3_full_pdp.csv",
    }
    if args.fresh:
        for path in csv_paths.values():
            path.unlink(missing_ok=True)

    print(f"machine: {machine_spec()}")
    print(f"model: XGBoost, {args.trees} trees, depth {args.depth}")
    print("peak_mb = OS peak RSS at that point (data load + model train + treesweeper call, "
          "cold process); delta_mb = peak_mb - baseline_mb (the treesweeper call's own contribution)\n")

    tables = {table_id: [] for table_id in args.tables}
    for name in names:
        print(f"=== {name} ===")
        for table_id in args.tables:
            row = bench_ram_table(name, table_id, args.trees, args.depth, args.seed, args.repeats)
            tables[table_id].append(row)
            _print_row(row)
            _append_row_csv(csv_paths[table_id], row)

    for table_id in args.tables:
        _print_table(f"Table {table_id}: {TABLE_NAMES[table_id]} (peak RAM, MB)", tables[table_id])
        print(f"  wrote {csv_paths[table_id]}")


if __name__ == "__main__":
    main()
