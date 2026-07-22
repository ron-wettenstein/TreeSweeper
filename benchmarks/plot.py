"""Render the depth figure from the depth-experiment CSV (run ``run_scaling.py`` first).

  results/depth_runtime.png -- EFPI runtime vs tree depth, one panel per dataset
  (California, MiniBooNE), one line per engine (v1 "fast" vs v2 "path_sweep"). v1 has
  fewer points (it is only measured up to depth 15).
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"


def _read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def plot_depth_runtime():
    rows = _read(RESULTS / "depth_runtime.csv")

    # (dataset, engine) -> sorted [(depth, seconds), ...]
    series = defaultdict(list)
    for r in rows:
        series[(r["dataset"], r["engine"])].append((int(r["depth"]), float(r["seconds"])))
    for key in series:
        series[key].sort()

    datasets_in_order = list(dict.fromkeys(r["dataset"] for r in rows))
    engines = list(dict.fromkeys(r["engine"] for r in rows))
    colors = {eng: f"C{i}" for i, eng in enumerate(engines)}

    fig, axes = plt.subplots(1, len(datasets_in_order),
                             figsize=(5 * len(datasets_in_order), 3.8), squeeze=False)
    for ax, dataset in zip(axes[0], datasets_in_order):
        for engine in engines:
            points = series.get((dataset, engine))
            if not points:
                continue
            depths = [d for d, _s in points]
            seconds = [s for _d, s in points]
            ax.plot(depths, seconds, "o-", color=colors[engine], label=engine)
        ax.set_xlabel("tree depth")
        ax.set_ylabel("EFPI runtime (s)")
        ax.set_title(dataset)
        ax.grid(True, ls=":", alpha=0.4)
        ax.legend(title="engine")
    fig.suptitle("EFPI runtime vs tree depth (v1 'fast' vs v2 'path_sweep')")
    fig.tight_layout()
    out = RESULTS / "depth_runtime.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def main():
    if (RESULTS / "depth_runtime.csv").exists():
        plot_depth_runtime()
    else:
        print("results/depth_runtime.csv not found -- run `python -m benchmarks.run_scaling` first")


if __name__ == "__main__":
    main()
