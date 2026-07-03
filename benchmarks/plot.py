"""Render the depth figure from the scaling CSV (run ``run_scaling.py`` first).

  results/scaling_depth.png -- speedup vs tree depth (LightGBM)
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def _read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def plot_scaling_depth():
    rows = _read(RESULTS / "scaling_depth.csv")
    depth = np.array([int(r["max_depth"]) for r in rows])
    speedup = np.array([float(r["speedup"]) for r in rows])

    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot(depth, speedup, "o-", color="C0")
    ax.set_yscale("log")
    ax.set_xlabel("tree depth")
    ax.set_ylabel("speedup (×)")
    ax.set_title("Speedup vs tree depth (LightGBM)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    fig.tight_layout()
    out = RESULTS / "scaling_depth.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def main():
    if (RESULTS / "scaling_depth.csv").exists():
        plot_scaling_depth()


if __name__ == "__main__":
    main()
