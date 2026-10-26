"""Figure: scikit-learn's *sampled* permutation importance converges to our *exact*
expectation.

For one California-Housing feature (default AveRooms = average rooms, i.e. house size)
we run ``sklearn.inspection.permutation_importance``; the estimate after k repeats is
the running mean of its per-repeat R2 drops. Overlaid is our closed-form expected FPI
as a horizontal reference line. The sampled curve wiggles and settles onto it -- the
whole point of "expected" FPI, against the recognized baseline.

Uses a **LightGBM** model: it is natively float64, so our backend reproduces its
predictions exactly (bit-for-bit) and sklearn scores the very same function -- the
sampled estimate converges onto our exact value with no precision subtlety at all.

Usage:
    python -m benchmarks.plot_convergence
    python -m benchmarks.plot_convergence --feature MedInc --repeats 200
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from treesweeper import FastEFPI, R2
from benchmarks import datasets
from benchmarks.common import machine_spec, train_lgb

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)

CALIFORNIA_FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
                       "Population", "AveOccup", "Latitude", "Longitude"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature", default="AveRooms", choices=CALIFORNIA_FEATURES)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    feature_index = CALIFORNIA_FEATURES.index(args.feature)
    print(f"machine: {machine_spec()}")

    X, y, task = datasets.load_california()
    model = train_lgb(X, y, task, n_estimators=args.trees, max_depth=args.depth, seed=args.seed)

    fpi = FastEFPI(model, approach="fast")
    metric = R2()

    # our exact expected FPI (closed form, no sampling)
    exact = fpi.permutation_importance(X, y, metric=metric)[feature_index]

    # sklearn sampled baseline: one call yields the per-repeat R2 drops; the estimate
    # after k repeats is the running mean of the first k of them.
    from sklearn.inspection import permutation_importance
    with warnings.catch_warnings():
        # LightGBM's sklearn wrapper assigns synthetic feature names (Column_0, ...) at
        # fit even for a bare array, so scikit-learn warns that the array has no feature
        # names each time permutation_importance re-predicts on it. The predictions are
        # identical either way; silence the benign, repeated warning.
        warnings.filterwarnings(
            "ignore", message="X does not have valid feature names", category=UserWarning
        )
        result = permutation_importance(
            model, X, y, scoring="r2", n_repeats=args.repeats, random_state=args.seed
        )
    per_repeat = result.importances[feature_index]
    running_mean = np.cumsum(per_repeat) / np.arange(1, args.repeats + 1)

    print(f"feature {args.feature!r}: exact EFPI = {exact:.6f}, "
          f"sampled @ {args.repeats} repeats = {running_mean[-1]:.6f}")

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    reps = np.arange(1, args.repeats + 1)
    ax.plot(reps, per_repeat, ".", color="C0", alpha=0.25, markersize=5,
            label="sklearn single-repeat estimate")
    ax.plot(reps, running_mean, "-", color="C0", lw=1.8,
            label="sklearn running mean (k repeats)")
    ax.axhline(exact, ls=":", color="C3", lw=2, label="treesweeper exact expectation")

    ax.set_xlabel("permutation repeats (k)")
    ax.set_ylabel(f"permutation importance (R² drop) — {args.feature}")
    ax.set_title("Sampled FPI converges to the exact expectation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = RESULTS / f"convergence_california_{args.feature.lower()}.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
