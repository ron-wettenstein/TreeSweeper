# Benchmarks

Evaluation for the paper's results section: **correctness** (fast == brute force to
machine precision) and **scaling** — data-size scaling is shown by the three real
datasets (small→large, exact EFPI is `O(n)` vs the brute force's `O(n²)`), and a
synthetic depth sweep shows the effect of tree complexity. A convergence figure shows
that our closed form is exactly the value scikit-learn's *sampled* permutation
importance converges to. Plus a comparison of all three implemented tasks against
scikit-learn.

Not part of the shipped package. Extra deps: `pandas`, `matplotlib`, `requests`.

## What gets produced

| Script | Output | Shows |
|---|---|---|
| `run_datasets.py`      | `results/datasets.csv` | **Table 1** — exact EFPI vs brute force on 3 datasets (small→large) |
| `run_scaling.py`       | `results/scaling_depth.csv` | data for the depth figure (LightGBM, depths 3→30) |
| `plot.py`              | `results/scaling_depth.png` | **Fig 1** speedup vs tree depth |
| `plot_convergence.py`  | `results/convergence_california_*.png` | **Fig 2** — sklearn's sampled FPI converges to our exact expectation (LightGBM, native float64 → exact agreement) |
| `run_sklearn.py`       | `results/sklearn_tasks.csv` | **Table 3** — PDP + sampled-F1 vs scikit-learn |

## Datasets (one per size regime)

| Name | Task | n | F | Brute force |
|---|---|---|---|---|
| `diabetes`   | regression | 442 | 10 | **run in full** (no estimation) |
| `california` | regression | 20 640 | 8 | **run in full** (slow but tractable) |
| `higgs`      | binary | 11 000 000 | 28 | **estimated** (O(n²) infeasible) |

`diabetes` and `breast_cancer`-style small sets are cheap; `california` runs the full
brute force too (order of minutes). `higgs` is a ~2.6 GB UCI download (cached under
`data/`); its brute-force time is a cost-counting lower bound (see below).

## Estimating the brute force at scale

The exact brute force does exactly `n · F` full-model batch predictions plus `n · F`
metric evaluations. At `n = 11M` that is `O(n²)` predictions — months of compute. We
therefore *measure* one full prediction on the real `n × F` data and one metric
evaluation and multiply by the exact operation count:

```
naive_time  ≈  n · F · (t_predict + t_metric)
```

Only essential work is counted, so the estimate is a **lower bound** and the reported
speedup is **conservative**. Estimated entries are marked `*`. On `diabetes` /
`california` the full brute force is run, so those speedups (and the ~1e-14 agreement)
are measured, not estimated.

## Run it

```bash
# Table 1  (diabetes + california run fully; higgs estimated — triggers the download)
python -m benchmarks.run_datasets
python -m benchmarks.run_datasets --only diabetes california     # skip the download
python -m benchmarks.run_datasets --higgs-rows 2000000           # cap the fast HIGGS run

# Depth figure (synthetic, LightGBM, depths 3→30)
python -m benchmarks.run_scaling
python -m benchmarks.plot

# Convergence figure (sampled FPI -> exact expectation, California / AveRooms)
python -m benchmarks.plot_convergence

# Table 3  (HIGGS subsampled so the sklearn baseline is tractable)
python -m benchmarks.run_sklearn --max-rows 200000
```

All times are single-threaded wall-clock, best-of-k, float64; the machine spec is
printed and written into the CSVs.
