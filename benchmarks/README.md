# Benchmarks

Evaluation for the paper's results section: **correctness** (fast == brute force to
machine precision) and **scaling** — data-size scaling is shown by the five real
datasets (small→large, exact EFPI is `O(n)` vs the brute force's `O(n²)`), and a
synthetic depth sweep shows the effect of tree complexity. A convergence figure shows
that our closed form is exactly the value scikit-learn's *sampled* permutation
importance converges to. Plus three cross-approach comparison tables (exact EFPI,
sampled FPI, full PDP) against `path_sweep`, scikit-learn, and woodelf.

Not part of the shipped package. Extra deps: `pandas`, `matplotlib`, `requests`,
`woodelf` (Table 3 only — install from the sibling `woodelf_explainer` project).

## What gets produced

`run_benchmarks.py` trains one XGBoost model per dataset (all 5: diabetes,
california, miniboone, yearmsd, higgs) and reuses it for all three tables:

| Table | Compares | Metric | Output |
|---|---|---|---|
| 1. Exact EFPI | `fast` (v1) vs `path_sweep` (v2) vs brute-force naive | R2 (regression) / Accuracy (classification) | `results/table1_exact_efpi.csv` |
| 2. Sampled FPI, 5 repeats | v1 vs v2 vs scikit-learn | F1 (classification) / Pearson correlation (regression) | `results/table2_fpi_repeats.csv` |
| 3. Full PDP | v1 vs v2 vs scikit-learn (brute force) vs woodelf (regression only) | -- | `results/table3_full_pdp.csv` |

| Script | Output | Shows |
|---|---|---|
| `run_benchmarks.py`    | `results/table{1,2,3}_*.csv` | the three tables above |
| `run_scaling.py`       | `results/scaling_depth.csv` | data for the depth figure (LightGBM, depths 3→30) |
| `plot.py`              | `results/scaling_depth.png` | **Fig 1** speedup vs tree depth |
| `plot_convergence.py`  | `results/convergence_california_*.png` | **Fig 2** — sklearn's sampled FPI converges to our exact expectation (LightGBM, native float64 → exact agreement) |

## Datasets (one per size regime)

| Name | Task | n | F | Brute force / brute-force PDP |
|---|---|---|---|---|
| `diabetes`   | regression | 442 | 10 | **run in full** (no estimation) |
| `california` | regression | 20 640 | 8 | **run in full** (slow but tractable) |
| `miniboone`  | binary | 130 064 | 50 | **estimated** |
| `yearmsd`    | regression | ≤300 000 | 90 | **estimated** |
| `higgs`      | binary | 11 000 000 | 28 | **estimated** (O(n²) infeasible) |

`diabetes` and `california` run the exact-EFPI brute force and the full-PDP brute
force for real; the other three use cost-counting estimates for both (see below).
`higgs`/`yearmsd`/`miniboone` are downloaded from OpenML/UCI on first use and cached
under `data/`. Table 2's sklearn comparison (5-repeat `permutation_importance`) is
always run for real, even on HIGGS — it's `O(repeats × F)` predicts, not `O(n²)`.

## Estimating the brute force at scale

The exact EFPI brute force does exactly `n · F` full-model batch predictions plus
`n · F` metric evaluations; scikit-learn's brute-force full PDP does one full-data
predict per grid point (summed over every feature's distinct split thresholds). Both
are `O(n²)`-shaped and infeasible at `n = 11M`. We therefore *measure* the per-unit
cost (one full prediction + one metric call for EFPI; a handful of single-point PDP
calls for PDP) and multiply by the exact operation count:

```
naive_efpi_time  ≈  n · F · (t_predict + t_metric)
sklearn_pdp_time ≈  t_per_point · sum(len(thresholds_f) for f in features)
```

Only essential work is counted, so both are **lower-bound** estimates and the
reported speedups are **conservative**. Estimated entries are marked in their
`*_estimated` column. On `diabetes` / `california` the real thing is run instead, so
those numbers (and the ~1e-14 agreement) are measured, not estimated.

## Run it

```bash
# All 3 tables, all 5 datasets (triggers miniboone/yearmsd/higgs downloads)
python -m benchmarks.run_benchmarks
python -m benchmarks.run_benchmarks --only diabetes california     # skip the downloads
python -m benchmarks.run_benchmarks --higgs-rows 2000000            # cap the HIGGS load

# Depth figure (synthetic, LightGBM, depths 3→30)
python -m benchmarks.run_scaling
python -m benchmarks.plot

# Convergence figure (sampled FPI -> exact expectation, California / AveRooms)
python -m benchmarks.plot_convergence
```

All times are single-threaded wall-clock, one measured call (no repeat-and-take-best),
float64; the machine spec is printed and written into the CSVs.
