# Benchmarks

Evaluation for the paper's results section: **correctness** (fast == brute force to
machine precision) and **scaling** — data-size scaling is shown by the four real
datasets (small→large, exact EFPI is `O(n)` vs the brute force's `O(n²)`), and a
synthetic depth sweep shows the effect of tree complexity. A convergence figure shows
that our closed form is exactly the value scikit-learn's *sampled* permutation
importance converges to. Plus three cross-approach comparison tables (exact EFPI,
sampled FPI, full PDP) against `path_sweep`, scikit-learn, and woodelf.

Not part of the shipped package. Extra deps: `pandas`, `matplotlib`, `requests`,
`woodelf` (Table 3 only — install from the sibling `woodelf_explainer` project).

## What gets produced

`run_benchmarks.py` trains one XGBoost model per dataset (all 4: breast_cancer,
california, miniboone, yearmsd) and reuses it for all three tables:

| Table | Compares | Metric | Output |
|---|---|---|---|
| 1. Exact EFPI | `fast` (v1) vs `path_sweep` (v2) vs brute-force naive | R2 (regression) / Accuracy (classification) | `results/table1_exact_efpi.csv` |
| 2. Sampled FPI, 5 repeats | v1 vs v2 vs scikit-learn | F1 (classification) / Pearson correlation (regression) | `results/table2_fpi_repeats.csv` |
| 3. Full PDP | v1 vs v2 vs scikit-learn (brute force) vs woodelf (regression only) | -- | `results/table3_full_pdp.csv` |

| Script | Output | Shows |
|---|---|---|
| `run_benchmarks.py`    | `results/table{1,2,3}_*.csv` | the three tables above |
| `run_ram_benchmarks.py`| `results/ram_table{1,2,3}_*.csv` | peak RAM of v1/v2 on the same three tasks (see below) |
| `run_scaling.py`       | `results/scaling_depth.csv` | data for the depth figure (LightGBM, depths 3→30) |
| `plot.py`              | `results/scaling_depth.png` | **Fig 1** speedup vs tree depth |
| `plot_convergence.py`  | `results/convergence_california_*.png` | **Fig 2** — sklearn's sampled FPI converges to our exact expectation (LightGBM, native float64 → exact agreement) |

## Peak RAM (`run_ram_benchmarks.py`)

Same three tasks, same four datasets, but measures **peak RAM of v1/v2 only** (no
naive/sklearn/woodelf — this script is specifically about our own engines' memory
footprint). Each `(dataset, table, approach)` combination runs in its own **fresh
subprocess**: most of the interesting memory lives in C/C++ extensions (XGBoost,
treelite GTIL, numba's JIT-compiled kernels), which `tracemalloc` can't see, and
Python/Windows essentially never return freed memory to the OS, so measuring several
tasks in one process would just see an ever-climbing peak dominated by whichever
ran first. Reads the OS-tracked peak working-set size (`psutil`'s
`memory_info().peak_wset` on Windows) right after each subprocess's one measured call.

Two numbers per cell: `peak_mb` (total peak of that cold process: data load + model
train + the one fastefpi call, including numba's one-time JIT compile for path_sweep
on its first use) and `baseline_mb` (peak right after data load + model train, before
touching fastefpi). `delta_mb = peak_mb - baseline_mb` approximates the call's own
incremental contribution. Caveat: on small datasets, v2's `delta_mb` is dominated by
numba's fixed ~40-50MB JIT-compile overhead rather than data-driven usage — this
washes out as `n` grows (see `results/ram_table*.csv` for the california vs
breast_cancer contrast). Table 2 (sampled FPI) uses noticeably more memory than
Tables 1/3 for both engines — the `O(nTK)` dense per-feature matrix CLAUDE.md
documents as that path's stated tradeoff shows up directly in these numbers.

```bash
python -m benchmarks.run_ram_benchmarks
python -m benchmarks.run_ram_benchmarks --only breast_cancer california
```

## Datasets (one per size regime)

| Name | Task | n | F | Brute force / brute-force PDP |
|---|---|---|---|---|
| `breast_cancer` | binary | 569 | 30 | **run in full** (no estimation) |
| `california`    | regression | 20 640 | 8 | **run in full** (slow but tractable) |
| `miniboone`     | binary | 130 064 | 50 | **estimated** |
| `yearmsd`       | regression | ≤300 000 | 90 | **estimated** |

`breast_cancer` and `california` run the exact-EFPI brute force and the full-PDP
brute force for real; `miniboone`/`yearmsd` use cost-counting estimates for both (see
below). `yearmsd`/`miniboone` are downloaded from OpenML/UCI on first use and cached
under `data/`; `breast_cancer` and `california` ship with / are cached by scikit-learn,
no separate download needed. Table 2's sklearn comparison (5-repeat
`permutation_importance`) is always run for real, regardless of tier — it's
`O(repeats × F)` predicts, not `O(n²)`.

Note: `california`'s exact-EFPI brute force is real but slow (~4.7h on a typical
laptop, since it's `O(n²)`-shaped). `--estimate-naive-for california` forces Table 1
to cost-count it instead of running it for real (see below), and `--naive-only` runs
*just* that slow exact computation on its own, decoupled from everything else, for a
dedicated one-off run.

## Estimating the brute force at scale

The exact EFPI brute force does exactly `n · F` full-model batch predictions plus
`n · F` metric evaluations; scikit-learn's brute-force full PDP does one full-data
predict per grid point (summed over every feature's distinct split thresholds). Both
are `O(n²)`-shaped and become infeasible at scale (e.g. `yearmsd` at 300K rows). We
therefore *measure* the per-unit cost (one full prediction + one metric call for
EFPI; a handful of single-point PDP calls for PDP) and multiply by the exact
operation count:

```
naive_efpi_time  ≈  n · F · (t_predict + t_metric)
sklearn_pdp_time ≈  t_per_point · sum(len(thresholds_f) for f in features)
```

Only essential work is counted, so both are **lower-bound** estimates and the
reported speedups are **conservative**. Estimated entries are marked in their
`*_estimated` column. On `breast_cancer` / `california` the real thing is run
instead, so those numbers (and the ~1e-14 agreement) are measured, not estimated.

## Run it

```bash
# All 3 tables, all 4 datasets (triggers miniboone/yearmsd downloads)
python -m benchmarks.run_benchmarks
python -m benchmarks.run_benchmarks --only breast_cancer california     # skip the downloads
python -m benchmarks.run_benchmarks --fresh                              # start the CSVs over

# California's brute-force EFPI is real but slow (~4.7h) -- estimate it instead...
python -m benchmarks.run_benchmarks --estimate-naive-for california
# ...or run just that slow exact computation on its own, decoupled from everything else
python -m benchmarks.run_benchmarks --only california --naive-only

# Depth figure (synthetic, LightGBM, depths 3→30)
python -m benchmarks.run_scaling
python -m benchmarks.plot

# Convergence figure (sampled FPI -> exact expectation, California / AveRooms)
python -m benchmarks.plot_convergence
```

All times are single-threaded wall-clock, one measured call (no repeat-and-take-best),
float64; the machine spec is printed and written into the CSVs. Results print to the
screen incrementally, per dataset per table, and are appended to their CSV as soon as
each dataset finishes -- a crash/kill partway through a slow dataset doesn't lose
already-computed rows.
