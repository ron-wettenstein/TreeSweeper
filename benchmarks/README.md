# Benchmarks

Evaluation for the paper's results section: **correctness** (fast == brute force to
machine precision) and **scaling** — data-size scaling is shown by the four real
datasets (small→large, exact EFPI is `O(n)` vs the brute force's `O(n²)`), and a depth
experiment on california + miniboone shows how v2's runtime responds to tree
complexity (two LightGBM leaf-budget regimes per dataset). A convergence figure shows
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
| 3. Full PDP | v1 vs v2 vs scikit-learn (brute force, slow refs gated) vs woodelf (regression only) | -- | `results/table3_full_pdp.csv` |

| Script | Output | Shows |
|---|---|---|
| `run_benchmarks.py`    | `results/table{1,2,3}_*.csv` (+ `table1b_efpi_estimation.csv`) | the three tables above, plus the EFPI-estimation detail behind Table 1 |
| `run_ram_benchmarks.py`| `results/ram_table{1,2,3}_*.csv` | peak RAM of v1/v2 on the same three tasks (see below) |
| `run_scaling.py`       | `results/depth_runtime.csv` (+ `depth_runtime_table.csv`) | data for the depth figure — v2 EFPI runtime vs depth on california + miniboone, two LightGBM leaf-budget regimes (LightGBM, 10 trees, depths 6→20) |
| `plot.py`              | `results/depth_runtime.png` | **Fig 1** v2 EFPI runtime vs tree depth (one panel per dataset, one line per leaf budget) |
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
train + the one treesweeper call, including numba's one-time JIT compile for path_sweep
on its first use) and `baseline_mb` (peak right after data load + model train, before
touching treesweeper). `delta_mb = peak_mb - baseline_mb` approximates the call's own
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

| Name | Task | n | F | Naive EFPI (Table 1) | sklearn PDP (Table 3) |
|---|---|---|---|---|---|
| `breast_cancer` | binary | 569 | 30 | **always run** | **always run** |
| `california`    | regression | 20 640 | 8 | estimated (real run only under `--run_slow_naive_approaches`) | **always run** |
| `miniboone`     | binary | 130 064 | 50 | **estimated** (infeasible) | skipped (run only under `--run_slow_naive_approaches`) |
| `yearmsd`       | regression | ≤300 000 | 90 | **estimated** (infeasible) | skipped (run only under `--run_slow_naive_approaches`) |

Our own engines (v1/v2) and woodelf are fast closed-form algorithms and are **always
measured** on every dataset — only the brute-force *references* are gated. Three of
those references are slow enough to sit behind `--run_slow_naive_approaches`
(California's ~4.7h EFPI brute force, and the sklearn full-PDP brute force on
miniboone + yearmsd); the flag turns on all three at once. `yearmsd`/`miniboone` are
downloaded from OpenML/UCI on first use and cached under `data/`; `breast_cancer` and
`california` ship with / are cached by scikit-learn, no separate download needed.
Table 2's sklearn comparison (5-repeat `permutation_importance`) is always run for
real — it's `O(repeats × F)` predicts, not `O(n²)`.

## Estimating the naive EFPI brute force at scale

The exact EFPI brute force does exactly `n · F_active` full-model batch predictions
plus `n · F_active` metric evaluations (`F_active` = features that actually appear in
a split). That's `O(n²)`-shaped and becomes infeasible at scale (e.g. `yearmsd` at
300K rows). We therefore *measure* the per-unit cost (one full prediction + one metric
call, best-of) and multiply by the exact operation count:

```
naive_efpi_time  ≈  n · F_active · (t_predict + t_metric)
```

Only essential work is counted and `t_predict`/`t_metric` are best-of times, so this
is a **lower-bound** estimate and the reported speedups are **conservative**. Estimated
Table 1 rows are marked in their `naive_estimated` column; the full breakdown lives in
a **companion Table 1b** (`table1b_efpi_estimation.csv`, kept separate so the main
results table stays lean) with columns `n_active`, `t_predict`, `t_metric`,
`est_naive_seconds`, `measured_naive_seconds`, and `naive_validation_ratio =
measured/estimate ≥ 1`. The estimate is **validated** against the real brute force
wherever it runs (breast_cancer always; california under
`--run_slow_naive_approaches`), where fast and naive also agree to ~1e-14.

scikit-learn's brute-force full PDP (one full-data predict per grid point) is no longer
estimated: it is either run for real (small/medium datasets) or skipped entirely
(miniboone/yearmsd, unless `--run_slow_naive_approaches`), in which case Table 3's
`sklearn_*` columns are blank while v1/v2/woodelf are still measured.

## Run it

```bash
# All 3 tables, all 4 datasets (triggers miniboone/yearmsd downloads).
# Fast: slow brute-force references are estimated (california EFPI) or skipped
# (miniboone/yearmsd PDP).
python -m benchmarks.run_benchmarks
python -m benchmarks.run_benchmarks --only breast_cancer california     # skip the downloads
python -m benchmarks.run_benchmarks --fresh                              # start the CSVs over

# Also run the 3 slow brute-force references (California's ~4.7h EFPI brute force,
# miniboone + yearmsd sklearn PDP) -- validates the EFPI estimate against real time.
python -m benchmarks.run_benchmarks --run_slow_naive_approaches

# Depth figure (v2 EFPI runtime vs depth; california + miniboone, LightGBM, 10 trees)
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
