# Benchmarks

Evaluation for the paper: **correctness** (our engines == brute force to machine
precision), **scaling** (exact EFPI is `O(n)` vs the brute force's `O(n²)`, plus a
depth experiment), a **convergence** figure (sklearn's *sampled* FPI converges to our
exact closed form), and **peak RAM**.

Not part of the shipped package. Extra deps: `pandas`, `matplotlib`, `requests`,
`woodelf` (Table 3 only — install from the `woodelf_explainer` project).

## Scripts

| Script | Output | What it shows |
|---|---|---|
| `run_benchmarks.py` | `results/table{1,2,3}_*.csv` (+ `table1b_efpi_estimation.csv`) | three cross-dataset tables: exact EFPI (Table 1), sampled FPI (Table 2), full PDP (Table 3) — v1 `fast` / v2 `path_sweep` vs brute-force naive, scikit-learn, and woodelf |
| `run_ram_benchmarks.py` | `results/ram_table{1,2,3}_*.csv` | peak RAM of v1/v2 on the same three tasks |
| `run_depth_scaling.py` | `results/depth_runtime{,_table}.csv`, `depth_leaves_table.csv` | EFPI runtime (and avg leaves/tree) vs tree depth, both engines, california + miniboone |
| `plot_convergence.py` | `results/convergence_california_*.png` | **Fig 2** — sklearn's sampled FPI converges to our exact expectation |

`run_benchmarks.py` trains one XGBoost model per dataset and reuses it for all three
tables:

| Table | Compares | Metric |
|---|---|---|
| 1. Exact EFPI | v1 vs v2 vs brute-force naive | R2 (reg.) / Accuracy (clf.) |
| 2. Sampled FPI, 5 repeats | v1 vs v2 vs scikit-learn | F1 (clf.) / Pearson correlation (reg.) |
| 3. Full PDP | v1 vs v2 vs scikit-learn vs woodelf (regression only) | — |

## Datasets (one per size regime)

| Name | Task | n | F | Naive EFPI (Table 1) | sklearn PDP (Table 3) |
|---|---|---|---|---|---|
| `breast_cancer` | binary | 569 | 30 | always run | always run |
| `california` | regression | 20 640 | 8 | estimated (real under `--run_slow_naive_approaches`) | always run |
| `miniboone` | binary | 130 064 | 50 | estimated | skipped (run under `--run_slow_naive_approaches`) |
| `yearmsd` | regression | ≤300 000 | 90 | estimated | skipped (run under `--run_slow_naive_approaches`) |

Our own engines (v1/v2) and woodelf are fast closed-form algorithms and are **always
measured** on every dataset — only the slow brute-force *references* are gated behind
`--run_slow_naive_approaches` (California's ~4.7h EFPI brute force, and the sklearn
full-PDP brute force on miniboone + yearmsd). Where the naive EFPI is too slow to run,
it is *estimated* from a measured per-unit cost times the exact `n · F_active`
operation count — a conservative lower bound, validated against the real brute force
wherever it does run; the detail lives in `table1b_efpi_estimation.csv`. `yearmsd` and
`miniboone` are downloaded from OpenML/UCI on first use and cached under `data/`.

## Run it

```bash
# All 3 tables, all 4 datasets. Slow refs are estimated (california EFPI) or skipped
# (miniboone/yearmsd PDP).
python -m benchmarks.run_benchmarks
python -m benchmarks.run_benchmarks --only breast_cancer california   # skip the downloads
python -m benchmarks.run_benchmarks --fresh                           # start the CSVs over
python -m benchmarks.run_benchmarks --run_slow_naive_approaches       # + the 3 slow refs

python -m benchmarks.run_ram_benchmarks
python -m benchmarks.run_depth_scaling
python -m benchmarks.plot_convergence
```

All times are single-threaded wall-clock, one measured call, float64; the machine spec
is printed and written into the CSVs. Rows are appended to their CSV as each dataset
finishes, so a crash partway through doesn't lose already-computed results.
