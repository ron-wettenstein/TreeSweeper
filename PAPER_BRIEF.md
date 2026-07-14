# FastEFPI — algorithm and repo briefing

Self-contained summary of the FastEFPI algorithm and the `fastefpi` repo.
Repo: `c:\university\decision_trees\code_and_work\feature_permutation_importance` (package `fastefpi`).

## 1. What this is, in one paragraph

**fastefpi** computes **Expected Feature Permutation Importance (EFPI)** and **full-resolution Partial Dependence Plots (PDP)** on decision-tree ensembles orders of magnitude faster than brute force. The central observation: a tree ensemble's prediction is **piecewise-constant in any single feature**, changing only at that feature's split thresholds. So instead of re-predicting the model on `n` modified copies of the data per feature (the brute-force expectation), one telescoping sweep over the feature's sorted distinct thresholds produces the full-model prediction for every constant interval, and all three tasks (exact EFPI, sampled EFPI, PDP) are cheap consumers of that stream. Headline: on a 100-tree depth-5 XGBoost model over 3,000 rows, exact EFPI runs ~100× faster than brute force (measured 1.9 s vs 187 s, max disagreement 4.7e-15; ratio varies with hardware and tree shape). Exactness is machine-precision: the fast path matches an independent brute-force oracle to ~1e-14.

## 2. Problem setup and definitions

**Standard FPI**: permute a feature's column at random, re-predict, score with a metric (sklearn defaults: R² for regressors, accuracy for classifiers); importance = permuted score − original score. It's a randomized estimator, so practitioners average `k` repeats. Cost with `n` rows, `F` features, `T` trees, `K` nodes/tree, `D` max depth: `O(nkFTD)`.

**Expected FPI (EFPI)** is the value those repeats converge to: the expectation over **all** permutations. Two regimes:

- **Row-linear metrics** (the README calls them "row-separable"; the code attribute is `is_row_linear`): the metric is an **affine function of a sum of independent per-row terms**, where coefficients may depend on the fixed labels. Under a uniformly random permutation each row's replacement value is uniform over the column's `n` values, so the exact expectation reduces to averaging the metric over the `n` single-value replacements ("n-replacement expectation") — closed form, no sampling. Naively that costs `O(n²FTD)`; **ours is `O(nTKD + TLD²)`** (`L` = leaves per tree).
- **Non-row-linear metrics** (F1, Precision, AUC-ROC): there are `n!` permutations and no closed form was found. Instead, preprocessing accelerates the *sampled* estimator: from `O(nrFTD)` for `r` repetitions to **`O(nrF + nTKD + TLD²)`**, at the cost of **`O(nTK)` worst-case memory** for the dense per-feature prediction matrices — the honest stated drawback of this path.

**PDP for classifiers**: classifiers apply a sigmoid to the summed leaf margins, so the prediction is non-linear in the leaves and the additive decomposition cannot pass through the link. fastefpi computes the PDP *including the sigmoid*, exactly, at **every split point** (full resolution), for the same sweep cost.

## 3. The core engine: the split-value prediction sweep

The `"fast"` engine (one of three; see §9) runs on one generator, `SplitValuePredictor.iter_split_predictions` in [core/model_operations.py](fastefpi/core/model_operations.py): per feature `f`, per constant interval of `f`, the **full-model raw margin per row** when `f` is set to that interval, for the entire dataset. Every engine emits this same stream; the three tasks below are engine-agnostic consumers of it.

**Sub-tree definition**: for a node `v`, its sub-tree is the root-to-`v` path with every off-path sibling replaced by a **zero-valued leaf**, plus `v`'s full descendant subtree. Predicting a sub-tree isolates exactly the contribution of rows that reach `v`.

**Intuition** (two properties): (1) between two adjacent split thresholds of `f`, the prediction (and prediction path) is constant; (2) sweeping `f`'s value upward, each node enters and exits the prediction path exactly once — once a path turns right at a threshold it never returns left.

**The sweep**, per feature `f` with sorted distinct thresholds `th_1 … th_s`:

1. **Seed (leftmost interval, all `f`-splits routed left)**: `running = original_pred − seed_model(X) + seed_model(X with f := below_min)`, where `below_min = np.nextafter(th_1, −inf)`. Crucially the seed uses only the **topmost** `f`-nodes (those with no `f`-ancestor): their sub-trees have pairwise-disjoint reach, so each source tree's `f`-contribution is counted **exactly once**. Using *all* `f`-nodes double-counts under nested same-feature splits — a real bug the team hit and fixed.
2. **Telescoping step per distinct threshold `th`**: `running += group(th, X with f := go_right(th)) − group(th, X with f := previous_probe)`, where `group` bundles **every** sub-tree (full descendants, all `f`-nodes not just topmost) splitting on `f` at exactly `th`. Duplicate thresholds **must** be processed together in one group, else the update double-counts or no-ops. `go_right(th)` is `th` itself for `<` semantics (XGBoost) and `nextafter(th, +inf)` for `<=` (LightGBM/sklearn).
3. **NaN bin (always the last interval)**: computed like the seed with `f := NaN`, routing via the model's learned default directions. Valid because reaching a topmost `f`-node is `f`-independent.

Probe values are `nextafter`-based, never a fixed epsilon (a fixed epsilon vanishes against large-magnitude thresholds).

**Complexity accounting**: each `f`-node's sub-tree is predicted twice per sweep over paths of length `O(D)`; summing node counts over all features gives `Σ_f n·(#f-nodes)·D = O(nTKD)`, plus `O(TLD²)` sub-tree construction overhead. The `F` factor from the naive method disappears.

## 4. The three consumers

- **Exact EFPI** (`core/efpi.py::efpi_exact`): expected score = Σ over intervals of `metric(y, interval_predictions) × (rows in interval)/n`, where interval row counts come from binning the actual column at the thresholds (`searchsorted` side matched to the split operator; NaN counted in the NaN bin; empty intervals skipped since they contribute exactly 0). Importance = `signed_importance(expected − baseline)`: `permuted − original`, sign-flipped for greater-is-better metrics so positive always means "feature matters". Streaming — `O(n)` working memory per interval. (The `path_sweep` engine overrides this with a fused numba kernel; same math.)
- **Sampled EFPI** (`core/efpi.py::efpi_sampled`): only this path materializes the dense per-feature matrix `(n, s+2)` (`EFPIAlgorithm.matrix_per_feature`). Permuting a column is equivalent to permuting its precomputed **bin ids**, so each repetition is one fancy-indexed gather plus one metric evaluation — no model prediction at all after preprocessing. Shared across engines, so it stays bit-for-bit under a shared seed.
- **PDP** (`core/pdp.py::pdp`, exposed as `FastEFPI.pdp`): per interval, `mean(link(predictions)) − center`, `center = mean(link(original))` (centering optional). Returns `PDPResult` per feature: `thresholds (s,)`, `values (s+1,)`, `nan_value` (None for models rejecting NaN), plus `evaluate(x)` (step-function lookup, NaN → nan_value) and `plot()`. Contrast with sklearn: full resolution at every split point vs a fixed grid, and the sigmoid link included for classifiers.

Default metrics if the user passes none: MSE (regression), LogLoss (binary).

## 5. Metric taxonomy

| Metric | Exact (row-linear)? | Why |
|---|---|---|
| MSE, MAE, LogLoss | yes | plain per-row means |
| Accuracy | yes | per-row correctness, mean |
| **R²** | **yes** | `1 − SS_res/SS_tot`; `SS_tot` depends only on the fixed labels → constant under permutation → affine in the row-separable `SS_res` |
| **Recall** | **yes** | `TP/P`; the positive count `P` is label-only → affine in the row-separable `TP` |
| Precision | no | `TP/PP`; predicted-positive count `PP` varies under permutation → ratio of two varying sums |
| F1 | no | `2TP/(PP+P)`, same varying denominator |
| AUC-ROC | no | pairwise ranking couples rows |

The counterintuitive split — **Recall exact but Precision/F1 not** — was validated empirically against sklearn's converging sampled estimator. `ScoringFunction.is_row_linear` drives dispatch ([scoring.py](fastefpi/scoring.py)); classification metrics threshold probabilities at 0.5; AUC returns 0.5 for single-class `y`; LogLoss clips at 1e-12. Metrics receive predictions already through the link (probabilities), never raw margins.

## 6. Numerical fidelity — the float64/float32 story

Two distinct precision concerns, resolved differently:

1. **Accumulation must be float64.** treelite's native `from_xgboost` conversion is float32; float32 *summation* drifts through the additive decomposition (`original − seed + probe ± many telescoping terms`). So `load_model` forces `threshold_type = leaf_output_type = float64` and the full model is **rebuilt** through the same `ModelBuilder` path as the sub-trees (`TreeEnsemble.full_model()`, cached). Result: fast == brute-force to ~1e-14.
2. **Routing must match the deployed model's native precision.** XGBoost casts inputs to **float32 before comparing** against thresholds. Comparing raw float64 rows against float32-derived thresholds flipped ~25% of California-Housing rows to *different leaves* than the deployed model — ~2% mean prediction error, ~2e-4 EFPI error. This is a genuine routing divergence, **not** rounding noise. Fix: `TreeEnsemble.prepare_input` rounds input rows to the *source* split precision (float32 round-trip for XGBoost; pass-through for LightGBM/sklearn, which are natively float64) at every entry point. With it, `FastEFPI.predict` reproduces native XGBoost/LightGBM/sklearn predictions to ~1e-6 (pinned by `test_predict_matches_native`).

Both the engines and the brute-force oracle share this same rounded-input float64 backend, so their ~1e-14 agreement isolates the *algorithm*, not the predictor. This debugging episode is also why the convergence figure uses LightGBM (§11).

Additionally, **predictions are always raw margins** inside the sweep (`pred_margin=True`; sub-models carry `base_scores=[0.0]`, the full model keeps the real base score); the sigmoid is applied only at the metric/PDP boundary — the additive decomposition is only valid pre-link.

## 7. Other hard-won invariants

- **Merged seed model**: instead of one treelite tree per topmost `f`-node (which re-encodes each root-to-node path separately), `SubtreeBuilder._seed_tree_node_list` builds **one merged tree per source tree** — the original skeleton down to the topmost `f`-nodes, branches reaching no `f`-split pruned to zero leaves, full subtrees kept at/below each topmost `f`-node. Row-for-row equivalent, but GTIL predict cost scales with treelite tree count, so this gave ~2.6× faster seed prediction on California. The old construction survives as `original_seed_alg`, pinned as the equivalence oracle in [test_seed_model.py](tests/test_seed_model.py) (agreement to 1e-11 at all three probe values: X, below-min, NaN).
- **One treelite ensemble per distinct threshold** (`threshold_groups`), as in §3.
- **Split operator handling**: detected at parse (`<` XGBoost, `<=` LightGBM/HistGBDT/forests), threaded through probes, `searchsorted` sides, and bin ids.

## 8. Scope and model support

v1 scope: **numerical features only; regression and binary classification.** Categorical splits and multiclass are rejected at parse time. Supported families: **XGBoost, LightGBM, sklearn HistGradientBoosting, RandomForest, ExtraTrees**.

- Gradient-boosted models are already additive. **Averaging forests (RF/ExtraTrees) are converted to additive form** (`_standardize_averaging_ensemble` in [model_io.py](fastefpi/model_io.py)): fold `1/T` into every leaf; collapse a binary classifier's `[p0, p1]` vector leaf to `p1`; flip metadata to single-output regressor. A forest classifier therefore outputs a probability with **identity link — no sigmoid** — which is the correct semantics for forests. Everything downstream is unchanged.
- **NaN**: supported for XGBoost/LightGBM/HistGBDT via learned default directions, as its own (last) bin per feature. RF/ExtraTrees reject NaN natively (`supports_nan=False`): no NaN bin, `PDPResult.nan_value is None`, and NaN in `X` raises.

## 9. Implementation architecture

One public API, `FastEFPI(model, approach=...)` in [api.py](fastefpi/api.py) (plus functional `permutation_importance` / `partial_dependence`), dispatches to three interchangeable engines: `"fast"` (GTIL sweep), `"path_sweep"` (compiled per-row numba sweep with fused kernels), `"single_ensemble"` (one tl2cgen-compiled multi-target ensemble). `"auto"` picks `"fast"` for small problems (`n<2000` and `T<300`) or when numba is missing, else `"path_sweep"`; resolved lazily on the first call and cached. Package layout (all under [fastefpi/](fastefpi/)):

| Module | Role |
|---|---|
| [api.py](fastefpi/api.py) | `FastEFPI` explainer + functional wrappers; `approach` selection and lazy engine construction. |
| [model_io.py](fastefpi/model_io.py) | any supported model → treelite → JSON dump → internal `TreeEnsemble` (flat numpy node arrays). `load_model` is the single entry; detects operator, standardizes forests, rejects categorical/multiclass. |
| [core/model_operations.py](fastefpi/core/model_operations.py) | `Tree`/`TreeEnsemble`, `SubtreeBuilder` (treelite `ModelBuilder` assembly), `gtil_predict`, and `SplitValuePredictor` — the algorithm. |
| [core/result_types.py](fastefpi/core/result_types.py) | link application (`to_prediction`), `PDPResult`, bin utilities. |
| [core/efpi.py](fastefpi/core/efpi.py), [core/pdp.py](fastefpi/core/pdp.py) | the engine-agnostic EFPI (exact + sampled) and PDP consumers. |
| [algorithms/base.py](fastefpi/algorithms/base.py) | `EFPIAlgorithm` ABC: the split-prediction contract + shared consumers. |
| [algorithms/fast_efpi.py](fastefpi/algorithms/fast_efpi.py), [algorithms/path_sweep.py](fastefpi/algorithms/path_sweep.py) (+ [numba_forest.py](fastefpi/algorithms/numba_forest.py)), [algorithms/single_ensemble.py](fastefpi/algorithms/single_ensemble.py) | the three engines. |
| [scoring.py](fastefpi/scoring.py) | `ScoringFunction` ABC + all nine metrics with `is_row_linear`/`greater_is_better`. |
| [reference.py](fastefpi/reference.py) | `NaiveReference` (brute-force oracle) and `SklearnReference` (sklearn cross-check). |

treelite specifics: no Python node-walk API, so structure is read via `dump_as_json()`; prediction is GTIL (`treelite.gtil.predict` — an **interpreter**, no compilation). **The `"fast"` engine's bottleneck is one `ModelBuilder.commit` per distinct threshold** — which is exactly what the compiled `path_sweep` / `single_ensemble` engines avoid. Packaging: `pyproject.toml`, name `fastefpi`, deps numpy / treelite 4.x / scikit-learn / xgboost, extras `lightgbm`, `path-sweep` (numba), `single-ensemble` (tl2cgen), `test`. Install `pip install -e .[test]`; run `python -m pytest -q` from repo root (~100 s).

## 10. Validation methodology

Correctness is established **against a brute-force oracle, not hand-checked values**:

- `NaiveReference.expected_importance_exact` — the n-replacement expectation by explicitly re-predicting the full model per replacement value, no shortcuts. Fast exact path matches to ~1e-14 (test tolerance 1e-4, vastly slack in practice).
- `NaiveReference.importance_sampled` — randomized FPI by actually shuffling columns. The fast sampled path matches it **bit-for-bit under a shared seed** (deliberately identical feature order and `rng.permutation` draw count — keep in lockstep if either changes).
- `NaiveReference.full_pdp` — probes every unique column value; the fast step function evaluated at those values matches.
- `SklearnReference` — cross-check vs `sklearn.inspection.permutation_importance` / `partial_dependence` at loose tolerance (different RNG stream, real float32 model).

Test matrix ([test_correctness.py](tests/test_correctness.py)): 12 model cases (XGBoost reg/bin ± NaN data, LightGBM reg/bin, HistGBDT reg/bin, RF reg/bin, ExtraTrees reg/bin) × PDP / exact EFPI / sampled EFPI / native-prediction-match, plus per-metric coverage on XGBoost. Synthetic data is designed to force **nested same-feature splits** (depth 4–5 trees), specifically exercising the seed and threshold-group invariants. Forest NaN rejection is tested explicitly.

## 11. Evaluation / benchmarks ([benchmarks/](benchmarks/), not shipped)

**Design** (extra deps pandas/matplotlib/requests; times single-threaded wall-clock, best-of-k, machine spec written into CSVs):

- **Table 1** (`run_datasets.py`): exact EFPI, fastefpi vs exact brute force, XGBoost `hist`, 100 trees, depth 6, lr 0.3. Datasets span size regimes ([datasets.py](benchmarks/datasets.py), cached under `benchmarks/data/`): **diabetes** (442×10, reg), **california** (20,640×8, reg) — tier "exact", full brute force actually run, so both speedup and ~1e-14 agreement are *measured*; **miniboone** (130,064×50, binary), **yearmsd** (300,000×90 cap, reg), **higgs** (11M×28, binary, ~2.6 GB UCI download) — tier "estimate". Also a `sk_fpi(s)` column: one vanilla `sklearn.permutation_importance` with `n_repeats=1` (the practitioner's everyday baseline, directly comparable to one FastFPI pass); skipped for HIGGS.
- **Brute-force estimator at scale** (key methodological trick, `common.py`): brute force does exactly `n·F_active` full predictions + metric evaluations, so time one real full-data prediction and one metric evaluation and multiply: `naive ≈ n·F·(t_predict + t_metric)`. Counts only essential work → a **lower bound** → reported speedups are **conservative**. Validated against the actually-run brute force on diabetes/california. Estimated rows marked `*` (ASCII deliberately; non-ASCII mojibakes on Windows consoles).
- **Figure 1** (`run_scaling.py` + `plot.py`): speedup vs tree depth, **LightGBM**, depths 3→30, default n=10,000, F=10, T=100. LightGBM grows leaf-wise, so `num_leaves` is tied to `2^depth − 1` (clamped 131,072) so depth genuinely drives node count K. Deliberate honesty point: the advantage **narrows with depth** (fast cost grows with K; brute force only with D).
- **Figure 2** (`plot_convergence.py`): sklearn's sampled FPI (per-repeat R² drops + running mean over k=1..100) converging onto our exact closed-form value, California / AveRooms, horizontal reference line. Uses a **LightGBM** model on purpose: natively float64, our backend reproduces it bit-for-bit, so the sampled estimate converges onto the exact line with zero precision caveat (an earlier XGBoost version showed a ~2e-4 offset that turned out to be the float32 routing issue of §6 — resolved).
- **Table 2/3** (`run_sklearn.py`; its docstring says Table 2, the benchmarks README says Table 3): the other two tasks vs sklearn on HIGGS subsampled to 200k rows: classifier PDP vs `partial_dependence` (agreement = offset-removed curve difference at sklearn's 100-point grid, probability units) and sampled-F1 EFPI vs `permutation_importance` at equal `n_repeats` (agreement = mean-importance gap; convergent, not exact — independent RNG streams).

**Numbers currently in hand** (be careful with provenance; all on the author's Windows machine):

| Result | Numbers | Status |
|---|---|---|
| Headline exact EFPI | 100 trees, depth 5, n=3,000: fast **1.9 s** vs naive **187 s** ≈ **100×**, max abs disagreement **4.7e-15** | re-benchmarked 2026-07-03; the docs' "~100× / two orders of magnitude" claim |
| Depth sweep CSV (checked in) | n=1,200, T=30 smoke run: depth 3 → 100×, depth 6 → 19.5×, depth 12 → 10.4×; errors ~1e-15 | **smoke run**, not the intended config (default is n=10,000, T=100, depths 3–30) |
| datasets.csv (checked in) | diabetes only: fast 1.56 s, naive 10.18 s → 6.5×, sklearn 1-repeat 0.31 s, err 3.2e-12 | **smoke run** |
| sklearn comparison | PDP ~57× vs sklearn, sampled-F1 ~6× vs sklearn | smoke-tested 2026-07-03, small models |

**The full runs (all five datasets incl. the HIGGS download, the full depth sweep, the sklearn table) have not been executed yet** — don't present the checked-in CSV numbers as final; they demonstrate the pipeline. General shape: speedup grows with `n`, shrinks with depth/node count; the estimator makes large-`n` speedups conservative.

## 12. Repo state and known inconsistencies

- **Terminology**: the code says `is_row_linear`, the README says "row-separable" — same concept (affine in a sum of per-row terms with label-dependent coefficients).
- **Naming**: the package is `fastefpi` in `pyproject.toml`; an uncommitted README edit retitles the project "fastEfpi". The package was recently renamed from `fastfpi` to `fastefpi` (older notes referencing `fastfpi/` paths mean this same code).
- **Caveats the repo's own docs commit to**: the speedup ratio varies with hardware and tree shape ("~100×, roughly two orders of magnitude"); the large-`n` brute-force baseline is a cost-counting **lower bound** (speedups conservative); the advantage **narrows with depth**; the sampled path has the `O(nTK)` worst-case memory footprint.
- **Repo state (2026-07-14)**: branch `main`. The package was refactored to a single public `FastEFPI(model, approach=...)` explainer over three interchangeable engines (`fast` / `path_sweep` / `single_ensemble`); the old `FastFPI` class and the `fastefpi/future_work/` package are gone, the sweep now lives in `core/`, and the engines in `algorithms/` (see §9). README install/quick-start updated to the new API. Older notes referencing `FastFPI`, `tree_operations.py`, or `pdp_and_fpi.py` mean this same code pre-refactor.
