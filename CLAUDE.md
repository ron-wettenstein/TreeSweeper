# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`fastefpi` computes **expected feature permutation importance (EFPI)** and **partial dependence plots (PDP)** on XGBoost ensembles orders of magnitude faster than the naive approach (~100× vs exact brute force on a 100-tree depth-5 model over 3000 rows; ratio varies with hardware and tree shape). The algorithm spec and intuition live in `fast_fpi.txt` — read it before changing core logic.

The public API is the single `FastEFPI(model, approach=...)` explainer (plus functional `permutation_importance` / `partial_dependence`) in `api.py`. It dispatches to one of three interchangeable engines: `"fast"` (treelite GTIL sweep, always available), `"path_sweep"` (compiled per-row numba sweep, needs the `path-sweep` extra), and `"single_ensemble"` (one tl2cgen-compiled multi-target ensemble, needs the `single-ensemble` extra). `"auto"` (default) picks `"fast"` for small problems (`n < 2000` **and** `T < 300`, where a compile step would dominate) or when numba is missing (printing a one-time nudge), else `"path_sweep"`. The engine is resolved per call (so `"auto"` sees each call's `n` and can switch between engines as the data size changes); the model is parsed exactly once and every selected engine is constructed at most once per instance, all sharing that one `TreeEnsemble`, so one `FastEFPI` serves both tasks — and small and large calls — from one model parse.

v1 scope: numerical features only, regression and binary classification. No categorical splits; multiclass is rejected at parse time. NaN routes via learned default directions and gets its own bin (the last interval of every feature's sweep) — except for models that reject NaN inputs (`TreeEnsemble.supports_nan=False`, currently RandomForest/ExtraTrees): those skip the NaN bin, their `PDPResult.nan_value` is `None`, and NaN in `X` raises at the sweep.

## Commands

```bash
pip install -e .[test]                             # editable install from a local clone + test deps
python -m pytest -q                                # whole suite (~100s): correctness + seed + engines + api
python -m pytest tests/test_correctness.py -q      # the core correctness file (~40s)
python -m pytest tests/test_engines.py -q          # cross-engine parity (numba + tl2cgen compiles; ~60s)
python -m pytest -q -k efpi_exact                  # single test by name
```

Packaging lives in `pyproject.toml` (setuptools backend, `name = "fastefpi"`). Core deps: `numpy`, `treelite` (4.x), `scikit-learn`, `xgboost`. Extras: `lightgbm` (LightGBM loading), `path-sweep` (`numba`, for the `path_sweep` engine), `single-ensemble` (`tl2cgen`, for the `single_ensemble` engine), `test` (`pytest` + `lightgbm` + `numba` + `tl2cgen`, i.e. every model family and every engine). The `[tool.pytest.ini_options]` table sets `pythonpath = [".", "tests"]` and `testpaths = ["tests"]`, so test files import `fastefpi` and the shared `test_correctness` fixtures with no per-file `sys.path` setup and no `__main__` runners — always invoke via `python -m pytest` from the repo root.

**Imports: always absolute (`from fastefpi.core.model_operations import ...`), never relative.** The optional-dependency engines must stay lazily imported — `api._construct` imports `path_sweep` / `single_ensemble` only inside their branch, so `import fastefpi` works without numba / tl2cgen. Don't add eager imports of them anywhere on the default path.

## Core algorithm (the part that needs multiple files to understand)

The `"fast"` engine is `SplitValuePredictor` in `core/model_operations.py`. A tree's prediction is **piecewise-constant in any single feature**, changing only at that feature's split thresholds. So to know the prediction for every possible value of feature `f`, you only evaluate at `f`'s distinct thresholds (the `s+1` constant intervals), and you reuse work between adjacent thresholds via a telescoping sweep:

- **Seed** (leftmost interval, all `f`-splits routed left): `original − seed_model@X + seed_model@(value below min threshold)`. The probe value is `np.nextafter(min_th, -inf)` (magnitude-safe; do not reintroduce a fixed epsilon).
- **Each subsequent interval**: `running += group@th − group@prev`, where `group` bundles every sub-tree splitting on `f` at threshold `th`.

### Engines and consumers (the template-method split)

Every engine subclasses `EFPIAlgorithm` (`algorithms/base.py`) and provides just two things: `predict_margin(X)` and `iter_split_predictions(X)`, which yields `SplitPrediction(feature, interval_index, threshold, predictions)` per feature and interval (finite intervals in ascending order, then the NaN bin). PDP, exact EFPI, and sampled EFPI are then **engine-agnostic consumers** in `core/pdp.py` and `core/efpi.py`, driven off that stream — so all three engines share one scoring path and agree by construction (and stay bit-for-bit under a shared seed). The base `permutation_importance` / `pdp` dispatch to those consumers. `matrix_per_feature` (the `(feature, thresholds[s], predictions[n, s+2])` stacking that the **sampled** path needs, because the permutation gather wants all intervals at once) is a base-class default that stacks the stream.

Engines override the hot paths only where they have a genuinely faster specialization; the shared consumers remain the correctness reference and the fallback:
- `FastEFPIAlgorithm` overrides nothing — its native `iter_split_predictions` streams per interval (O(n) working memory, empty intervals skipped), which *is* the exact/PDP fast path.
- `PathSweepAlgorithm` overrides `_efpi_exact`, `pdp`, **and `_efpi_sampled`** with **fused numba kernels** (loss/link evaluated only where the margin changes; the sampled gather reads each repetition's donor bin straight from the per-row sweep vector — see `SAMPLED_EFPI.md`), plus `matrix_per_feature` with a native dense sweep, so the `(n, s+2)` matrix is never materialized on any of those paths. Custom row-linear metrics fall back to the shared streaming consumer. The sampled override draws identical permutations in identical order to the shared consumer, so it stays bit-for-bit with the other engines for every `batch_size`.
- `SingleEnsembleAlgorithm` produces the same stream from one compiled multi-target ensemble; everything else is the shared consumers.

Do **not** collapse the fused/streaming overrides into the generic consumers — that reintroduces the `(n, s)` materialization and per-column link re-evaluation those paths exist to avoid.

### Non-obvious invariants — do not regress these

These cost real debugging effort to get right (see git history / `fast_fpi.txt`):

1. **Seed counts each tree's `f`-contribution exactly once**, fixing a double-count under nested same-feature splits. `SubtreeBuilder.seed_model` builds **one merged tree per source tree**: the original split skeleton down to the topmost `f`-nodes, with any branch that reaches no `f`-split pruned to a zero leaf and the full original subtree kept as-is at/below each topmost `f`-node (`_seed_tree_node_list`, using `_subtree_has_feature`). This is equivalent, row for row, to summing that tree's topmost-`f`-node sub-trees but keeps the tree count GTIL is bound by low (one treelite tree per source tree, not one per `f`-node — ~2.6× faster seed predict on California). `SubtreeBuilder.original_seed_alg` retains the previous one-treelite-tree-per-topmost-`f`-node construction as the equivalence oracle (`tests/test_seed_model.py` pins them bit-for-bit). The incremental loop, by contrast, uses **all** `f`-nodes with their **full** descendant sub-trees.
2. **Duplicate thresholds collapse to one treelite ensemble per distinct threshold** (`SubtreeBuilder.threshold_groups`), otherwise the telescoping step double-counts or no-ops.
3. **Leaf accumulation and the sweep run in float64; data rows are rounded to the *source* split precision.** `model_io.py` forces `threshold_type`/`leaf_output_type` to `float64` and the full model is *rebuilt* via `TreeEnsemble.full_model()` (cached, delegates to `SubtreeBuilder`) rather than using treelite's float32 `from_xgboost` output directly — float32 *summation* drifts in the additive decomposition, so float64 makes fast == naive to ~1e-14. But the model still routes splits at its native precision: XGBoost casts inputs to **float32** before comparing, so `TreeEnsemble.prepare_input` rounds input rows to `input_threshold_type` (float32 for XGBoost, float64 for LightGBM/sklearn) at every entry point. Without this, comparing float64 rows against float32-derived thresholds flips ~boundary rows to different leaves than the deployed model (on California, ~25% of rows, ~2% mean prediction error, ~2e-4 EFPI error) — *not* float32 rounding, a genuine routing divergence. With it, `FastEFPI.predict` reproduces native XGBoost/LightGBM/sklearn to ~1e-6 (see `test_predict_matches_native`). Every engine and `NaiveReference` share this same rounded-input float64 backend, so they all still match bit-for-bit.
4. **Predictions are always raw margins** (`gtil_predict` uses `pred_margin=True`). The link (sigmoid for binary) is `to_prediction` in `core/result_types.py`, applied only at the metric/PDP boundary by the consumers (`core/efpi.py`, `core/pdp.py`). `base_score` lives on the full model; sub-trees carry `base_scores=[0.0]`.
5. **"row-linear" means the metric is affine in a sum of per-row terms** (coefficients may depend on the fixed labels), which gets the exact closed-form EFPI (`core/efpi.py::efpi_exact`). Exact: MSE, MAE, LogLoss, **Accuracy**, **R²** (`SS_tot` is a label-only constant), **Recall** (`TP/P`, `P` label-only constant). Sampled (`core/efpi.py::efpi_sampled`, non-separable): **F1**, **Precision** (denominators depend on the varying predicted-positive count), **AUCROC** (pairwise). `Metric.is_row_linear` drives the dispatch (in `EFPIAlgorithm.permutation_importance`); watch out — Recall is exact but Precision/F1 are not.
6. **The sampled estimator's results are independent of `batch_size`** (`permutation_importance(..., batch_size=)` caps memory at O(batch·n) by batching repetitions — one sweep pass per batch). This holds because permutations are drawn one `rng.permutation` call per repetition **in repetition order** and scores accumulate in that same order, in both the shared consumer and path_sweep's fused override — keep any edit to either loop draw-order-preserving, or the batch-invariance and NaiveReference bit-for-bit tests break. `SAMPLED_EFPI.md` documents the design.

## Module layout

- `api.py` — the public `FastEFPI(model, approach=...)` explainer + functional `permutation_importance` / `partial_dependence`. Holds the `"auto"` selection (`_select_approach`), lazy engine resolution + caching, and the numba nudge (`_print_numba_hint`). Engine construction (`_construct`) imports the compiled engines lazily.
- `model_io.py` — XGBoost / LightGBM / HistGBDT / RandomForest / ExtraTrees → treelite (via `dump_as_json`) → internal `TreeEnsemble`. `load_model` is the single entry; detects the split operator (`<` vs `<=`); rejects categorical and multiclass. Averaging ensembles (RF/ExtraTrees) are converted to additive form by `_standardize_averaging_ensemble` — folds `1/T` into every leaf, collapses a binary classifier's `[p0,p1]` vector leaf to `p1` (probability → identity link, `is_classifier=False`, no sigmoid), and flips the metadata to a single-output `kRegressor`. Everything downstream is unchanged.
- `scoring.py` — `ScoringFunction` (ABC base) and all scoring functions (MSE, MAE, R2, LogLoss, Accuracy, Recall, Precision, F1, AUCROC); each sets `is_row_linear`/`greater_is_better`.
- `core/model_operations.py` — `Tree`/`TreeEnsemble` (flat numpy node arrays), `SubtreeBuilder` (builds treelite models via `ModelBuilder`), `gtil_predict`, and `SplitValuePredictor` (the sweep). This is where the algorithm lives.
- `core/result_types.py` — `to_prediction` (margin→prediction via `is_classifier`), `PDPResult`, and the binning helpers (`bin_ids`, `interval_counts`).
- `core/efpi.py`, `core/pdp.py` — the engine-agnostic consumers (`efpi_exact`, `efpi_sampled`, `pdp`) that turn any engine's split-prediction stream into results.
- `algorithms/base.py` — `EFPIAlgorithm` ABC: the `iter_split_predictions` contract + the default `matrix_per_feature` / `permutation_importance` / `pdp` that delegate to the consumers.
- `algorithms/fast_efpi.py` — `FastEFPIAlgorithm` (`"fast"`, GTIL sweep). `algorithms/path_sweep.py` + `algorithms/numba_forest.py` — `PathSweepAlgorithm` (`"path_sweep"`, compiled per-row sweep with fused kernels). `algorithms/single_ensemble.py` — `SingleEnsembleAlgorithm` (`"single_ensemble"`, one tl2cgen-compiled multi-target ensemble). The last two import numba / tl2cgen and must stay lazily imported (only from `api._construct`).
- `reference.py` — `NaiveReference` (brute-force oracle on the same float64 backend; the correctness ground truth) and `SklearnReference` (cross-check against scikit-learn's randomized FPI / PDP).

## Testing approach

Correctness is established by matching the brute-force `NaiveReference`, not by hand-checked expected values. Exact paths must match to ~1e-4 (in practice ~1e-14); the sampled path matches `NaiveReference.importance_sampled` **bit-for-bit under a shared seed** (same feature order, same `rng.permutation` draw count), so keep those two in lockstep when editing either. The sklearn cross-check uses a loose tolerance because it runs on real float32 XGBoost with a different RNG stream. Test trees are intentionally depth 4–5 to guarantee nested same-feature splits exercise invariants 1–2.

## treelite specifics

- treelite has no Python node-walk API; structure is read from `model.dump_as_json()`.
- Prediction uses GTIL (`treelite.gtil.predict`, no compilation). Also available and relevant to planned work: `predict_per_tree` (per-tree margins, enables a whole-tree reformulation that removes the sub-tree machinery and the per-threshold `ModelBuilder.commit` bottleneck) and `TreeAnnotation.target_id`/`class_id` (per-tree output assignment, the path to multiclass/multi-output support).
- The current performance bottleneck is one `ModelBuilder.commit` per distinct threshold.
