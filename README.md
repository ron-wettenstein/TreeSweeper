# TreeSweeper

Fast **expected feature permutation importance (EFPI)** and **partial dependence plots (PDP)** for tree ensembles — XGBoost, LightGBM, and scikit-learn HistGradientBoosting / RandomForest / ExtraTrees.

Standard permutation importance shuffles a feature at random and measures how much the model's error grows; because the shuffle is random, the result is noisy and people repeat it several times and average. **Expected** feature permutation importance is the value those repeats converge to — the exact average over *all* possible shuffles, with no randomness. For row-separable metrics (MSE, MAE, LogLoss, Accuracy, R²), `treesweeper` computes this exact expectation directly instead of sampling.

Permutation importance normally requires re-predicting the whole model on many permuted copies of the data. `treesweeper` exploits the fact that a tree's prediction is **piecewise-constant in any single feature** — it only changes at that feature's split thresholds — to compute the same quantities in a single sweep. On data of size `n` with `F` features, and a model with `T` trees, `K` nodes per tree, and depth `D`, the naive approach takes `O(n²FTD)` whereas `treesweeper` requires only `O(nTKD)`. On a 100-tree, depth-5 model over 3000 rows it computes exact EFPI roughly two orders of magnitude faster than the brute-force baseline (the exact ratio depends on hardware and tree shape), matching it to machine precision.

- **Exact** expected permutation importance for row-separable metrics (MSE, MAE, LogLoss, Accuracy, R²) — a closed form, no sampling.
- A **sampled** path (reusing the same precomputed sweep) for metrics that couple rows non-affinely (AUC-ROC, F1, Precision).
- **Full-resolution PDP** (every split point) for regressors and binary classifiers, on the model's prediction scale (sigmoid for classifiers, exp for Poisson / gamma / Tweedie objectives).
- Numerical features with **NaN** support (missing values route via the model's learned default directions), including in models that also split on **categorical** features.

## Install

```bash
pip install -e .                     # core: numpy, treelite, scikit-learn, xgboost
pip install -e ".[path-sweep]"       # + numba, for the compiled path-sweep engine
pip install -e ".[lightgbm]"         # + LightGBM model loading
pip install -e ".[test]"             # everything needed to run the test suite
```

## Quick start

```python
import numpy as np, xgboost as xgb
from treesweeper import FastEFPI, MSE, R2

X = np.random.default_rng(0).normal(size=(2000, 6))
y = np.sin(X[:, 0]) + X[:, 1] ** 2 - X[:, 2]
model = xgb.XGBRegressor(n_estimators=100, max_depth=5).fit(X, y)

fpi = FastEFPI(model)                  # approach="auto" (see Engines below)

# Exact expected permutation importance (row-separable metric -> closed form)
importance = fpi.permutation_importance(X, y, metric=MSE())
# -> {feature_index: importance}   (importance > 0 means the feature matters)

# R² is also exact (it is affine in a row-separable sum)
importance_r2 = fpi.permutation_importance(X, y, metric=R2())

# Partial dependence at every split point (reuses the same engine)
pdp = fpi.pdp(X)                       # -> {feature_index: PDPResult}
res = pdp[0]
res.thresholds                         # split points of feature 0
res.values                             # centered PDP value per interval
res.nan_value                          # PDP value when feature 0 is NaN
res.evaluate(np.array([0.0, 1.5, np.nan]))   # look up arbitrary values
res.plot()                             # plot the PDP step function (needs matplotlib)
```

There is also a one-shot functional API:

```python
from treesweeper import permutation_importance, partial_dependence
importance = permutation_importance(model, X, y, metric=MSE())   # approach="auto"
pdp = partial_dependence(model, X)
```

For binary classifiers, pass an `XGBClassifier`; predictions use the raw margin internally and the sigmoid link is applied at the metric/PDP boundary. Log-link regressors (e.g. `objective="count:poisson"`, `"reg:gamma"`, `"reg:tweedie"`, or LightGBM / HistGradientBoosting `poisson` / `gamma` / `tweedie`) work the same way with an exp link. Default metrics are `MSE` for regression and `LogLoss` for binary if none is given.

## Engines

`FastEFPI` is one API over two interchangeable engines, chosen by `approach`:

| `approach` | Engine | Needs | Notes |
|---|---|---|---|
| `"fast"` | treelite GTIL sweep | — | always available, no compile step |
| `"path_sweep"` | compiled per-row sweep | `numba` | ~10× faster on large problems; one-time ~8 s first-run compile (cached) |
| `"auto"` (default) | picks for you | — | `"fast"` for small problems (where a compile step would dominate) or when numba is missing, else `"path_sweep"` |

All engines share one float64 backend and one set of scoring consumers, so they agree with each other (and with the brute-force oracle) to machine precision; the sampled path is bit-for-bit identical across engines under a shared seed. The engine is resolved on the first call (so `"auto"` can see the row count) and cached, so a single `FastEFPI` computes both importance and PDP from one construction; `fpi.approach_used` reports which engine was chosen.

## Metrics

| Metric | Row-separable | Path |
|---|---|---|
| `MSE`, `MAE`, `LogLoss`, `Accuracy`, `R2`, `Recall` | yes | exact closed form |
| `F1`, `Precision`, `AUCROC`, `Correlation` | no | sampled (`repetitions` required) |

A metric is exact when it's an affine function of a sum of per-row terms. This includes some surprises: `R2` (`SS_tot` is a label-only constant) and `Recall` (`TP/P`, and `P` is a label-only constant). `Precision`/`F1` are *not* exact — their denominators depend on the predicted-positive count, which varies under permutation.


## How it works

For each feature, `SplitValuePredictor` produces the full-model prediction for every constant interval of that feature via a telescoping sweep over its sorted split thresholds:

- **Seed** (leftmost interval): `original − seed_model@X + seed_model@(value below the min threshold)`, where `seed_model` bundles the *topmost* sub-trees splitting on the feature so each tree's contribution is counted exactly once.
- **Each threshold**: `running += group@th − group@prev`, where `group` bundles all sub-trees splitting on the feature at that threshold.
- **NaN**: computed like the seed with the feature set to NaN (routes via the learned default direction).

PDP averages these interval predictions; EFPI weights them by how many rows fall in each interval (exact path) or gathers them under random permutations (sampled path). See `fast_fpi.txt` for the full derivation.

## Correctness

Everything is validated against a brute-force oracle rather than hand-checked numbers:

- `NaiveReference` — re-predicts the full model on explicitly modified data (exact n-replacement expectation, sampled shuffles). The fast paths match it to ~1e-14.
- `SklearnReference` — cross-check against `sklearn.inspection.permutation_importance` / `partial_dependence`.

```bash
python -m pytest tests/test_correctness.py -q          # full suite
python -m pytest tests/test_correctness.py -q -k nan   # NaN tests only
```

## Package layout

| Module | Responsibility |
|---|---|
| `api.py` | The public `FastEFPI` explainer + functional wrappers; `approach` selection |
| `model_io.py` | Parse XGBoost / LightGBM / sklearn → treelite (via JSON) → internal `TreeEnsemble` |
| `scoring.py` | `ScoringFunction` and all metrics (`is_row_linear` / `greater_is_better`) |
| `core/model_operations.py` | `Tree`/`TreeEnsemble`, `SubtreeBuilder`, the `SplitValuePredictor` sweep, GTIL prediction |
| `core/result_types.py` | `PDPResult`, the margin→prediction link, and the binning helpers |
| `core/efpi.py`, `core/pdp.py` | Engine-agnostic EFPI (exact + sampled) and PDP consumers |
| `algorithms/efpi_algorithm.py` | `EFPIAlgorithm` ABC (split-prediction contract + shared consumers) and `FastEFPIAlgorithm`, the `fast` engine (GTIL sweep) |
| `algorithms/path_sweep.py`, `algorithms/numba_forest.py` | `path_sweep` engine (compiled per-row sweep) |
| `reference.py` | `NaiveReference` (oracle) and `SklearnReference` (cross-check) |

## Scope

v1 targets **numerical features**, **regression and binary classification**, across XGBoost, LightGBM, and scikit-learn HistGradientBoosting / RandomForest / ExtraTrees. Models with **categorical splits** (XGBoost `enable_categorical`, LightGBM `categorical_feature`, HistGradientBoosting `categorical_features`) are supported: the sweep needs an order only on the feature being swept, so every numerical feature gets its exact EFPI and full PDP while categorical splits simply route rows as in the native model. The categorical features themselves are not swept and are absent from the results (`load_model(model).categorical_features` lists them). One caveat: for HistGradientBoosting, a category never seen in training routes to the non-listed side rather than scikit-learn's missing-value direction (treelite's importer behavior), so explain such models on data with known categories. Multiclass is rejected at parse time. The model's output link may be identity, sigmoid, or exp; other output transforms (e.g. XGBoost `binary:hinge` / `binary:logitraw`, LightGBM `cross_entropy_lambda` / `reg_sqrt` / a scaled `sigmoid`) are rejected at parse time. Averaging ensembles (RandomForest / ExtraTrees, LightGBM `boosting_type="rf"`) are converted to an equivalent additive form (`1/T` folded into the leaves; a scikit-learn binary classifier's per-class vector leaf collapsed to the positive-class probability), so the same algorithm handles them; a scikit-learn forest classifier therefore predicts a probability with an identity link (no sigmoid), while a LightGBM rf keeps its objective's link. Missing values are supported and follow the model's learned default directions. Prediction runs in float64 for an exact additive decomposition.
