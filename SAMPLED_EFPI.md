# Sampled FPI without the dense matrix: the fused gather and `batch_size`

This documents how the sampled permutation-importance estimator (the path used by
non-row-linear metrics: F1, Precision, AUCROC, or any custom non-separable score)
is computed with **O(batch × n)** working memory instead of **O(n × (s + k))**,
and what the `batch_size` parameter trades. `n` = rows, `s` = the feature's
distinct split thresholds, `k` = `repetitions`, T = trees, D = tree depth.

## What the estimator computes

For feature `f` and repetition `r` with permutation `π_r`, the scored prediction
vector is

```
pred_r[i] = link( margin_i( bin_f(X[π_r(i), f]) ) )
```

— row `i`'s prediction with its `f`-value replaced by the donor row `π_r(i)`'s
value. Because a tree ensemble is piecewise-constant in any single feature, row
`i`'s margin as a function of `f` takes only `s + 2` values (one per interval
between thresholds, plus the NaN bin): its **bin vector**. The estimator is the
mean metric over `k` such permuted vectors, minus the baseline score.

## The old pipeline and why it was O(n·s)

The shared consumer (`core/efpi.py::efpi_sampled`, still used by the `fast` and
`single_ensemble` engines) materializes each feature's full bin-vector **matrix**
`(n, s+2)` via `matrix_per_feature`, then gathers `permuted_bins` out of it with
one fancy-index operation. Simple and engine-agnostic, but the matrix is
O(n·s) — ~20 GB per feature on the full 11M-row HIGGS — even though each row of
it is consumed by exactly `k` lookups.

## The fused gather (path_sweep engine)

The row-by-row sweep already produces one row's bin vector at a time in an O(s)
buffer. `path_sweep_sampled_kernel` consumes it in place:

```
for each row i:                       # one masked-forest descent + sweep
    row = margin_i's bin vector       # O(s) scratch, reused
    for r in each repetition in the batch:
        out[r, i] = row[permuted_bins[r, i]]
```

(`fastefpi/algorithms/path_sweep.py`, driven by
`NumbaEngineBase.sampled_margins` and the `PathSweepAlgorithm._efpi_sampled`
override.) The metric then scores each repetition's `(n,)` vector in Python, so
**any metric works** — nothing is specialized to F1.

Per feature, the only O(n)-sized state is:

| array | shape | why |
|---|---|---|
| `permuted_bins` | `(batch, n)` int64 | the permutation information itself |
| `out_margins` | `(batch, n)` float64 | the vectors the metric scores |
| `row_bins`, `full_margin` | `(n,)` | bin ids of the real column; baseline margins |

plus O(T + D + s) kernel scratch. The `(n, s+2)` matrix never exists.

## `batch_size`: the memory ↔ time dial

`permutation_importance(..., batch_size=b)` processes the `k` repetitions in
batches of `b`. Each batch is one kernel pass (one descent + sweep per row), so:

- **memory:** O(min(b, k) · n) for the two batch arrays,
- **time:** ⌈k / b⌉ sweep passes per feature,
- **results: identical for every `b`, bit-for-bit.** Permutations are drawn in
  the same rng order (one `rng.permutation` call per repetition, in repetition
  order) and scores accumulate in the same sequence, so the floats are the same.

`batch_size=None` (default) is one batch — one sweep pass, O(k·n) memory.
Concretely at HIGGS scale (n = 11M, k = 10, ~16 bytes per rep per row):

| `batch_size` | working memory | sweep passes |
|---|---|---|
| None (=10) | ~1.8 GB | 1 |
| 2 | ~350 MB | 5 |
| 1 | ~180 MB | 10 |

For reference, the matrix pipeline needed ~20 GB per feature at that scale, and
X itself is 2.5 GB. The same `batch_size` also applies to the shared consumer
(it batches the permutation/gather arrays there too), but the matrix term
remains for those engines.

## Why O(k·n) is the floor (and O(n) costs k passes)

Each row's bin vector exists only while that row is being swept, so every
repetition must consume its lookup at that moment — which requires `π_r(i)` for
all `k` repetitions to be *available at row i*. A uniform permutation is
~n·log₂n bits of incompressible information consumed at unpredictable
positions: it cannot be streamed, aggregated per bin (the metric depends on the
row↔donor *pairing*, which is exactly what a permutation is), or regenerated in
O(1) without replacing numpy's permutations (which would break bit-for-bit
equality with `NaiveReference` and change the estimator's pedigree). So the
per-batch permutation array is irreducible; `batch_size=1` reaches O(n) by
paying one sweep pass per repetition.

## Guarantees and invariants

- **Bit-for-bit:** the fused path draws identical permutations in identical
  order to the shared consumer and to `NaiveReference.importance_sampled`, and
  gathers the identical float64 margins (`_sweep_feature` fills the matrix rows
  too), so all engines and the oracle agree exactly under a shared seed, for
  every `batch_size` (`tests/test_engines.py::test_sampled_batch_size_invariant`).
- **NaN:** the NaN bin is the last entry of the row vector; models that reject
  NaN (`supports_nan=False`) raise before the kernel runs.
- The dense `matrix_per_feature` contract is unchanged — it still serves the
  custom-row-linear-metric streaming path and remains the correctness reference.
