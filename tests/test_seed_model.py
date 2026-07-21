"""Equivalence of the merged `seed_model` against the original `original_seed_alg`.

The merged construction encodes each source tree's topmost-f-node sub-trees as a
single pruned tree instead of one treelite tree per f-node. It must compute the same
seed margin, row for row, at every probe value the sweep uses: the actual data X, the
below-min-threshold value (all f-splits routed left), and NaN. Only the GTIL tree
summation order differs, so agreement is tight but not bit-for-bit.

Run with: pytest -q tests/test_seed_model.py
"""
from __future__ import annotations

import numpy as np
import pytest

from test_correctness import _ALL_MODEL_CASES, _make_fitted_model

from treesweeper.model_io import load_model
from treesweeper.core.model_operations import SubtreeBuilder, gtil_predict


def _probe_values(ens, X, feature):
    """The three column values the sweep evaluates the seed model at."""
    Xi = ens.prepare_input(X)
    thresholds = ens.distinct_thresholds(feature)
    f_lowest = float(np.nextafter(np.float64(thresholds[0]), -np.inf))
    values = [("at_X", None), ("at_lowest", f_lowest)]
    if ens.supports_nan:
        values.append(("at_nan", np.nan))
    return Xi, values


@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_seed_model_matches_original(family, binary, nan):
    model, X, _ = _make_fitted_model(family, binary, nan)
    ens = load_model(model)
    builder = SubtreeBuilder(ens)

    for feature in ens.features_with_splits():
        new_model = builder.seed_model(feature)
        old_model = builder.original_seed_alg(feature)
        Xi, probes = _probe_values(ens, X, feature)

        for label, replacement in probes:
            data = Xi.copy()
            if replacement is not None:
                data[:, feature] = replacement
            new_pred = gtil_predict(new_model, data)
            old_pred = gtil_predict(old_model, data)
            np.testing.assert_allclose(
                new_pred, old_pred, atol=1e-11, rtol=1e-11,
                err_msg=f"feature {feature} probe {label}",
            )


@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_seed_model_has_fewer_trees(family, binary, nan):
    """The whole point: the merge produces no more treelite trees than the original
    (one per source tree that splits on f, vs one per topmost f-node)."""
    import json

    model, X, _ = _make_fitted_model(family, binary, nan)
    ens = load_model(model)
    builder = SubtreeBuilder(ens)

    def n_trees(m):
        return len(json.loads(m.dump_as_json())["trees"])

    for feature in ens.features_with_splits():
        assert n_trees(builder.seed_model(feature)) <= n_trees(builder.original_seed_alg(feature))
