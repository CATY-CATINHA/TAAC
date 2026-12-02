import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from lid_analysis.lid import estimate_lid
from pairing.experiments import cp4
from pairing.subspace_pairing import MixedSubspaceADERH, RandomSubspaceADERH


def test_assignment_matches_training_anchors_and_preserves_every_geometry():
    X = np.random.default_rng(42).normal(size=(75, 27))
    params = dict(n_estimators=13, n=8, random_state=5)
    adaptive = MixedSubspaceADERH(**params, assignment="lid").fit(X)
    control = MixedSubspaceADERH(**params, assignment="permuted").fit(X)
    cyclic = MixedSubspaceADERH(**params).fit(X)
    lid = estimate_lid(X)
    for i, seed in enumerate(adaptive._seeds):
        anchors = np.random.RandomState(seed).choice(len(X), params["n"], replace=False)
        assert adaptive.anchor_medians_[i] == pytest.approx(np.median(lid[anchors]))
    order = np.argsort(-adaptive.anchor_medians_)
    expected = np.sort(cyclic.requested_features_)
    np.testing.assert_array_equal(adaptive.requested_features_[order], expected)
    np.testing.assert_array_equal(np.sort(control.requested_features_), expected)
    assert not np.array_equal(adaptive.requested_features_, control.requested_features_)
    for width in adaptive.BUDGETS:
        single = RandomSubspaceADERH(**params, max_features=width, shuffle_radii=True).fit(X)
        for i in np.flatnonzero(adaptive.requested_features_ == width):
            np.testing.assert_array_equal(adaptive._centers[i], single._centers[i])
            np.testing.assert_array_equal(adaptive._sq_radii[i], single._sq_radii[i])
            np.testing.assert_array_equal(adaptive._feature_indices[i], single._feature_indices[i])
    np.testing.assert_array_equal(clone(control).fit(X, np.zeros(len(X))).decision_scores_,
                                  control.decision_scores_)


@pytest.mark.parametrize("rule", ["fixed", "lid", "permuted"])
def test_collapsed_dimensions_reproduce_frozen_scores(rule):
    a, b = np.split(np.random.default_rng(31).normal(size=(60, 5)), [40])
    params = dict(n_estimators=11, n=8, random_state=7)
    mixed = MixedSubspaceADERH(**params, assignment=rule).fit(a)
    frozen = RandomSubspaceADERH(**params, max_features=10, shuffle_radii=True).fit(a)
    np.testing.assert_array_equal(mixed.decision_scores_, frozen.decision_scores_)
    np.testing.assert_array_equal(mixed.decision_function(b), frozen.decision_function(b))
    np.testing.assert_array_equal(mixed.predict(b), frozen.predict(b))


@pytest.mark.parametrize(("size", "reason"), [(12, "insufficient_neighbours"), (40, "undefined_lid")])
def test_lid_fallback_uses_fixed_assignment(size, reason):
    X = np.ones((size, 12))
    model = MixedSubspaceADERH(n=5, n_estimators=7, assignment="lid").fit(X)
    assert model.assignment_reason_ == reason
    np.testing.assert_array_equal(model.effective_features_, [5, 10, 12, 5, 10, 12, 5])


def test_experiment_records_paired_costs_and_budgets(monkeypatch):
    for config in ("original", cp4.CANDIDATE):
        monkeypatch.setitem(cp4.MODEL_CONFIGS[config]["parameters"], "n_estimators", 7)
    X = np.random.default_rng(15).normal(size=(70, 11))
    rows = pd.DataFrame(cp4.evaluate("example", X, np.arange(70) % 2, np.arange(50),
                                     np.arange(50, 70), 0, [1, 3]))
    assert len(rows) == 10 and set(rows.model) == set(cp4.MODELS)
    mixed = rows[rows.model.str.startswith("mix_")]
    assert (mixed[["n_budget_5", "n_budget_10", "n_budget_20"]].sum(axis=1) == 7).all()
    _, effects = cp4.summarize(rows, "real", cp4.CONTRASTS)
    assert (effects.n_units == 1).all() and len(effects) == 12
