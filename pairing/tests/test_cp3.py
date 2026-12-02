import numpy as np
import pandas as pd

from pairing.experiments import cp3


def test_effective_budget_reuses_scores_and_cpu_times(monkeypatch):
    params = cp3.MODEL_CONFIGS["original"]["parameters"]
    monkeypatch.setitem(params, "n_estimators", 4)
    X = np.random.default_rng(42).normal(size=(80, 8))
    y = np.tile([0, 1], 40)
    rows = pd.DataFrame(cp3.evaluate("example", X, y, np.arange(60), np.arange(60, 80), 0, [0]))
    by_name = rows.set_index("model")
    assert set(by_name.index) == set(cp3.MODELS) and len(rows) == 9
    for mode in cp3.RADII:
        for size in (10, 20, "all"):
            row = by_name.loc[f"{size}_{mode}"]
            assert row.effective_features == 8 and row.timed_model == f"10_{mode}"
            assert row.average_precision == by_name.loc[f"10_{mode}"].average_precision
            assert row.fit_cpu_s == by_name.loc[f"10_{mode}"].fit_cpu_s


def test_real_effect_uses_one_paired_difference_per_dataset():
    rows = []
    for dataset, gain in [("a", .3), ("b", -.1)]:
        for seed in range(3):
            for name in cp3.MODELS:
                score = .4 + (gain if name == "10_shuffled" else 0)
                rows.append(dict(dataset=dataset, model=name, split=0, seed=seed,
                                 average_precision=score, roc_auc=score, uncovered_fraction=.25,
                                 fit_cpu_s=1., score_cpu_s=.1))
    summary, effects = cp3.summarize(pd.DataFrame(rows), "real")
    assert len(effects) == 24 and (effects.n_units == 2).all()
    assert (summary.coverage == .75).all()
    row = effects.query("candidate == '10_shuffled' and control == 'all_shuffled'").iloc[0]
    np.testing.assert_allclose(row.delta_mean, .1)
    assert row.wins == row.losses == 1
