import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pairing.experiments import cp4, cp5


@pytest.mark.parametrize("column", ["dataset", "file", "sha256"])
def test_rejects_reuse_across_panels(column):
    previous = dict(dataset="before", file="1_A.npz", sha256="abc")
    current = dict(dataset="after", file="Classical/2_B.npz", sha256="def")
    current[column] = "Classical/1_A.npz" if column == "file" else previous[column].upper()
    with pytest.raises(ValueError, match=column):
        cp5.check_holdout(pd.DataFrame([current]), pd.DataFrame([previous]))


def test_download_to_empty_cache_uses_relative_source_path(tmp_path):
    name = "CV_by_ResNet18/example.npz"
    source = tmp_path / "source" / name
    source.parent.mkdir(parents=True)
    X, y = np.arange(60).reshape(20, 3), np.arange(20) % 2
    np.savez(source, X=X, y=y)
    row = SimpleNamespace(dataset="example", file=name, n=20, d=3, anomalies=10,
                          sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    cache = tmp_path / "cache"
    cp5.verified_data(row, cache, download=True, source=(tmp_path / "source").as_uri() + "/")
    a, b = cp5.verified_data(row, cache)
    np.testing.assert_array_equal(a, X)
    np.testing.assert_array_equal(b, y)


def test_cp5_executes_only_frozen_models_and_preserves_cp4_metrics(monkeypatch):
    for config in ("original", cp4.CANDIDATE):
        monkeypatch.setitem(cp4.MODEL_CONFIGS[config]["parameters"], "n_estimators", 5)
    X = np.random.default_rng(42).normal(size=(80, 21))
    args = ("fixture", X, np.arange(80) % 2, np.arange(60), np.arange(60, 80), 0, [1])
    old = pd.DataFrame(cp4.evaluate(*args)).set_index("model")

    def fake_suite(suite, cache, *, evaluate, manifest, source, real_datasets):
        assert manifest == cp5.HOLDOUT and real_datasets == ["fixture"]
        return evaluate(*args)

    monkeypatch.setattr(cp5, "run_suite", fake_suite)
    new = pd.DataFrame(cp5.run_unit("fixture", "real", Path("."))).set_index("model")
    assert tuple(new.index) == cp5.MODELS
    cols = ["average_precision", "roc_auc", "uncovered_fraction"]
    pd.testing.assert_frame_equal(new[cols], old.loc[new.index, cols], check_exact=True)
