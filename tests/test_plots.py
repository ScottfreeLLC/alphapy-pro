"""Regression coverage for the standalone classifier plots."""

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import LogisticRegression

from alphapy.globals import ModelType, Partition
from alphapy.model import Model
from alphapy.plots import plot_boundary, plot_partial_dependence


@pytest.fixture
def samples():
    X = np.random.default_rng(13).normal(size=(40, 3))
    return X, np.where(X[:, 2] > X[:, 0], "up", "down")


@pytest.mark.parametrize("as_frame", [False, True])
def test_boundary_predicts_on_selected_grid(samples, tmp_path, monkeypatch, as_frame):
    X, y = samples
    model = Model(
        {
            "algorithms": ["LR"],
            "model_type": ModelType.classification,
            "run_dir": str(tmp_path),
        }
    )
    (tmp_path / "plots").mkdir()
    model.X_test = pl.DataFrame(X) if as_frame else X
    model.y_test = y
    model.feature_names = ["a", "b", "c"]
    model.feature_map["support_uni"] = [True, False, True]
    est = LogisticRegression().fit(X[:, [0, 2]], y)
    model.estimators["LR"] = est
    predict = est.predict_proba
    grids = []

    def record_grid(grid):
        grids.append(np.asarray(grid))
        return predict(grid)

    monkeypatch.setattr(est, "predict_proba", record_grid)
    plot_boundary(model, Partition.test, f1=0, f2=2)
    (grid,) = grids
    assert grid.shape == (10000, 2)
    np.testing.assert_allclose(grid.min(axis=0), X[:, [0, 2]].min(axis=0))
    np.testing.assert_allclose(grid.max(axis=0), X[:, [0, 2]].max(axis=0))
    assert (tmp_path / "plots/boundary_test.png").read_bytes().startswith(b"\x89PNG")


def test_partial_dependence_writes_figure(samples, tmp_path):
    X, y = samples
    est = LogisticRegression().fit(X, y)
    plot_partial_dependence(
        est, X, [0, 2], ["a", "b", "c"], "lr", 1, directory=str(tmp_path)
    )
    assert (tmp_path / "partial_dependence_lr.png").read_bytes().startswith(b"\x89PNG")
