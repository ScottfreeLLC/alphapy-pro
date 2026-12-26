"""Metric dispatch and error handling across model types."""

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from alphapy.estimators import single_threaded_clone
from alphapy.globals import ModelType, Partition
from alphapy.model import Model, generate_metrics


def make_model(kind):
    model = Model({"algorithms": ["TEST"], "model_type": kind})
    model.y_test = pd.Series([0, 1, 0, 1])
    model.preds["TEST", Partition.test] = np.array([0, 1, 0, 1])
    return model


def test_bad_probabilities_do_not_suppress_label_metrics():
    model = make_model(ModelType.classification)
    model.probas["TEST", Partition.test] = np.array([np.nan] * 4)
    _, generated = generate_metrics(model, Partition.test)
    assert generated
    assert model.metrics["TEST", Partition.test, "accuracy"] == 1
    assert model.metrics["TEST", Partition.test, "f1_weighted"] == 1
    assert ("TEST", Partition.test, "roc_auc") not in model.metrics


def test_metric_interrupt_propagates(monkeypatch):
    def interrupt(*args):
        raise KeyboardInterrupt

    model = make_model(ModelType.regression)
    monkeypatch.setattr("alphapy.model.mean_absolute_error", interrupt)
    with pytest.raises(KeyboardInterrupt):
        generate_metrics(model, Partition.test)


@pytest.mark.parametrize(
    "targets",
    [pl.DataFrame({"y": [None, None]}), pd.Series([1, 1]), pd.Series(dtype=float)],
)
def test_inference_and_constant_targets_skip_metrics(targets):
    model = make_model(ModelType.regression)
    model.y_test = targets
    assert generate_metrics(model, Partition.test) == (model, False)
    assert not model.metrics


def test_regression_includes_blend_and_preserves_loss_keys():
    model = make_model(ModelType.regression)
    model.algolist.append("OTHER")
    for name in ("OTHER", "BLEND"):
        model.preds[name, Partition.test] = np.zeros(4)
    generate_metrics(model, Partition.test)
    assert model.metrics["TEST", Partition.test, "r2"] == 1
    assert model.metrics["BLEND", Partition.test, "neg_mean_absolute_error"] == 0.5


def test_ranking_uses_group_boundaries():
    model = make_model(ModelType.ranking)
    model.groups_test = [2, 2]
    model.preds["TEST", Partition.test] = np.array([0, 1, 1, 0])
    generate_metrics(model, Partition.test)
    assert model.metrics["TEST", Partition.test, "kendall_tau"] == pytest.approx(0)


def test_parallel_search_limits_only_the_cloned_estimator():
    estimator = RandomForestClassifier(n_jobs=4)
    pipeline = Pipeline([("estimator", estimator)])
    assert single_threaded_clone(pipeline).named_steps["estimator"].n_jobs == 1
    assert single_threaded_clone(estimator).n_jobs == 1
    assert estimator.n_jobs == 4
