################################################################################
#
# Package   : AlphaPy
# Module    : model
# Created   : July 11, 2013
#
# Copyright 2020 ScottFree Analytics LLC
# Mark Conway & Robert D. Scott II
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
################################################################################


#
# Suppress Warnings
#

import warnings

import pandas as pd
import polars as pl
from sklearn.exceptions import ConvergenceWarning

warnings.simplefilter(action="ignore", category=DeprecationWarning)
warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)
warnings.simplefilter(action="ignore", category=ConvergenceWarning)


#
# Imports
#

import importlib.metadata
import json
import logging
import os
import sys
from copy import copy
from datetime import datetime

import joblib
import numpy as np
import yaml
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    dcg_score,
    explained_variance_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    ndcg_score,
    precision_score,
    r2_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from venn_abers import VennAbersCalibrator

from alphapy.estimators import scorers, worker_jobs, xgb_score_map
from alphapy.features import feature_scorers
from alphapy.frame import write_frame
from alphapy.globals import (
    PSEP,
    SSEP,
    USEP,
    Encoders,
    ModelType,
    Objective,
    Partition,
    Scalers,
    datasets,
)

#
# Initialize logger
#

logger = logging.getLogger(__name__)


#
# Class Model
#
# model unifies algorithms and we use hasattr to list the available attrs for each
# algorithm so users can query an algorithm and get the list of attributes
#


class Model:
    """Create a new model.

    Parameters
    ----------
    specs : dict
        The model specifications obtained by reading the ``model.yml``
        file.

    Attributes
    ----------
    specs : dict
        The model specifications.
    df_X_train : pandas.DataFrame
        Original train features.
    df_y_train : pandas.Series
        Original train target.
    df_X_test  : pandas.DataFrame
        Original test features.
    df_y_test  : pandas.Series
        Original test target.
    X_train : pandas.DataFrame
        Selected train features in matrix format.
    y_train : pandas.Series
        Training labels in vector format.
    groups_train : numpy.array
        Group sizes for the training data.
    X_test  : pandas.DataFrame
        Selected test features in matrix format.
    y_test  : pandas.Series
        Test labels in vector format.
    groups_test : numpy.array
        Groups sizes for the test data.
    algolist : list
        Algorithms to use in training.
    estimators : dict
        Dictionary of estimators (key: algorithm)
    importances : dict
        Feature Importances (key: algorithm)
    coefs : dict
        Coefficients, if applicable (key: algorithm)
    support : dict
        Support Vectors, if applicable (key: algorithm)
    preds : dict
        Predictions or labels (keys: algorithm, partition)
    probas : dict
        Probabilities from classification (keys: algorithm, partition)
    metrics : dict
        Model evaluation metrics (keys: algorith, partition, metric)

    Raises
    ------
    KeyError
        Model specs must include the key *algorithms*, which is
        stored in ``algolist``.

    """

    # __init__

    def __init__(self, specs):
        # specifications
        self.specs = specs
        # data in memory
        self.df_X_train = None
        self.df_y_train = None
        self.df_X_test = None
        self.df_y_test = None
        # transformed train/test
        self.X_train = None
        self.y_train = None
        self.groups_train = None
        self.X_test = None
        self.y_test = None
        self.groups_test = None
        # test labels
        self.test_labels = False
        # datasets
        self.train_file = datasets[Partition.train]
        self.test_file = datasets[Partition.test]
        # algorithms
        try:
            self.algolist = self.specs["algorithms"]
        except:
            raise KeyError("Model specs must include the key: algorithms")
        self.best_algo = None
        # feature names
        self.feature_names = []
        # names of the raw window block (the sequence section), after the tabular columns
        self.window_names = []
        # feature map
        self.feature_map = {}
        # Key: (algorithm)
        self.estimators = {}
        self.uncalibrated = (
            {}
        )  # the full fit of a calibrated algorithm, for explanations
        self.importances = {}
        self.coefs = {}
        self.support = {}
        self.fnames_algo = {}
        self.lofo_df = {}
        # Keys: (algorithm, partition)
        self.preds = {}
        self.probas = {}
        # Keys: (algorithm, partition, metric)
        self.metrics = {}

    # __str__

    def __str__(self):
        return self.name

    # __getnewargs__

    def __getnewargs__(self):
        return (self.specs,)


#
# Function get_model_config
#


def get_model_config(directory="."):
    r"""Read in the configuration file for AlphaPy.

    Parameters
    ----------
    directory : str
        The directory specifying the location of the configuration file.

    Returns
    -------
    cfg : dict
        The original configuration specifications.
    specs : dict
        The parameters for controlling AlphaPy.

    Raises
    ------
    ValueError
        Unrecognized value of a ``model.yml`` field.

    """

    logger.info("Model Configuration")

    # Read the configuration file

    full_path = SSEP.join([directory, "config", "model.yml"])
    with open(full_path, "r") as ymlfile:
        cfg = yaml.safe_load(ymlfile)

    # Store configuration parameters in dictionary

    specs = {}

    # Section: project [this section must be first]

    project_section = cfg["project"]
    specs["directory"] = project_section["directory"]
    specs["extension"] = project_section["file_extension"]
    specs["live_results"] = project_section["live_results"]
    specs["submission_file"] = project_section["submission_file"]
    specs["submit_probas"] = project_section["submit_probas"]

    # Section: data

    data_section = cfg["data"]
    specs["drop"] = data_section["drop"]
    specs["features"] = data_section["features"]
    specs["sentinel"] = data_section["sentinel"]
    specs["separator"] = data_section["separator"]
    specs["shuffle"] = data_section["shuffle"]
    specs["split"] = data_section["split"]

    # Section: features

    # clustering
    features_section = cfg["features"]
    specs["clustering"] = features_section["clustering"]["option"]
    specs["cluster_min"] = features_section["clustering"]["minimum"]
    specs["cluster_max"] = features_section["clustering"]["maximum"]
    specs["cluster_inc"] = features_section["clustering"]["increment"]
    # counts
    specs["counts"] = features_section["counts"]["option"]
    # encoding
    specs["rounding"] = features_section["encoding"]["rounding"]
    # determine whether or not encoder is valid
    encoders = {x.name: x.value for x in Encoders}
    encoder = features_section["encoding"]["type"]
    if encoder in encoders:
        specs["encoder"] = Encoders(encoders[encoder])
    else:
        raise ValueError("model.yml features:encoding:type %s unrecognized" % encoder)
    # factors
    specs["factors"] = features_section["factors"]
    # interactions
    specs["interactions"] = features_section["interactions"]["option"]
    specs["isample_pct"] = features_section["interactions"]["sampling_pct"]
    specs["poly_degree"] = features_section["interactions"]["poly_degree"]
    # isomap
    specs["isomap"] = features_section["isomap"]["option"]
    specs["iso_components"] = features_section["isomap"]["components"]
    specs["iso_neighbors"] = features_section["isomap"]["neighbors"]
    # LOFO
    specs["fs_lofo"] = features_section["lofo"]["option"]
    specs["fs_lofo_algorithms"] = features_section["lofo"].get("algorithms", [])
    # log transformation
    specs["log_transform"] = features_section["log_transform"]["option"]
    specs["pvalue_level"] = features_section["log_transform"]["pvalue_level"]
    # low-variance features
    specs["lv_remove"] = features_section["variance"]["option"]
    specs["lv_threshold"] = features_section["variance"]["threshold"]
    # NumPy
    specs["numpy"] = features_section["numpy"]["option"]
    # pca
    specs["pca"] = features_section["pca"]["option"]
    specs["pca_min"] = features_section["pca"]["minimum"]
    specs["pca_max"] = features_section["pca"]["maximum"]
    specs["pca_inc"] = features_section["pca"]["increment"]
    specs["pca_whiten"] = features_section["pca"]["whiten"]
    # Scaling
    specs["scaler_option"] = features_section["scaling"]["option"]
    # determine whether or not scaling type is valid
    scaler_types = {x.name: x.value for x in Scalers}
    scaler_type = features_section["scaling"]["type"]
    if scaler_type in scaler_types:
        specs["scaler_type"] = Scalers(scaler_types[scaler_type])
    else:
        raise ValueError(
            "model.yml features:scaling:type %s unrecognized" % scaler_type
        )
    # SciPy
    specs["scipy"] = features_section["scipy"]["option"]
    # text
    specs["ngrams_max"] = features_section["text"]["ngrams"]
    specs["vectorize"] = features_section["text"]["vectorize"]
    # t-sne
    specs["tsne"] = features_section["tsne"]["option"]
    specs["tsne_components"] = features_section["tsne"]["components"]
    specs["tsne_learn_rate"] = features_section["tsne"]["learning_rate"]
    specs["tsne_perplexity"] = features_section["tsne"]["perplexity"]
    # univariate
    specs["fs_univariate"] = features_section["univariate"]["option"]
    specs["fs_uni_pct"] = features_section["univariate"]["percentage"]
    specs["fs_uni_grid"] = features_section["univariate"]["uni_grid"]
    score_func = features_section["univariate"]["score_func"]
    if score_func in feature_scorers:
        specs["fs_uni_score_func"] = feature_scorers[score_func]
    else:
        raise ValueError(
            "model.yml features:univariate:score_func %s unrecognized" % score_func
        )

    # Section: model

    model_section = cfg["model"]
    specs["algorithms"] = model_section["algorithms"]
    specs["cv_folds"] = model_section["cv_folds"]
    # optional: time-ordered folds over a block column (for example a date), with an embargo in blocks
    cv_blocks = model_section.get("cv_time_blocks") or {}
    specs["cv_blocks_column"] = (
        cv_blocks.get("column") if cv_blocks.get("option") else None
    )
    specs["cv_blocks_embargo"] = int(cv_blocks.get("embargo", 1))
    # determine whether or not model type is valid
    model_types = {x.name: x.value for x in ModelType}
    model_type = model_section["type"]
    if model_type in model_types:
        specs["model_type"] = ModelType(model_types[model_type])
    else:
        raise ValueError("model.yml model:type %s unrecognized" % model_type)
    # end of model type
    specs["n_estimators"] = model_section["estimators"]
    specs["scorer"] = model_section["scoring_function"]
    # calibration
    specs["calibration"] = model_section["calibration"]["option"]
    specs["cal_type"] = model_section["calibration"]["type"]
    # grid search / optuna
    grid_search_cfg = model_section.get("grid_search", {})
    if isinstance(grid_search_cfg, bool):
        specs["grid_search"] = grid_search_cfg
    else:
        specs["grid_search"] = grid_search_cfg.get("option", False)
    specs["optuna_trials"] = model_section.get("optuna_trials", 100)
    specs["optuna_timeout"] = model_section.get("optuna_timeout", None)
    # ranking
    specs["rank_group_id"] = model_section["ranking"]["group_id"]
    specs["rank_group_size"] = model_section["ranking"]["group_size"]
    # rfe
    specs["rfe"] = model_section["rfe"]["option"]
    specs["rfe_step"] = model_section["rfe"]["step"]
    # target
    specs["target"] = model_section["target"]
    # time series
    specs["ts_option"] = model_section["time_series"]["option"]
    specs["ts_date_index"] = model_section["time_series"]["date_index"]
    specs["ts_forecast"] = model_section["time_series"]["forecast"]
    specs["ts_n_lags"] = model_section["time_series"]["n_lags"]
    specs["ts_group_id"] = model_section["time_series"]["group_id"]
    specs["ts_leaders"] = model_section["time_series"]["leaders"]
    if specs["ts_option"] and specs["shuffle"]:
        logger.info("Time Series is enabled, turning off Shuffling")
        specs["shuffle"] = False

    # Section: pipeline

    pipeline_section = cfg["pipeline"]
    n_jobs_cfg = pipeline_section["number_jobs"]
    if n_jobs_cfg == -1:
        # Auto-detect: use half of available CPUs to leave room for nested parallelism
        cpu_count = os.cpu_count() or 4
        n_jobs = max(1, cpu_count // 2)
        logger.info("Auto-detected %d CPUs, using n_jobs=%d", cpu_count, n_jobs)
    else:
        n_jobs = n_jobs_cfg
    specs["n_jobs"] = n_jobs
    specs["seed"] = pipeline_section["seed"]
    specs["verbosity"] = pipeline_section["verbosity"]

    # Section: plots

    plots_section = cfg["plots"]
    specs["calibration_plot"] = plots_section["calibration"]
    specs["confusion_matrix"] = plots_section["confusion_matrix"]
    specs["importances"] = plots_section["importances"]
    specs["learning_curve"] = plots_section["learning_curve"]
    specs["roc_curve"] = plots_section["roc_curve"]
    specs["shap"] = plots_section.get("shap", False)

    # Section: sequence (optional): raw windows for algorithms that learn their own features

    sequence_section = cfg.get("sequence") or {}
    specs["sequence"] = sequence_section if sequence_section.get("option") else None
    specs["shap_samples"] = plots_section.get("shap_samples", 2000)

    # Section: transforms

    try:
        specs["transforms"] = cfg["transforms"]
    except:
        specs["transforms"] = None
        logger.info("No transforms Found")

    # Section: xgboost

    specs["esr"] = cfg["xgboost"]["stopping_rounds"]

    # Log the configuration parameters

    logger.info("MODEL PARAMETERS:")
    logger.info("algorithms        = %s", specs["algorithms"])
    logger.info("calibration       = %r", specs["calibration"])
    logger.info("cal_type          = %s", specs["cal_type"])
    logger.info("calibration_plot  = %r", specs["calibration"])
    logger.info("clustering        = %r", specs["clustering"])
    logger.info("cluster_inc       = %d", specs["cluster_inc"])
    logger.info("cluster_max       = %d", specs["cluster_max"])
    logger.info("cluster_min       = %d", specs["cluster_min"])
    logger.info("confusion_matrix  = %r", specs["confusion_matrix"])
    logger.info("counts            = %r", specs["counts"])
    logger.info("cv_folds          = %d", specs["cv_folds"])
    logger.info("directory         = %s", specs["directory"])
    logger.info("extension         = %s", specs["extension"])
    logger.info("drop              = %s", specs["drop"])
    logger.info("encoder           = %r", specs["encoder"])
    logger.info("esr               = %d", specs["esr"])
    logger.info("factors           = %s", specs["factors"])
    logger.info("features [X]      = %s", specs["features"])
    logger.info("fs_lofo           = %r", specs["fs_lofo"])
    logger.info("fs_lofo_algorithms= %r", specs["fs_lofo_algorithms"])
    logger.info("fs_univariate     = %r", specs["fs_univariate"])
    logger.info("fs_uni_grid       = %s", specs["fs_uni_grid"])
    logger.info("fs_uni_pct        = %d", specs["fs_uni_pct"])
    logger.info("fs_uni_score_func = %s", specs["fs_uni_score_func"])
    logger.info("grid_search       = %r", specs["grid_search"])
    logger.info("optuna_trials     = %d", specs["optuna_trials"])
    logger.info("optuna_timeout    = %s", specs["optuna_timeout"])
    logger.info("importances       = %r", specs["importances"])
    logger.info("interactions      = %r", specs["interactions"])
    logger.info("isomap            = %r", specs["isomap"])
    logger.info("iso_components    = %d", specs["iso_components"])
    logger.info("iso_neighbors     = %d", specs["iso_neighbors"])
    logger.info("isample_pct       = %d", specs["isample_pct"])
    logger.info("learning_curve    = %r", specs["learning_curve"])
    logger.info("live_results      = %r", specs["live_results"])
    logger.info("log_transform     = %r", specs["log_transform"])
    logger.info("lv_remove         = %r", specs["lv_remove"])
    logger.info("lv_threshold      = %f", specs["lv_threshold"])
    logger.info("model_type        = %r", specs["model_type"])
    logger.info("n_estimators      = %d", specs["n_estimators"])
    logger.info("n_jobs            = %d", specs["n_jobs"])
    logger.info("ngrams_max        = %d", specs["ngrams_max"])
    logger.info("numpy             = %r", specs["numpy"])
    logger.info("pca               = %r", specs["pca"])
    logger.info("pca_inc           = %d", specs["pca_inc"])
    logger.info("pca_max           = %d", specs["pca_max"])
    logger.info("pca_min           = %d", specs["pca_min"])
    logger.info("pca_whiten        = %r", specs["pca_whiten"])
    logger.info("poly_degree       = %d", specs["poly_degree"])
    logger.info("pvalue_level      = %f", specs["pvalue_level"])
    logger.info("rank_group_id     = %s", specs["rank_group_id"])
    logger.info("rank_group_size   = %s", specs["rank_group_size"])
    logger.info("rfe               = %r", specs["rfe"])
    logger.info("rfe_step          = %d", specs["rfe_step"])
    logger.info("roc_curve         = %r", specs["roc_curve"])
    logger.info("shap              = %r", specs["shap"])
    logger.info("sequence          = %r", specs["sequence"])
    logger.info("rounding          = %d", specs["rounding"])
    logger.info("scaler_option     = %r", specs["scaler_option"])
    logger.info("scaler_type       = %r", specs["scaler_type"])
    logger.info("scipy             = %r", specs["scipy"])
    logger.info("scorer            = %s", specs["scorer"])
    logger.info("seed              = %d", specs["seed"])
    logger.info("sentinel          = %d", specs["sentinel"])
    logger.info("separator         = %s", specs["separator"])
    logger.info("shuffle           = %r", specs["shuffle"])
    logger.info("split             = %f", specs["split"])
    logger.info("submission_file   = %s", specs["submission_file"])
    logger.info("submit_probas     = %r", specs["submit_probas"])
    logger.info("target [y]        = %s", specs["target"])
    logger.info("transforms        = %s", specs["transforms"])
    logger.info("ts_option         = %r", specs["ts_option"])
    logger.info("ts_date_index     = %s", specs["ts_date_index"])
    logger.info("ts_forecast       = %d", specs["ts_forecast"])
    logger.info("ts_n_lags         = %d", specs["ts_n_lags"])
    logger.info("ts_group_id       = %s", specs["ts_group_id"])
    logger.info("ts_leaders        = %s", specs["ts_leaders"])
    logger.info("tsne              = %r", specs["tsne"])
    logger.info("tsne_components   = %d", specs["tsne_components"])
    logger.info("tsne_learn_rate   = %f", specs["tsne_learn_rate"])
    logger.info("tsne_perplexity   = %f", specs["tsne_perplexity"])
    logger.info("vectorize         = %r", specs["vectorize"])
    logger.info("verbosity         = %d", specs["verbosity"])

    # Specifications to create the model
    return cfg, specs


#
# Function save_predictor
#


def save_predictor(model, tag):
    r"""Save the model predictor to the run directory.

    Parameters
    ----------
    model : alphapy.Model
        The model object that contains the best estimator.
    tag : str
        A unique identifier for a model algorithm.

    Returns
    -------
    None : None

    """

    logger.info("Saving Model Predictor")

    # Extract model parameters.
    run_dir = model.specs["run_dir"]

    # Get the best predictor
    predictor = model.estimators[tag]

    # Save model object

    if "KERAS" in model.best_algo:
        filename = PSEP.join(["model", "h5"])
        full_path = SSEP.join([run_dir, "model", filename])
        logger.info("Writing model predictor to %s", full_path)
        predictor.model.save(full_path)
    else:
        filename = PSEP.join(["model", "pkl"])
        full_path = SSEP.join([run_dir, "model", filename])
        logger.info("Writing model predictor to %s", full_path)
        joblib.dump(predictor, full_path)


#
# Function save_estimators
#


def save_estimators(model):
    r"""Save every fitted algorithm and a manifest beside ``model.pkl``.

    ``model/estimators/<ALGO>.pkl`` holds each algorithm's final fitted (and, if configured, calibrated) estimator.
    ``model/manifest.json`` names the algorithms in run order, the blend's members (the blend is the plain average of
    their probabilities, ``predict_blend``), the best algorithm, and what a later scoring needs to line up columns.
    ``model.pkl`` and ``feature_map.pkl`` are unchanged.
    """
    run_dir = model.specs["run_dir"]
    folder = SSEP.join([run_dir, "model", "estimators"])
    os.makedirs(folder, exist_ok=True)
    for algo in model.algolist:
        path = SSEP.join([folder, PSEP.join([algo, "pkl"])])
        logger.info("Writing %s estimator to %s", algo, path)
        joblib.dump(model.estimators[algo], path)
    manifest = {
        "alphapy_version": alphapy_version(),
        "libraries": library_versions(),
        "model_type": str(model.specs["model_type"]),
        "target": model.specs["target"],
        "algorithms": list(model.algolist),
        "blend": list(model.algolist) if len(model.algolist) > 1 else [],
        "best_algorithm": model.best_algo,
        "feature_names": [str(f) for f in (model.feature_names or [])],
        "feature_names_by_algorithm": {
            algo: [str(f) for f in model.fnames_algo.get(algo, [])]
            for algo in model.algolist
        },
        "rfe_support": {
            algo: [bool(x) for x in model.support[algo]]
            for algo in model.algolist
            if model.support.get(algo) is not None
        },
        "n_tabular": model.specs.get("n_tabular"),
        "window_names": [str(f) for f in (getattr(model, "window_names", None) or [])],
        "sequence": model.specs.get("sequence"),
        "calibration": {
            "option": bool(model.specs.get("calibration")),
            "type": str(model.specs.get("cal_type")),
        },
    }
    path = SSEP.join([run_dir, "model", "manifest.json"])
    with open(path, "w") as f:
        json.dump(manifest, f, indent=1, default=str)
    logger.info("Writing run manifest to %s", path)


#
# Function save_feature_pipeline
#


def save_feature_pipeline(model):
    r"""Save the run's fitted feature pipeline (``alphapy.features.FeaturePipeline``) to
    ``model/feature_pipeline.pkl``: every feature step as fitted on the training rows, which ``alphapy.inference``
    applies to new rows exactly as training applied it to its test rows. With the ``sequence`` section on, it also
    holds each group's last training rows, the history training gave its test rows' windows.
    """
    path = SSEP.join([model.specs["run_dir"], "model", "feature_pipeline.pkl"])
    logger.info("Writing feature pipeline to %s", path)
    joblib.dump(model.feature_pipeline, path)


def library_versions():
    """Versions of the libraries whose objects the run pickles (pickles are not portable across versions)."""
    versions = {}
    for name in (
        "scikit-learn",
        "numpy",
        "scipy",
        "pandas",
        "polars",
        "lightgbm",
        "xgboost",
        "catboost",
        "torch",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def alphapy_version():
    """The installed alphapy-pro version, or 'unknown' outside an installed package."""
    try:
        return importlib.metadata.version("alphapy-pro")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


#
# Function save_feature_map
#


def save_feature_map(model):
    r"""Save the feature map to disk.

    Parameters
    ----------
    model : alphapy.Model
        The model object containing the feature map.

    Returns
    -------
    None : None

    """

    logger.info("Saving Feature Map")

    # Extract model parameters.
    run_dir = model.specs["run_dir"]

    # Create full path name.

    filename = PSEP.join(["feature_map", "pkl"])
    full_path = SSEP.join([run_dir, "model", filename])

    # Save model object

    logger.info("Writing feature map to %s", full_path)
    if model.lofo_df:
        model.feature_map["lofo_importances"] = model.lofo_df.copy()
    joblib.dump(model.feature_map, full_path)


#
# Class TimeBlockSplit
#


class TimeBlockSplit:
    r"""Walk-forward folds over time blocks (for example dates), for pooled data.

    The sorted block values are cut into ``n_splits + 1`` runs. Fold ``k`` tests on run ``k`` and trains on every
    row whose block is earlier than that run by more than ``embargo`` blocks, so a fold never trains on its own
    or later timestamps.

    Parameters
    ----------
    blocks : array-like
        Each training row's block value (sortable), in row order.
    n_splits : int
        The number of folds.
    embargo : int
        Blocks left out between a fold's training and test rows.

    """

    def __init__(self, blocks, n_splits, embargo=1):
        self.blocks = np.asarray(blocks)
        self.n_splits = n_splits
        self.embargo = embargo

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X=None, y=None, groups=None):
        values, position = np.unique(self.blocks, return_inverse=True)
        if len(values) < (self.n_splits + 1) * (self.embargo + 1):
            raise ValueError(
                "Too few time blocks for %d folds with an embargo of %d"
                % (self.n_splits, self.embargo)
            )
        runs = np.array_split(np.arange(len(values)), self.n_splits + 1)
        for run in runs[1:]:
            train = np.flatnonzero(position < run[0] - self.embargo)
            test = np.flatnonzero((position >= run[0]) & (position <= run[-1]))
            yield train, test


#
# Function time_block_splitter
#


def time_block_splitter(model, n_rows):
    r"""The time-ordered splitter when the model asks for one, else None.

    Parameters
    ----------
    model : alphapy.Model
        The model object; ``cv_blocks_train`` holds each training row's block value.
    n_rows : int
        The number of training rows about to be split.

    Returns
    -------
    splitter : TimeBlockSplit or None

    """
    if not model.specs.get("cv_blocks_column"):
        return None
    blocks = getattr(model, "cv_blocks_train", None)
    if blocks is None or len(blocks) != n_rows:
        raise ValueError(
            "Time-ordered folds need one block value per training row "
            "(shuffling, sampling and row filters must be off)"
        )
    return TimeBlockSplit(
        blocks, model.specs["cv_folds"], model.specs.get("cv_blocks_embargo", 1)
    )


#
# Function first_fit
#


def get_feature_selection_support(model, algo):
    r"""Get the effective pre-model feature selection support for an algorithm.

    Feature selection is staged in AlphaPy. Univariate selection is global, LOFO
    is algorithm-specific and computed after univariate selection, and RFE is
    handled separately in ``model.support``. This helper returns the feature mask
    that should be applied before fitting or predicting with the base estimator.
    If LOFO rejects every feature, fall back to the univariate mask so the
    estimator never receives an empty matrix.
    """

    try:
        support = model.feature_map["support_lofo", algo]
        if np.any(support):
            return support
    except KeyError:
        pass

    try:
        support = model.feature_map["support_uni"]
        if np.any(support):
            return support
    except KeyError:
        pass

    return None


def apply_feature_selection_support(model, algo, X):
    r"""``X`` as an algorithm takes it. Tabular algorithms get the tabular columns with their pre-model feature
    selection and never see the raw window block (the ``sequence`` section); window algorithms get the block alone,
    as a view, without copying the matrix."""

    from alphapy.estimators import is_window_algo

    n_tabular = model.specs.get("n_tabular")
    if n_tabular is not None and is_window_algo(algo):
        return X[:, n_tabular:]
    tabular = X if n_tabular is None else X[:, :n_tabular]
    support = get_feature_selection_support(model, algo)
    if support is not None:
        tabular = tabular[:, support]
    return tabular


def algo_matrix(model, algo, X):
    r"""``X`` as one algorithm sees it (its pre-model feature selection, then any RFE support), with its names.

    ``model.fnames_algo`` already holds an algorithm's names after RFE. An RFE support whose length does not match the
    pre-selected matrix (RFE fitted before univariate or LOFO selection) is not applied, as before, but logged.
    """

    X = apply_feature_selection_support(model, algo, X)
    support = model.support.get(algo)
    if support is not None:
        if len(support) == X.shape[1]:
            X = X[:, support]
        else:
            logger.warning(
                "RFE support for %s has %d entries but its matrix has %d columns; not applied",
                algo,
                len(support),
                X.shape[1],
            )
    names = list(model.fnames_algo.get(algo, model.feature_names))
    if len(names) != X.shape[1]:
        logger.warning(
            "%s has %d feature names for %d columns; using column numbers",
            algo,
            len(names),
            X.shape[1],
        )
        names = [f"x{i}" for i in range(X.shape[1])]
    return X, names


def first_fit(model, algo, est):
    r"""Fit the model before optimization.

    Parameters
    ----------
    model : alphapy.Model
        The model object with specifications.
    algo : str
        Abbreviation of the algorithm to run.
    est : alphapy.Estimator
        The estimator to fit.

    Returns
    -------
    model : alphapy.Model
        The model object with the initial estimator.

    Notes
    -----
    AlphaPy fits an initial model because the user may choose to get
    a first score without any additional feature selection or grid
    search. XGBoost is a special case because it has the advantage
    of an ``eval_set`` and ``early_stopping_rounds``, which can
    speed up the estimation phase.

    """

    logger.info("Fitting Initial Model")

    # Extract model parameters.

    cv_folds = model.specs["cv_folds"]
    esr = model.specs["esr"]
    model_type = model.specs["model_type"]
    n_jobs = model.specs["n_jobs"]
    scorer = model.specs["scorer"]
    seed = model.specs["seed"]
    shuffle = model.specs["shuffle"]
    split = model.specs["split"]
    ts_option = model.specs["ts_option"]
    verbosity = model.specs["verbosity"]

    # Extract model data.

    X_train = apply_feature_selection_support(model, algo, model.X_train)
    y_train = model.y_train
    groups_train = model.groups_train

    # Fit the initial model.
    # Convert Polars DataFrames to numpy for sklearn
    X_train_np = X_train.to_numpy() if hasattr(X_train, "to_numpy") else X_train
    y_train_np = (
        y_train.to_numpy().ravel() if hasattr(y_train, "to_numpy") else y_train.ravel()
    )

    algo_xgb = "XGB" in algo

    if model_type == ModelType.ranking:
        est.fit(X_train_np, y_train_np, group=groups_train)
    elif algo_xgb and scorer in xgb_score_map:
        if ts_option:
            shuffle_flag = False
        else:
            shuffle_flag = shuffle
        X1, X2, y1, y2 = train_test_split(
            X_train_np,
            y_train_np,
            test_size=split,
            random_state=seed,
            shuffle=shuffle_flag,
        )
        eval_set = [(X1, y1), (X2, y2)]
        eval_metric = xgb_score_map[scorer]
        # For newer XGBoost versions, set eval_metric in estimator if possible
        if hasattr(est, "set_params"):
            est.set_params(eval_metric=eval_metric)

        # Handle early stopping for different XGBoost versions
        try:
            # Try newer XGBoost callback approach
            import xgboost as xgb

            callback = xgb.callback.EarlyStopping(rounds=esr)
            est.fit(X1, y1, eval_set=eval_set, callbacks=[callback])
        except (AttributeError, TypeError):
            # Fallback to older approach
            try:
                est.fit(X1, y1, eval_set=eval_set, early_stopping_rounds=esr)
            except TypeError:
                # If both fail, fit without early stopping
                est.fit(X1, y1, eval_set=eval_set)
    else:
        est.fit(X_train_np, y_train_np)

    # Get the initial scores

    if model_type != ModelType.ranking:
        logger.info("Cross-Validation")
        cv_splitter = time_block_splitter(model, len(y_train_np))
        if cv_splitter is None and model_type == ModelType.regression:
            cv_splitter = KFold(n_splits=cv_folds, shuffle=shuffle)
        elif cv_splitter is None:
            cv_splitter = StratifiedKFold(n_splits=cv_folds, shuffle=shuffle)
        scores = cross_val_score(
            est,
            X_train_np,
            y_train_np,
            scoring=scorer,
            cv=cv_splitter,
            n_jobs=worker_jobs(n_jobs, est),
            verbose=verbosity,
        )
        logger.info("Cross-Validation Scores: %s", scores)

    # Store the estimator
    model.estimators[algo] = est

    # Copy feature name master into feature names per algorithm
    support = get_feature_selection_support(model, algo)
    if support is None:
        model.fnames_algo[algo] = list(model.feature_names)
    else:
        model.fnames_algo[algo] = list(np.array(model.feature_names)[support])
    from alphapy.estimators import is_window_algo

    if model.specs.get("n_tabular") is not None and is_window_algo(algo):
        model.fnames_algo[algo] = list(model.window_names)

    # Record importances and coefficients if necessary.

    if hasattr(est, "feature_importances_"):
        model.importances[algo] = est.feature_importances_

    if hasattr(est, "coef_"):
        model.coefs[algo] = est.coef_

    # Save the estimator in the model and return the model
    return model


#
# Function make_predictions
#


def make_predictions(model, algo):
    r"""Make predictions for the training and testing data.

    Parameters
    ----------
    model : alphapy.Model
        The model object with specifications.
    algo : str
        Abbreviation of the algorithm to make predictions.

    Returns
    -------
    model : alphapy.Model
        The model object with the predictions.

    Notes
    -----
    For classification, calibration is a precursor to making the
    actual predictions. In this case, AlphaPy predicts both labels
    and probabilities. For regression, real values are predicted.

    """

    logger.info("Final Model Predictions for %s", algo)

    # Extract model parameters.

    calibrate = model.specs["calibration"]
    cal_type = model.specs["cal_type"]
    cv_folds = model.specs["cv_folds"]
    model_type = model.specs["model_type"]

    # Get the estimator

    est = model.estimators[algo]

    # Extract model data

    X_train, _ = algo_matrix(model, algo, model.X_train)
    X_test, _ = algo_matrix(model, algo, model.X_test)

    y_train = model.y_train

    # Calibration

    if model_type == ModelType.classification:
        if calibrate:
            logger.info(f"Calibrating Classifier with {cal_type}")
            if cal_type == "vennabers":
                est = VennAbersCalibrator(estimator=est, inductive=True, cal_size=0.2)
            else:
                est = CalibratedClassifierCV(
                    est,
                    cv=time_block_splitter(model, y_train.shape[0]) or cv_folds,
                    method=cal_type,
                )
            X_train_np = X_train.to_numpy() if hasattr(X_train, "to_numpy") else X_train
            y_train_np = (
                y_train.to_numpy().ravel() if hasattr(y_train, "to_numpy") else y_train
            )
            model.uncalibrated[algo] = model.estimators[algo]
            est.fit(X_train_np, y_train_np)
            model.estimators[algo] = est
            logger.info("Calibration Complete")
        else:
            logger.info("Skipping Calibration")

    # Make predictions on original training and test data.

    logger.info("Making Predictions")
    train_preds = est.predict(X_train)
    test_preds = est.predict(X_test)

    # Check if the predictions are one-hot encoded.

    if train_preds.ndim > 1 and train_preds.shape[1] > 1:
        # Convert one-hot encoded predictions to single class labels
        train_preds = np.argmax(train_preds, axis=1)
        test_preds = np.argmax(test_preds, axis=1)

    # Assign predictions to model
    model.preds[(algo, Partition.train)] = train_preds
    model.preds[(algo, Partition.test)] = test_preds

    if model_type == ModelType.classification:
        # Get probabilities for the positive class.
        train_probas = est.predict_proba(X_train)
        test_probas = est.predict_proba(X_test)

        # Check if probabilities are given in a one-hot encoded format.
        if train_probas.ndim > 1 and train_probas.shape[1] == 2:
            # We take the second column for binary classification which is the probability of the positive class.
            model.probas[(algo, Partition.train)] = train_probas[:, 1]
            model.probas[(algo, Partition.test)] = test_probas[:, 1]

    logger.info("Predictions Complete")

    # Return the model
    return model


#
# Function predict_blend
#


def predict_blend(model):
    r"""Make blended predictions.

    Parameters
    ----------
    model : alphapy.Model
        The model object.

    Returns
    -------
    model : alphapy.Model
        The model object with the blended predictions.

    Notes
    -----
    Currently, we simply average the predictions. Previously, for classification,
    AlphaPy usesd logistic regression for creating a blended model. For regression,
    ridge regression was applied.

    """

    logger.info("=" * 80)
    logger.info("Blended Predictions")

    # Extract model parameters.
    model_type = model.specs["model_type"]

    # Set the tag.
    blend_tag = "BLEND"

    # Iterate through the partitions, averaging predictions for each one.

    start_time = datetime.now()
    logger.info("Blending Start: %s", start_time)

    for partition in datasets.keys():
        pred_set = [
            model.preds[key] for key, _ in model.preds.items() if partition in key
        ]
        model.preds[(blend_tag, partition)] = np.mean(
            pred_set, axis=0
        )  # regression keeps the mean
        if model_type == ModelType.classification:
            proba_set = [
                model.probas[key] for key, _ in model.probas.items() if partition in key
            ]
            model.probas[(blend_tag, partition)] = np.mean(proba_set, axis=0)
            model.preds[(blend_tag, partition)] = np.round(
                model.probas[(blend_tag, partition)], 0
            ).astype(int)

    # Return the model with blended predictions.

    end_time = datetime.now()
    time_taken = end_time - start_time
    logger.info("Blending Complete: %s", time_taken)

    return model


#
# Function select_best_model
#


def select_best_model(model, partition):
    r"""Select the best model based on score.

    Parameters
    ----------
    model : alphapy.Model
        The model object with all of the estimators.
    partition : alphapy.Partition
        Reference to the dataset.

    Returns
    -------
    model : alphapy.Model
        The model object with the best estimator.

    Notes
    -----
    Best model selection is based on a scoring function. If the
    objective is to minimize (e.g., negative log loss), then we
    select the model with the algorithm that has the lowest score.
    If the objective is to maximize, then we select the algorithm
    with the highest score (e.g., AUC).
    For multiple algorithms, AlphaPy always creates a blended model.
    Therefore, the best algorithm that is selected could actually
    be the blended model itself.

    """

    logger.info("=" * 80)
    logger.info("Selecting Best Model for partition: %s" % partition)

    # Define model tags

    best_tag = "BEST"

    # Extract model parameters.

    model_type = model.specs["model_type"]
    rfe = model.specs["rfe"]
    scorer = model.specs["scorer"]

    # Initialize best parameters.

    maximize = True if scorers[scorer][1] == Objective.maximize else False
    if maximize:
        best_score = -sys.float_info.max
    else:
        best_score = sys.float_info.max

    # Initialize the model selection process.

    start_time = datetime.now()
    logger.info("Best Model Selection Start: %s", start_time)

    # Iterate through the models, getting the best score for each one.

    best_algo = None
    best_score = 0.0
    for algorithm in model.algolist:
        logger.info("Scoring %s Model", algorithm)
        top_score = model.metrics.get((algorithm, partition, scorer))
        if top_score is None:
            logger.info(
                "Skipping %s: metric %s not available for partition %s",
                algorithm,
                scorer,
                partition,
            )
            continue
        if best_algo is None:
            best_score = top_score
            best_algo = algorithm
        elif maximize and top_score > best_score:
            best_score = top_score
            best_algo = algorithm
        elif not maximize and top_score < best_score:
            best_score = top_score
            best_algo = algorithm

    if best_algo is None:
        best_algo = model.algolist[0]
        logger.info(
            "No valid metric found for partition %s; defaulting best model to %s",
            partition,
            best_algo,
        )

    # Record predictions of best estimator

    logger.info(
        "Best Model is %s with a %s score of %.4f", best_algo, scorer, best_score
    )
    model.best_algo = best_algo
    model.estimators[best_tag] = model.estimators[best_algo]
    model.preds[(best_tag, partition)] = model.preds[(best_algo, partition)]
    if model_type == ModelType.classification:
        model.probas[(best_tag, partition)] = model.probas[(best_algo, partition)]

    # Record support vector for any recursive feature elimination

    if rfe and "XGB" not in best_algo:
        try:
            model.feature_map["rfe_support"] = model.support[best_algo]
        except:
            # no RFE support for best algorithm
            pass

    # Return the model with best estimator and predictions.

    end_time = datetime.now()
    time_taken = end_time - start_time
    logger.info("Best Model Selection Complete: %s", time_taken)

    return model


#
# Function generate_metrics
#


def generate_metrics(model, partition):
    r"""Generate model evaluation metrics for all estimators.

    Parameters
    ----------
    model : alphapy.Model
        The model object with stored predictions.
    partition : alphapy.Partition
        Reference to the dataset.

    Returns
    -------
    model : alphapy.Model
        The model object with the completed metrics.

    Notes
    -----
    AlphaPy takes a brute-force approach to calculating each metric.
    It calls every scikit-learn function without exception. If the
    calculation fails for any reason, then the evaluation will still
    continue without error.

    References
    ----------
    For more information about model evaluation and the associated metrics,
    refer to [EVAL]_.

    .. [EVAL] http://scikit-learn.org/stable/modules/model_evaluation.html

    """

    logger.info("=" * 80)
    logger.info("Metrics for: %s", partition)

    # Extract model parameters

    model_type = model.specs["model_type"]

    # Extract model data

    if partition == Partition.train:
        expected = model.y_train
        groups = model.groups_train
    elif partition == Partition.test:
        expected = model.y_test
        groups = model.groups_test
    else:
        raise ValueError("Invalid Partition: %s", partition)

    # Kendall Tau Function

    def kendall_tau(expected, predicted):
        group_indices = list(np.cumsum(groups))
        group_indices.insert(0, 0)
        scores = []
        for i, _ in enumerate(groups):
            group_exp = expected[group_indices[i] : group_indices[i + 1]]
            group_pred = predicted[group_indices[i] : group_indices[i + 1]]
            kt_values = stats.kendalltau(group_exp, group_pred)
            kt_score = kt_values.correlation
            if not np.isnan(kt_score):
                scores.append(kt_score)
        return np.mean(scores)

    # Generate Metrics

    if not (expected.is_empty() if hasattr(expected, "is_empty") else expected.empty):
        # Check if test set has actual results to evaluate
        # Handle both Series and DataFrame cases
        if hasattr(expected, "iloc"):
            values_to_check = (
                expected.iloc[:, 0] if hasattr(expected, "columns") else expected
            )
        else:
            values_to_check = expected
        # Drop nulls before uniqueness check: live_results runs may have all-null
        # targets (pure inference), which np.unique cannot sort.
        if hasattr(values_to_check, "drop_nulls"):
            values_to_check = values_to_check.drop_nulls()
        elif hasattr(values_to_check, "dropna"):
            values_to_check = values_to_check.dropna()
        values_arr = np.asarray(values_to_check)
        if values_arr.dtype == object:
            mask = np.array([v is not None for v in values_arr], dtype=bool)
            values_arr = values_arr[mask]
        if len(values_arr) == 0:
            logger.info(
                "Skipping metrics for %s: all target values are null (pure inference)",
                partition,
            )
            return model, False
        unique_values = np.unique(values_arr)
        if len(unique_values) == 1:
            logger.info(
                "Skipping metrics for %s: all targets are %s (no games with results yet)",
                partition,
                unique_values[0],
            )
            return model, False

        algolist = copy(model.algolist)
        if len(algolist) > 1:
            algolist.append("BLEND")
        # get the metrics for each algorithm
        for algo in algolist:
            # get predictions for the given algorithm
            predicted = model.preds[(algo, partition)]
            # Classification Metrics
            if model_type == ModelType.classification:
                probas = model.probas[(algo, partition)]
                try:
                    model.metrics[(algo, partition, "accuracy")] = accuracy_score(
                        expected, predicted
                    )
                except:
                    logger.info("Accuracy Score not calculated")
                try:
                    model.metrics[(algo, partition, "average_precision")] = (
                        average_precision_score(expected, probas)
                    )
                except:
                    logger.info("Average Precision Score not calculated")
                try:
                    model.metrics[(algo, partition, "balanced_accuracy")] = (
                        balanced_accuracy_score(expected, predicted)
                    )
                except:
                    logger.info("Balanced Accuracy Score not calculated")
                try:
                    model.metrics[(algo, partition, "neg_brier_score")] = (
                        brier_score_loss(expected, probas)
                    )
                except:
                    logger.info("Brier Score not calculated")
                try:
                    model.metrics[(algo, partition, "matthews_corrcoef")] = (
                        matthews_corrcoef(expected, predicted)
                    )
                except:
                    logger.info("Matthews Correlation Coefficient not calculated")
                try:
                    model.metrics[(algo, partition, "cohen_kappa")] = cohen_kappa_score(
                        expected, predicted
                    )
                except:
                    logger.info("Cohen's Kappa Score not calculated")
                try:
                    model.metrics[(algo, partition, "confusion_matrix")] = (
                        confusion_matrix(expected, predicted)
                    )
                except:
                    logger.info("Confusion Matrix not calculated")
                try:
                    model.metrics[(algo, partition, "f1")] = f1_score(
                        expected, predicted
                    )
                except:
                    logger.info("F1 Score not calculated")
                try:
                    model.metrics[(algo, partition, "f1_weighted")] = f1_score(
                        expected, predicted, average="weighted"
                    )
                except:
                    logger.info("F1 Weighted Score not calculated")
                try:
                    model.metrics[(algo, partition, "neg_log_loss")] = log_loss(
                        expected, probas
                    )
                except:
                    logger.info("Log Loss not calculated")
                try:
                    model.metrics[(algo, partition, "precision")] = precision_score(
                        expected, predicted
                    )
                except:
                    logger.info("Precision Score not calculated")
                try:
                    model.metrics[(algo, partition, "recall")] = recall_score(
                        expected, predicted
                    )
                except:
                    logger.info("Recall Score not calculated")
                try:
                    fpr, tpr, _ = roc_curve(expected, probas)
                    model.metrics[(algo, partition, "roc_auc")] = auc(fpr, tpr)
                except:
                    logger.info("ROC AUC Score not calculated")
            # Regression Metrics
            elif model_type == ModelType.regression:
                try:
                    model.metrics[(algo, partition, "explained_variance")] = (
                        explained_variance_score(expected, predicted)
                    )
                except:
                    logger.info("Explained Variance Score not calculated")
                try:
                    model.metrics[(algo, partition, "neg_mean_absolute_error")] = (
                        mean_absolute_error(expected, predicted)
                    )
                except:
                    logger.info("Mean Absolute Error not calculated")
                try:
                    model.metrics[
                        (algo, partition, "neg_mean_absolute_percentage_error")
                    ] = mean_absolute_percentage_error(expected, predicted)
                except:
                    logger.info("Mean Absolute Percentage Error not calculated")
                try:
                    model.metrics[(algo, partition, "neg_median_absolute_error")] = (
                        median_absolute_error(expected, predicted)
                    )
                except:
                    logger.info("Median Absolute Error not calculated")
                try:
                    model.metrics[(algo, partition, "neg_mean_squared_error")] = (
                        mean_squared_error(expected, predicted)
                    )
                except:
                    logger.info("Mean Squared Error not calculated")
                try:
                    model.metrics[(algo, partition, "r2")] = r2_score(
                        expected, predicted
                    )
                except:
                    logger.info("R-Squared Score not calculated")
            # ranking Metrics
            elif model_type == ModelType.ranking:
                try:
                    model.metrics[(algo, partition, "dcg_score")] = dcg_score(
                        [expected], [predicted]
                    )
                except:
                    logger.info("DCG Score not calculated")
                try:
                    model.metrics[(algo, partition, "kendall_tau")] = kendall_tau(
                        expected, predicted
                    )
                except:
                    logger.info("Kendall Tau not calculated")
                try:
                    model.metrics[(algo, partition, "ndcg_score")] = ndcg_score(
                        [expected], [predicted]
                    )
                except:
                    logger.info("NDCG Score not calculated")
        # log the metrics for each algorithm
        for algo in algolist:
            logger.info("-" * 80)
            logger.info("Algorithm: %s", algo)
            metrics = [
                (k[2], v)
                for k, v in list(model.metrics.items())
                if k[0] == algo and k[1] == partition
            ]
            for key, value in sorted(metrics):
                svalue = str(value)
                svalue.replace("\n", " ")
                logger.info("%s: %s", key, svalue)
        return model, True
    else:
        logger.info("No labels for generating %s metrics", partition)
        return model, False


#
# Function save_predictions
#


def save_predictions(model, partition, output_file=None):
    r"""Save the predictions to files.

    Parameters
    ----------
    model : alphapy.Model
        The model object to save.
    partition : alphapy.Partition
        Reference to the dataset.
    output_file : str, optional
        The ranked file's name in ``output``; ``ranked_<partition>`` when omitted.

    Returns
    -------
    model : alphapy.Model
        The model object with the blended estimator.

    Notes
    -----

    The following components are extracted from the model object
    and saved to disk:

    * Model predictor (via joblib/pickle)
    * Feature Map (via joblib/pickle)

    """

    logger.info("=" * 80)
    logger.info("Saving Predictions for partition: %s" % partition)

    # Extract model parameters.

    directory = model.specs["directory"]
    run_dir = model.specs["run_dir"]
    extension = model.specs["extension"]
    model_type = model.specs["model_type"]
    separator = model.specs["separator"]
    submission_file = model.specs["submission_file"]
    submit_probas = model.specs["submit_probas"]

    # Specify input and output directories

    data_dir = SSEP.join([directory, "data"])
    output_dir = SSEP.join([run_dir, "output"])

    # Join train and test files

    df_master = pl.DataFrame()
    if partition == Partition.train:
        df_master = pl.concat([model.df_X_train, model.df_y_train], how="horizontal")
    elif partition == Partition.test:
        if model.test_labels:
            df_master = pl.concat([model.df_X_test, model.df_y_test], how="horizontal")
        else:
            df_master = model.df_X_test.clone()
    else:
        raise ValueError("Invalid Partition: %s", partition)

    # Iterate through tags, including algorithms.

    logger.info("Adding Prediction Columns")

    tag_list = []

    best_tag = "BEST"
    condition1 = partition == Partition.train
    condition2 = (
        partition == Partition.test
        and model.test_labels
        and ("BEST", partition) in model.preds
    )
    if condition1 or condition2:
        sort_tag = best_tag
    else:
        sort_tag = model.best_algo
    tag_list.append(sort_tag)

    blend_tag = "BLEND"
    if len(model.algolist) > 1:
        tag_list.append(blend_tag)

    tag_list.extend(model.algolist)

    for tag_id in tag_list:
        pred_name = USEP.join(["pred", datasets[partition], tag_id.lower()])
        df_master = df_master.with_columns(
            pl.Series(pred_name, model.preds[(tag_id, partition)])
        )
        if model_type == ModelType.classification:
            prob_name = USEP.join(["prob", datasets[partition], tag_id.lower()])
            df_master = df_master.with_columns(
                pl.Series(prob_name, model.probas[(tag_id, partition)])
            )

    # Save ranked predictions

    logger.info("Saving Ranked Predictions")
    if model_type == ModelType.classification:
        prob_name = USEP.join(["prob", datasets[partition], sort_tag.lower()])
        df_master = df_master.sort(prob_name, descending=True)
    else:
        pred_name = USEP.join(["pred", datasets[partition], sort_tag.lower()])
        df_master = df_master.sort(pred_name, descending=True)
    output_file = output_file or USEP.join(["ranked", datasets[partition]])
    write_frame(df_master, output_dir, output_file, extension, separator)

    # Generate submission file

    if submission_file and partition == Partition.train:
        sample_spec = PSEP.join([submission_file, extension])
        sample_input = SSEP.join([data_dir, sample_spec])
        df_sub = pd.read_csv(sample_input)
        if submit_probas and (model_type == ModelType.classification):
            df_sub[df_sub.columns[1]] = model.probas[(model.best_algo, Partition.test)]
        else:
            df_sub[df_sub.columns[1]] = model.preds[(model.best_algo, Partition.test)]
        submission_spec = PSEP.join(["submission", extension])
        submission_output = SSEP.join([output_dir, submission_spec])
        logger.info("Saving Submission to %s", submission_output)
        df_sub.to_csv(submission_output, index=False)

    # Return model
    return model


#
# Function save_metrics
#


def save_metrics(model):
    r"""Save the model metrics to a file.

    Parameters
    ----------
    model : alphapy.Model
        The model object to save.

    Returns
    -------
    model : alphapy.Model
        The model object with the blended estimator.

    """

    # Extract model parameters.

    run_dir = model.specs["run_dir"]
    extension = model.specs["extension"]
    separator = model.specs["separator"]

    # Specify output directory and file

    output_dir = SSEP.join([run_dir, "model"])
    output_file = "model_metrics"

    # Create metrics dataframe

    keys = [list(k) for (k, _) in model.metrics.items()]
    values = [v for (_, v) in model.metrics.items()]
    # Build columns from keys list of lists
    algos = [k[0] for k in keys]
    partitions = [str(k[1]) for k in keys]
    metrics = [k[2] for k in keys]
    # Convert values to strings since they can be mixed types (floats, arrays, etc.)
    values_str = [str(v) for v in values]
    df = pl.DataFrame(
        {"algo": algos, "partition": partitions, "metric": metrics, "value": values_str}
    )

    # Save model metrics

    logger.info("Saving Model Metrics")
    write_frame(df, output_dir, output_file, extension, separator)

    # Return model
    return model
