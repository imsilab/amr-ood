"""Tests for evaluation metrics."""

import numpy as np
import pytest


def test_classification_metrics():
    from amrood.evaluation.metrics_classification import compute_classification_metrics
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    y_prob = np.array([0.1, 0.3, 0.8, 0.9, 0.2, 0.7, 0.4, 0.6])
    m = compute_classification_metrics(y_true, y_prob)
    assert 0 <= m["auroc"] <= 1
    assert m["auroc"] > 0.5


def test_classification_single_class():
    from amrood.evaluation.metrics_classification import compute_classification_metrics
    y_true = np.array([0, 0, 0, 0])
    y_prob = np.array([0.1, 0.2, 0.3, 0.4])
    m = compute_classification_metrics(y_true, y_prob)
    assert np.isnan(m["auroc"])


def test_robustness_metrics():
    from amrood.evaluation.metrics_robustness import compute_robustness_metrics
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.4, 0.6, 0.3, 0.7, 0.8, 0.2])
    groups = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    m = compute_robustness_metrics(y_true, y_prob, groups, "auroc")
    assert "worst_group_metric" in m
    assert "group_gap" in m


def test_calibration_metrics():
    from amrood.evaluation.calibration import compute_calibration_metrics
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
    m = compute_calibration_metrics(y_true, y_prob, n_bins=5)
    assert 0 <= m["ece"] <= 1
    assert 0 <= m["brier"] <= 1


def test_regression_metrics():
    from amrood.evaluation.metrics_regression import compute_regression_metrics
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 2.2, 2.8, 4.5])
    m = compute_regression_metrics(y_true, y_pred)
    assert m["rmse"] > 0
    assert 0 <= m["one_tier_accuracy"] <= 1
