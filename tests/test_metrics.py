import numpy as np

from src.modeling.metrics import (
    apply_logistic_recalibration,
    brier_score_interval,
    calibration_bins,
    calibration_parameters,
    delong_auroc_interval,
    paired_brier_difference_interval,
    paired_delong_auroc_difference_interval,
    prediction_metrics,
    threshold_metrics,
)


def test_constant_prevalence_baseline() -> None:
    y = np.asarray([0, 0, 0, 1, 1], dtype=np.int8)
    p = np.full(y.shape, 0.4)
    metrics = prediction_metrics(y, p)
    assert metrics["auroc"] == 0.5
    assert metrics["pr_auc"] == 0.4
    assert abs(metrics["brier_score"] - 0.24) < 1e-12
    assert metrics["calibration_slope"] is None


def test_logistic_recalibration_improves_shifted_probabilities() -> None:
    y = np.asarray([0, 0, 0, 1, 0, 1, 1, 1], dtype=np.int8)
    p = np.asarray([0.05, 0.10, 0.20, 0.30, 0.35, 0.45, 0.60, 0.75])
    parameters = calibration_parameters(y, p)
    assert parameters["slope"] is not None
    recalibrated = apply_logistic_recalibration(p, parameters["intercept"], parameters["slope"])
    assert np.isfinite(recalibrated).all()
    assert 0 < recalibrated.min() < recalibrated.max() < 1
    recalibrated_metrics = prediction_metrics(y, recalibrated)
    assert abs(recalibrated_metrics["calibration_intercept"]) < 1e-5
    assert abs(recalibrated_metrics["calibration_slope"] - 1.0) < 1e-5


def test_calibration_bins_cover_all_rows() -> None:
    y = np.asarray([0, 1] * 50, dtype=np.int8)
    p = np.linspace(0.01, 0.99, 100)
    bins = calibration_bins(y, p, bins=10)
    assert len(bins) == 10
    assert sum(row["n"] for row in bins) == 100


def test_delong_interval_contains_known_auroc() -> None:
    y = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int8)
    p = np.asarray([0.05, 0.20, 0.60, 0.40, 0.70, 0.90])
    interval = delong_auroc_interval(y, p)
    expected = prediction_metrics(y, p)["auroc"]
    assert abs(interval["estimate"] - expected) < 1e-12
    assert interval["lower"] <= expected <= interval["upper"]
    assert interval["standard_error"] > 0


def test_brier_interval_matches_point_estimate() -> None:
    y = np.asarray([0, 0, 1, 1], dtype=np.int8)
    p = np.asarray([0.1, 0.3, 0.6, 0.8])
    interval = brier_score_interval(y, p)
    assert abs(interval["estimate"] - prediction_metrics(y, p)["brier_score"]) < 1e-12
    assert interval["lower"] <= interval["estimate"] <= interval["upper"]


def test_threshold_metrics_confusion_matrix() -> None:
    y = np.asarray([0, 0, 1, 1], dtype=np.int8)
    p = np.asarray([0.1, 0.7, 0.4, 0.9])
    result = threshold_metrics(y, p, 0.5)
    assert result["true_positive"] == 1
    assert result["false_positive"] == 1
    assert result["true_negative"] == 1
    assert result["false_negative"] == 1
    assert result["sensitivity"] == 0.5
    assert result["false_negative_rate"] == 0.5
    assert result["f1_score"] == 0.5


def test_paired_difference_intervals_match_point_differences() -> None:
    y = np.asarray([0, 0, 0, 1, 1, 1, 1, 0], dtype=np.int8)
    pa = np.asarray([0.05, 0.15, 0.40, 0.45, 0.65, 0.80, 0.95, 0.30])
    pb = np.asarray([0.10, 0.25, 0.50, 0.35, 0.55, 0.70, 0.85, 0.45])
    a = prediction_metrics(y, pa)
    b = prediction_metrics(y, pb)
    auc = paired_delong_auroc_difference_interval(y, pa, pb)
    brier = paired_brier_difference_interval(y, pa, pb)
    assert abs(auc["estimate"] - (a["auroc"] - b["auroc"])) < 1e-12
    assert abs(brier["estimate"] - (a["brier_score"] - b["brier_score"])) < 1e-12

