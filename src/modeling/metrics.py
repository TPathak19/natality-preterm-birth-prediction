"""Prediction metrics and transparent logistic recalibration utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    auc,
)
from scipy.stats import norm


PROBABILITY_EPSILON = 1e-7


def clipped_logit(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    return logit(np.clip(probabilities, PROBABILITY_EPSILON, 1 - PROBABILITY_EPSILON))


def calibration_parameters(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float | None]:
    y = np.asarray(y_true, dtype=np.float64)
    score = clipped_logit(probabilities)
    if np.ptp(score) < 1e-12:
        observed = np.clip(y.mean(), PROBABILITY_EPSILON, 1 - PROBABILITY_EPSILON)
        predicted = np.clip(np.asarray(probabilities).mean(), PROBABILITY_EPSILON, 1 - PROBABILITY_EPSILON)
        return {
            "intercept": float(logit(observed) - logit(predicted)),
            "slope": None,
        }

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        intercept, slope = parameters
        linear = intercept + slope * score
        fitted = expit(linear)
        loss = np.logaddexp(0.0, linear).sum() - np.dot(y, linear)
        residual = fitted - y
        gradient = np.asarray([residual.sum(), np.dot(residual, score)])
        return float(loss), gradient

    result = minimize(
        lambda values: objective(values),
        x0=np.asarray([0.0, 1.0]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200, "ftol": 1e-12},
    )
    if not result.success:
        _, gradient = objective(result.x)
        normalised_gradient = float(np.max(np.abs(gradient)) / y.size)
        if not np.isfinite(result.x).all() or normalised_gradient > 1e-7:
            raise RuntimeError(
                f"calibration fit failed: {result.message}; "
                f"normalised gradient={normalised_gradient:.3g}"
            )
    return {"intercept": float(result.x[0]), "slope": float(result.x[1])}


def apply_logistic_recalibration(
    probabilities: np.ndarray,
    intercept: float,
    slope: float,
) -> np.ndarray:
    return expit(intercept + slope * clipped_logit(probabilities))


def prediction_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float | None]:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.clip(np.asarray(probabilities, dtype=np.float64), PROBABILITY_EPSILON, 1 - PROBABILITY_EPSILON)
    precision, recall, _ = precision_recall_curve(y, p)
    calibration = calibration_parameters(y, p)
    average_precision = float(average_precision_score(y, p))
    return {
        "n": int(y.size),
        "events": int(y.sum()),
        "prevalence": float(y.mean()),
        "mean_predicted_risk": float(p.mean()),
        "auroc": float(roc_auc_score(y, p)),
        "pr_auc": average_precision,
        "average_precision": average_precision,
        "pr_auc_trapezoidal": float(auc(recall, precision)),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "calibration_intercept": calibration["intercept"],
        "calibration_slope": calibration["slope"],
    }


def calibration_bins(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 10,
) -> list[dict[str, Any]]:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(probabilities, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    rows: list[dict[str, Any]] = []
    for index, positions in enumerate(np.array_split(order, bins), start=1):
        if positions.size == 0:
            continue
        observed = y[positions]
        predicted = p[positions]
        rows.append(
            {
                "bin": index,
                "n": int(positions.size),
                "events": int(observed.sum()),
                "mean_predicted_risk": float(predicted.mean()),
                "observed_risk": float(observed.mean()),
                "minimum_predicted_risk": float(predicted.min()),
                "maximum_predicted_risk": float(predicted.max()),
            }
        )
    return rows


def delong_auroc_interval(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    level: float = 0.95,
) -> dict[str, float]:
    """Compute an unpaired DeLong large-sample interval for binary AUROC.

    The placement-value implementation is equivalent to the single-model
    DeLong variance and avoids constructing an event-by-non-event matrix.
    """
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.shape != p.shape:
        raise ValueError("outcomes and probabilities must have identical shapes")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between zero and one")
    positive = p[y == 1]
    negative = p[y == 0]
    if positive.size < 2 or negative.size < 2:
        raise ValueError("DeLong interval requires at least two events and two non-events")

    negative_sorted = np.sort(negative)
    left = np.searchsorted(negative_sorted, positive, side="left")
    right = np.searchsorted(negative_sorted, positive, side="right")
    positive_placements = (left + right) / (2.0 * negative.size)

    positive_sorted = np.sort(positive)
    left = np.searchsorted(positive_sorted, negative, side="left")
    right = np.searchsorted(positive_sorted, negative, side="right")
    negative_placements = (
        positive.size - right + 0.5 * (right - left)
    ) / positive.size

    auroc = float(positive_placements.mean())
    reverse_auroc = float(negative_placements.mean())
    if abs(auroc - reverse_auroc) > 1e-10:
        raise RuntimeError("inconsistent DeLong placement estimates")
    variance = float(
        positive_placements.var(ddof=1) / positive.size
        + negative_placements.var(ddof=1) / negative.size
    )
    standard_error = float(np.sqrt(max(variance, 0.0)))
    critical = float(norm.ppf(0.5 + level / 2.0))
    return {
        "estimate": auroc,
        "standard_error": standard_error,
        "lower": max(0.0, auroc - critical * standard_error),
        "upper": min(1.0, auroc + critical * standard_error),
        "level": level,
    }


def paired_delong_auroc_difference_interval(
    y_true: np.ndarray,
    probabilities_a: np.ndarray,
    probabilities_b: np.ndarray,
    level: float = 0.95,
) -> dict[str, float]:
    """Paired DeLong interval for AUROC(A) minus AUROC(B)."""
    y = np.asarray(y_true, dtype=np.int8)
    pa = np.asarray(probabilities_a, dtype=np.float64)
    pb = np.asarray(probabilities_b, dtype=np.float64)
    if y.shape != pa.shape or y.shape != pb.shape:
        raise ValueError("outcomes and paired probabilities must have identical shapes")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between zero and one")
    positive = y == 1
    if positive.sum() < 2 or (~positive).sum() < 2:
        raise ValueError("paired DeLong interval requires events and non-events")

    def placements(probability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        positive_scores = probability[positive]
        negative_scores = probability[~positive]
        negative_sorted = np.sort(negative_scores)
        left = np.searchsorted(negative_sorted, positive_scores, side="left")
        right = np.searchsorted(negative_sorted, positive_scores, side="right")
        v10 = (left + right) / (2.0 * negative_scores.size)
        positive_sorted = np.sort(positive_scores)
        left = np.searchsorted(positive_sorted, negative_scores, side="left")
        right = np.searchsorted(positive_sorted, negative_scores, side="right")
        v01 = (positive_scores.size - right + 0.5 * (right - left)) / positive_scores.size
        return v10, v01

    a10, a01 = placements(pa)
    b10, b01 = placements(pb)
    estimate = float(a10.mean() - b10.mean())
    positive_covariance = np.cov(np.vstack([a10, b10]), ddof=1) / a10.size
    negative_covariance = np.cov(np.vstack([a01, b01]), ddof=1) / a01.size
    covariance = positive_covariance + negative_covariance
    contrast = np.asarray([1.0, -1.0])
    variance = float(contrast @ covariance @ contrast)
    standard_error = float(np.sqrt(max(variance, 0.0)))
    critical = float(norm.ppf(0.5 + level / 2.0))
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "lower": estimate - critical * standard_error,
        "upper": estimate + critical * standard_error,
        "level": level,
    }


def brier_score_interval(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    level: float = 0.95,
) -> dict[str, float]:
    """Normal influence-value interval for the mean squared probability error."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.shape != p.shape:
        raise ValueError("outcomes and probabilities must have identical shapes")
    if y.size < 2:
        raise ValueError("Brier interval requires at least two observations")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between zero and one")
    losses = np.square(p - y)
    estimate = float(losses.mean())
    standard_error = float(losses.std(ddof=1) / np.sqrt(losses.size))
    critical = float(norm.ppf(0.5 + level / 2.0))
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "lower": max(0.0, estimate - critical * standard_error),
        "upper": min(1.0, estimate + critical * standard_error),
        "level": level,
    }


def paired_brier_difference_interval(
    y_true: np.ndarray,
    probabilities_a: np.ndarray,
    probabilities_b: np.ndarray,
    level: float = 0.95,
) -> dict[str, float]:
    """Normal paired interval for Brier(A) minus Brier(B); negative favours A."""
    y = np.asarray(y_true, dtype=np.float64)
    pa = np.asarray(probabilities_a, dtype=np.float64)
    pb = np.asarray(probabilities_b, dtype=np.float64)
    if y.shape != pa.shape or y.shape != pb.shape:
        raise ValueError("outcomes and paired probabilities must have identical shapes")
    if y.size < 2:
        raise ValueError("paired Brier interval requires at least two observations")
    differences = np.square(pa - y) - np.square(pb - y)
    estimate = float(differences.mean())
    standard_error = float(differences.std(ddof=1) / np.sqrt(differences.size))
    critical = float(norm.ppf(0.5 + level / 2.0))
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "lower": estimate - critical * standard_error,
        "upper": estimate + critical * standard_error,
        "level": level,
    }


def threshold_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Return descriptive binary metrics at one frozen probability threshold."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.shape != p.shape:
        raise ValueError("outcomes and probabilities must have identical shapes")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between zero and one")
    selected = p >= threshold
    positive = y == 1
    tp = int(np.sum(selected & positive))
    fp = int(np.sum(selected & ~positive))
    tn = int(np.sum(~selected & ~positive))
    fn = int(np.sum(~selected & positive))

    def ratio(numerator: int, denominator: int) -> float:
        return float(numerator / denominator) if denominator else float("nan")

    return {
        "threshold": float(threshold),
        "n": int(y.size),
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "selection_rate": float(selected.mean()),
        "sensitivity": ratio(tp, tp + fn),
        "false_negative_rate": ratio(fn, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "positive_predictive_value": ratio(tp, tp + fp),
        "negative_predictive_value": ratio(tn, tn + fn),
        "f1_score": ratio(2 * tp, 2 * tp + fp + fn),
    }

