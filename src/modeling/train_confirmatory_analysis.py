#!/usr/bin/env python3
"""Train one frozen 2022/2023 confirmatory outcome-feature-model combination."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src.modeling.metrics import (
    apply_logistic_recalibration,
    calibration_bins,
    calibration_parameters,
    prediction_metrics,
)
from src.modeling.preprocessing import (
    build_ebm_preprocessor,
    build_preprocessor,
    build_tree_preprocessor,
    configured_columns,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MATRIX = PROJECT_ROOT / "config" / "confirmatory_analysis_matrix.json"
DEFAULT_FEATURE_CONFIG = PROJECT_ROOT / "config" / "model_feature_sets.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "interim" / "natality_harmonised"
SUPPORTED_FAMILIES = (
    "logistic_l2",
    "histogram_gradient_boosting",
    "explainable_boosting_machine",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-id", required=True)
    parser.add_argument("--model-family", required=True, choices=SUPPORTED_FAMILIES)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--feature-config", type=Path, default=DEFAULT_FEATURE_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--limit", type=int, help="Development-only per-year row limit")
    return parser.parse_args()


def absolute(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def analysis_definition(matrix: dict[str, Any], analysis_id: str) -> dict[str, Any]:
    matches = [item for item in matrix["analyses"] if item["analysis_id"] == analysis_id]
    if len(matches) != 1:
        raise ValueError(f"analysis_id must resolve exactly once: {analysis_id}")
    return matches[0]


def load_frame(
    path: Path,
    features: tuple[str, ...],
    outcome: str,
    term_only: bool,
    limit: int | None,
) -> tuple[pd.DataFrame, np.ndarray]:
    predicate = pl.col(outcome).is_not_null()
    if term_only:
        predicate &= pl.col("gestational_age_weeks") >= 37
    lazy = pl.scan_parquet(path).filter(predicate).select([*features, outcome])
    if limit is not None:
        lazy = lazy.head(limit)
    frame = lazy.collect()
    y = frame[outcome].to_numpy().astype(np.int8, copy=False)
    X = frame.select(list(features)).to_pandas()
    del frame
    gc.collect()
    if y.size == 0 or np.unique(y).size != 2:
        raise ValueError(f"outcome is empty or constant in {path}")
    return X, y


def metrics_row(model: str, split: str, metrics: dict[str, Any], **parameters: Any) -> dict[str, Any]:
    return {"model": model, "split": split, **parameters, **metrics}


def fit_logistic(
    X: dict[int, pd.DataFrame],
    y: dict[int, np.ndarray],
    config: dict[str, Any],
    feature_set: str,
    specification: dict[str, Any],
) -> tuple[Any, Any, list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    preprocessor = build_preprocessor(config, feature_set, scale_numeric=True)
    print("fitting logistic preprocessor on 2022", flush=True)
    matrices: dict[int, sp.csr_matrix] = {}
    matrices[2022] = preprocessor.fit_transform(X[2022]).tocsr().astype(np.float32, copy=False)
    matrices[2023] = preprocessor.transform(X[2023]).tocsr().astype(np.float32, copy=False)
    for year, matrix in matrices.items():
        if not np.isfinite(matrix.data).all():
            raise ValueError(f"non-finite logistic matrix for {year}")
    feature_names = preprocessor.named_steps["preprocess"].get_feature_names_out().tolist()
    candidates: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    fitted: dict[float, LogisticRegression] = {}
    for c_value in specification["regularisation_grid_C"]:
        estimator = LogisticRegression(
            penalty="l2",
            C=float(c_value),
            solver="lbfgs",
            fit_intercept=True,
            class_weight=None,
            max_iter=200,
            tol=1e-4,
        )
        print(f"fitting logistic C={c_value}", flush=True)
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(matrices[2022], y[2022])
        converged = not any(issubclass(item.category, ConvergenceWarning) for item in captured)
        candidate: dict[str, Any] = {
            "C": float(c_value),
            "converged": converged,
            "iterations": int(estimator.n_iter_[0]),
            "elapsed_seconds": time.perf_counter() - started,
            "splits": {},
        }
        for year in (2022, 2023):
            probability = estimator.predict_proba(matrices[year])[:, 1]
            result = prediction_metrics(y[year], probability)
            candidate["splits"][str(year)] = result
            metric_rows.append(metrics_row("logistic_l2", str(year), result, C=float(c_value)))
        candidates.append(candidate)
        fitted[float(c_value)] = estimator
    eligible = [item for item in candidates if item["converged"]]
    if not eligible:
        raise RuntimeError("no logistic candidate converged")
    selected = min(eligible, key=lambda item: (item["splits"]["2023"]["brier_score"], item["C"]))
    estimator = fitted[selected["C"]]
    selected["selected"] = True
    return preprocessor, estimator, feature_names, candidates, metric_rows


def fit_hgb(
    X: dict[int, pd.DataFrame],
    y: dict[int, np.ndarray],
    config: dict[str, Any],
    feature_set: str,
    specification: dict[str, Any],
) -> tuple[Any, Any, list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    preprocessor = build_tree_preprocessor(config, feature_set)
    print("fitting tree preprocessor on 2022", flush=True)
    matrices: dict[int, np.ndarray] = {
        2022: preprocessor.fit_transform(X[2022]),
        2023: preprocessor.transform(X[2023]),
    }
    feature_names = preprocessor.named_steps["preprocess"].get_feature_names_out().tolist()
    categorical_mask = np.asarray([name.startswith("categorical__") for name in feature_names])
    for year, matrix in matrices.items():
        if matrix.dtype != np.float32 or not np.isfinite(matrix).all():
            raise ValueError(f"invalid HGB matrix for {year}")
    candidates: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    fitted: list[HistGradientBoostingClassifier] = []
    for index, parameters in enumerate(specification["candidate_grid"], start=1):
        label = f"hgb_{index}"
        estimator = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=float(parameters["learning_rate"]),
            max_iter=int(specification["max_iter"]),
            max_leaf_nodes=int(parameters["max_leaf_nodes"]),
            min_samples_leaf=int(specification["min_samples_leaf"]),
            l2_regularization=float(specification["l2_regularization"]),
            categorical_features=categorical_mask,
            early_stopping=True,
            validation_fraction=0.10,
            n_iter_no_change=15,
            tol=1e-7,
            random_state=2026,
        )
        print(f"fitting {label}: {parameters}", flush=True)
        started = time.perf_counter()
        estimator.fit(matrices[2022], y[2022])
        candidate: dict[str, Any] = {
            "candidate": label,
            **parameters,
            "fitted_iterations": int(estimator.n_iter_),
            "early_stopping_triggered": bool(estimator.n_iter_ < int(specification["max_iter"])),
            "elapsed_seconds": time.perf_counter() - started,
            "splits": {},
        }
        for year in (2022, 2023):
            probability = estimator.predict_proba(matrices[year])[:, 1]
            result = prediction_metrics(y[year], probability)
            candidate["splits"][str(year)] = result
            metric_rows.append(metrics_row(label, str(year), result))
        candidates.append(candidate)
        fitted.append(estimator)
    selected_index, selected = min(
        enumerate(candidates),
        key=lambda item: (item[1]["splits"]["2023"]["brier_score"], item[0]),
    )
    selected["selected"] = True
    return preprocessor, fitted[selected_index], feature_names, candidates, metric_rows


def fit_ebm(
    X: dict[int, pd.DataFrame],
    y: dict[int, np.ndarray],
    config: dict[str, Any],
    feature_set: str,
    specification: dict[str, Any],
) -> tuple[Any, Any, list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    preprocessor = build_ebm_preprocessor(config, feature_set)
    transformed = {
        2022: preprocessor.fit_transform(X[2022]),
        2023: preprocessor.transform(X[2023]),
    }
    feature_names = preprocessor.get_feature_names_out().tolist()
    feature_types = list(preprocessor.output_feature_types_)
    estimator = ExplainableBoostingClassifier(
        feature_names=feature_names,
        feature_types=feature_types,
        max_bins=int(specification["max_bins"]),
        interactions=int(specification["interactions"]),
        validation_size=0.10,
        outer_bags=int(specification["outer_bags"]),
        inner_bags=0,
        learning_rate=float(specification["learning_rate"]),
        max_rounds=int(specification["max_rounds"]),
        early_stopping_rounds=int(specification["early_stopping_rounds"]),
        min_samples_leaf=int(specification["min_samples_leaf"]),
        max_leaves=3,
        objective="log_loss",
        n_jobs=-1,
        random_state=2026,
    )
    print("fitting fixed EBM specification", flush=True)
    started = time.perf_counter()
    estimator.fit(transformed[2022], y[2022])
    candidate: dict[str, Any] = {
        "candidate": "ebm_main_effects",
        "selected": True,
        "elapsed_seconds": time.perf_counter() - started,
        "term_count": len(estimator.term_names_),
        "best_iteration_by_outer_bag": estimator.best_iteration_.tolist(),
        "splits": {},
    }
    metric_rows: list[dict[str, Any]] = []
    for year in (2022, 2023):
        probability = estimator.predict_proba(transformed[year])[:, 1]
        result = prediction_metrics(y[year], probability)
        candidate["splits"][str(year)] = result
        metric_rows.append(metrics_row("ebm_main_effects", str(year), result))
    return preprocessor, estimator, feature_names, [candidate], metric_rows


def main() -> int:
    args = parse_args()
    matrix_path = absolute(args.matrix)
    config_path = absolute(args.feature_config)
    data_dir = absolute(args.data_dir)
    if (data_dir / "natality_2024_harmonised.parquet").exists():
        raise SystemExit("ERROR: locked 2024 data must not be present during model development")
    matrix = load_json(matrix_path)
    config = load_json(config_path)
    analysis = analysis_definition(matrix, args.analysis_id)
    if args.model_family not in analysis["model_families"]:
        raise SystemExit(f"ERROR: {args.model_family} is not frozen for {args.analysis_id}")
    if args.model_family == "spline_logistic_sensitivity":
        raise SystemExit("ERROR: spline sensitivity uses its existing dedicated trainer")

    artifact_dir = absolute(args.artifact_dir) if args.artifact_dir else (
        PROJECT_ROOT / "artifacts" / "models" / args.analysis_id / args.model_family
    )
    report_dir = absolute(args.report_dir) if args.report_dir else (
        PROJECT_ROOT / "reports" / "modeling" / "confirmatory" / args.analysis_id / args.model_family
    )
    model_path = artifact_dir / "model_bundle.joblib"
    summary_path = report_dir / "training_summary.json"
    if model_path.exists() or summary_path.exists():
        raise SystemExit("ERROR: final artifact or report already exists; refusing overwrite")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    feature_set = analysis["feature_set"]
    columns = configured_columns(config, feature_set)
    outcome = analysis["outcome"]
    term_only = analysis["analysis_id"] == "lbw_term_prenatal_sensitivity"
    paths = {year: data_dir / f"natality_{year}_harmonised.parquet" for year in (2022, 2023)}
    X: dict[int, pd.DataFrame] = {}
    y: dict[int, np.ndarray] = {}
    for year in (2022, 2023):
        print(f"loading {year} {analysis['analysis_id']}", flush=True)
        X[year], y[year] = load_frame(paths[year], columns.all, outcome, term_only, args.limit)

    specification = matrix["model_specifications"][args.model_family]
    if args.model_family == "logistic_l2":
        preprocessor, estimator, feature_names, candidates, metric_rows = fit_logistic(
            X, y, config, feature_set, specification
        )
    elif args.model_family == "histogram_gradient_boosting":
        preprocessor, estimator, feature_names, candidates, metric_rows = fit_hgb(
            X, y, config, feature_set, specification
        )
    else:
        preprocessor, estimator, feature_names, candidates, metric_rows = fit_ebm(
            X, y, config, feature_set, specification
        )

    selected = next(item for item in candidates if item.get("selected"))
    transformed_2023 = preprocessor.transform(X[2023])
    base_2023 = estimator.predict_proba(transformed_2023)[:, 1]
    calibration = calibration_parameters(y[2023], base_2023)
    if calibration["slope"] is None:
        raise ValueError("selected model produced constant probabilities")
    recalibrated = apply_logistic_recalibration(
        base_2023,
        float(calibration["intercept"]),
        float(calibration["slope"]),
    )
    recalibrated_metrics = prediction_metrics(y[2023], recalibrated)
    base_metrics = selected["splits"]["2023"]
    apply_recalibration = (
        recalibrated_metrics["brier_score"] < base_metrics["brier_score"]
        and recalibrated_metrics["log_loss"] <= base_metrics["log_loss"]
    )
    metric_rows.append(
        metrics_row(
            f"{args.model_family}_recalibrated",
            "2023_in_sample_calibration",
            recalibrated_metrics,
        )
    )
    prevalence_2022 = float(y[2022].mean())
    for year in (2022, 2023):
        reference = np.full(y[year].shape, prevalence_2022, dtype=np.float64)
        metric_rows.append(metrics_row("prevalence_only", str(year), prediction_metrics(y[year], reference)))

    bundle = {
        "analysis_id": analysis["analysis_id"],
        "analysis_role": analysis["role"],
        "model_family": args.model_family,
        "feature_set": feature_set,
        "outcome": outcome,
        "cohort_filter": analysis["cohort_filter"],
        "fitted_on_year": 2022,
        "selected_on_year": 2023,
        "preprocessor": preprocessor,
        "estimator": estimator,
        "feature_names": feature_names,
        "selected_candidate": {key: value for key, value in selected.items() if key != "splits"},
        "calibration": {
            "candidate_method": "logistic intercept-and-slope recalibration",
            "fitted_on_year": 2023,
            "candidate_intercept": calibration["intercept"],
            "candidate_slope": calibration["slope"],
            "applied": apply_recalibration,
            "final_method": "logistic recalibration" if apply_recalibration else "identity",
            "final_intercept": calibration["intercept"] if apply_recalibration else 0.0,
            "final_slope": calibration["slope"] if apply_recalibration else 1.0,
        },
        "development_prevalence": prevalence_2022,
        "analysis_matrix_sha256": sha256(matrix_path),
        "feature_config_sha256": sha256(config_path),
        "input_sha256": {str(year): sha256(path) for year, path in paths.items()},
    }
    temporary = artifact_dir / "model_bundle.joblib.tmp"
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(model_path)

    pl.DataFrame(metric_rows).write_csv(report_dir / "model_metrics.csv")
    bins: list[dict[str, Any]] = []
    for label, probability in (("selected_uncalibrated", base_2023), ("selected_recalibrated", recalibrated)):
        bins.extend({"model": label, **row} for row in calibration_bins(y[2023], probability))
    pl.DataFrame(bins).write_csv(report_dir / "calibration_bins_2023.csv")
    if args.model_family == "explainable_boosting_machine":
        importance = estimator.term_importances()
        pl.DataFrame(
            {
                "term": estimator.term_names_,
                "importance": importance.tolist(),
            }
        ).sort("importance", descending=True).write_csv(report_dir / "term_importance.csv")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "development_limit": args.limit,
        "analysis": analysis,
        "model_family": args.model_family,
        "development_rows": int(y[2022].size),
        "selection_rows": int(y[2023].size),
        "development_events": int(y[2022].sum()),
        "selection_events": int(y[2023].sum()),
        "locked_test_year_loaded": False,
        "candidates": candidates,
        "calibration": calibration,
        "calibration_decision": {
            "applied": apply_recalibration,
            "uncalibrated_brier_score": base_metrics["brier_score"],
            "recalibrated_brier_score": recalibrated_metrics["brier_score"],
            "uncalibrated_log_loss": base_metrics["log_loss"],
            "recalibrated_log_loss": recalibrated_metrics["log_loss"],
        },
        "model_artifact": str(model_path.relative_to(PROJECT_ROOT)) if model_path.is_relative_to(PROJECT_ROOT) else str(model_path),
        "model_artifact_sha256": sha256(model_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
