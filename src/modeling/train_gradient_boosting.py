#!/usr/bin/env python3
"""Train and select one prenatal histogram-gradient-boosting model."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier

from src.modeling.metrics import (
    apply_logistic_recalibration,
    calibration_bins,
    calibration_parameters,
    prediction_metrics,
)
from src.modeling.preprocessing import configured_columns
from src.modeling.train_logistic_baseline import load_model_frame, metrics_row


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "model_feature_sets.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "interim" / "natality_harmonised"
DEFAULT_PREPROCESSOR = PROJECT_ROOT / "artifacts" / "preprocessing" / "prenatal_tree" / "preprocessor.joblib"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "models" / "ptb_prenatal_gradient_boosting"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "modeling" / "gradient_boosting"

CANDIDATES = (
    {"learning_rate": 0.05, "max_leaf_nodes": 15},
    {"learning_rate": 0.05, "max_leaf_nodes": 31},
    {"learning_rate": 0.10, "max_leaf_nodes": 15},
    {"learning_rate": 0.10, "max_leaf_nodes": 31},
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--preprocessor", type=Path, default=DEFAULT_PREPROCESSOR)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--max-iter", type=int, default=800)
    parser.add_argument("--min-samples-leaf", type=int, default=500)
    parser.add_argument("--l2-regularization", type=float, default=1.0)
    parser.add_argument("--limit", type=int, help="Development-only limit per year")
    return parser.parse_args()


def absolute(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main() -> int:
    args = parse_args()
    config_path = absolute(args.config)
    data_dir = absolute(args.data_dir)
    preprocessor_path = absolute(args.preprocessor)
    artifact_dir = absolute(args.artifact_dir)
    report_dir = absolute(args.report_dir)
    if (data_dir / "natality_2024_harmonised.parquet").exists():
        raise SystemExit("ERROR: locked 2024 data must not be present during model development")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    columns = configured_columns(config, "prenatal_baseline")
    preprocessor = joblib.load(preprocessor_path)
    feature_names = preprocessor.named_steps["preprocess"].get_feature_names_out().tolist()
    categorical_mask = np.asarray([name.startswith("categorical__") for name in feature_names])
    if not categorical_mask.any():
        raise ValueError("no native categorical features identified")
    paths = {year: data_dir / f"natality_{year}_harmonised.parquet" for year in (2022, 2023)}

    matrices: dict[int, np.ndarray] = {}
    outcomes: dict[int, np.ndarray] = {}
    for year in (2022, 2023):
        print(f"loading and transforming {year}", flush=True)
        frame, y = load_model_frame(paths[year], columns.all, args.limit)
        matrix = preprocessor.transform(frame)
        if not isinstance(matrix, np.ndarray) or matrix.dtype != np.float32:
            raise ValueError("expected dense float32 tree matrix")
        if matrix.shape[1] != len(feature_names) or not np.isfinite(matrix).all():
            raise ValueError(f"invalid tree matrix for {year}")
        matrices[year], outcomes[year] = matrix, y
        del frame
        gc.collect()

    rows: list[dict[str, Any]] = []
    fitted: list[HistGradientBoostingClassifier] = []
    candidates: list[dict[str, Any]] = []
    for index, parameters in enumerate(CANDIDATES, start=1):
        label = f"hgb_{index}"
        print(f"fitting {label}: {parameters}", flush=True)
        estimator = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=parameters["learning_rate"],
            max_iter=args.max_iter,
            max_leaf_nodes=parameters["max_leaf_nodes"],
            min_samples_leaf=args.min_samples_leaf,
            l2_regularization=args.l2_regularization,
            categorical_features=categorical_mask,
            early_stopping=True,
            validation_fraction=0.10,
            n_iter_no_change=15,
            tol=1e-7,
            random_state=2026,
        )
        started = time.perf_counter()
        estimator.fit(matrices[2022], outcomes[2022])
        elapsed = time.perf_counter() - started
        fitted.append(estimator)
        candidate: dict[str, Any] = {
            "candidate": label,
            **parameters,
            "l2_regularization": args.l2_regularization,
            "min_samples_leaf": args.min_samples_leaf,
            "fitted_iterations": int(estimator.n_iter_),
            "early_stopping_triggered": bool(estimator.n_iter_ < args.max_iter),
            "elapsed_seconds": elapsed,
            "splits": {},
        }
        for year in (2022, 2023):
            probability = estimator.predict_proba(matrices[year])[:, 1]
            metrics = prediction_metrics(outcomes[year], probability)
            candidate["splits"][str(year)] = metrics
            rows.append(metrics_row(label, None, str(year), metrics))
        candidates.append(candidate)

    selected_index, selected = min(
        enumerate(candidates),
        key=lambda item: (item[1]["splits"]["2023"]["brier_score"], item[0]),
    )
    selected_model = fitted[selected_index]
    base_2023 = selected_model.predict_proba(matrices[2023])[:, 1]
    calibration = calibration_parameters(outcomes[2023], base_2023)
    if calibration["slope"] is None:
        raise ValueError("selected boosting model produced constant probabilities")
    calibrated_2023 = apply_logistic_recalibration(
        base_2023,
        float(calibration["intercept"]),
        float(calibration["slope"]),
    )
    calibrated_metrics = prediction_metrics(outcomes[2023], calibrated_2023)
    rows.append(metrics_row(f"{selected['candidate']}_recalibrated", None, "2023_in_sample_calibration", calibrated_metrics))
    base_metrics = selected["splits"]["2023"]
    apply_recalibration = (
        calibrated_metrics["brier_score"] < base_metrics["brier_score"]
        and calibrated_metrics["log_loss"] <= base_metrics["log_loss"]
    )

    bundle = {
        "model_family": "histogram gradient boosting with native categorical splits",
        "feature_set": "prenatal_baseline",
        "outcome": "ptb",
        "fitted_on_year": 2022,
        "selected_on_year": 2023,
        "selected_candidate": selected["candidate"],
        "selected_parameters": {
            key: selected[key]
            for key in ("learning_rate", "max_leaf_nodes", "l2_regularization", "min_samples_leaf")
        },
        "preprocessor": preprocessor,
        "estimator": selected_model,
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
        "feature_names": feature_names,
        "categorical_feature_mask": categorical_mask.tolist(),
        "config_sha256": sha256(config_path),
        "preprocessor_sha256": sha256(preprocessor_path),
        "input_sha256": {str(year): sha256(path) for year, path in paths.items()},
    }
    temporary = artifact_dir / "model_bundle.joblib.tmp"
    model_path = artifact_dir / "model_bundle.joblib"
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(model_path)

    pl.DataFrame(rows).write_csv(report_dir / "model_metrics.csv")
    bins: list[dict[str, Any]] = []
    for label, probability in (("selected_uncalibrated", base_2023), ("selected_recalibrated", calibrated_2023)):
        bins.extend({"model": label, **row} for row in calibration_bins(outcomes[2023], probability))
    pl.DataFrame(bins).write_csv(report_dir / "calibration_bins_2023.csv")
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "development_limit": args.limit,
        "development_year": 2022,
        "selection_and_calibration_year": 2023,
        "locked_test_year_loaded": False,
        "candidate_grid": list(CANDIDATES),
        "fixed_parameters": {
            "max_iter": args.max_iter,
            "min_samples_leaf": args.min_samples_leaf,
            "l2_regularization": args.l2_regularization,
            "early_stopping_validation_fraction_2022": 0.10,
        },
        "selection_rule": "Lowest 2023 Brier score; candidate order breaks exact ties",
        "candidate_models": candidates,
        "selected_candidate": selected["candidate"],
        "calibration": calibration,
        "calibration_decision": {
            "applied": apply_recalibration,
            "rule": "Apply only if 2023 Brier score improves and log loss does not worsen",
            "uncalibrated_brier_score": base_metrics["brier_score"],
            "recalibrated_brier_score": calibrated_metrics["brier_score"],
            "uncalibrated_log_loss": base_metrics["log_loss"],
            "recalibrated_log_loss": calibrated_metrics["log_loss"],
        },
        "calibrated_2023_metrics_are_in_sample": True,
        "model_artifact": display_path(model_path),
        "model_artifact_sha256": sha256(model_path),
    }
    (report_dir / "training_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report_dir / "training_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
