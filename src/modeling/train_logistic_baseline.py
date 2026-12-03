#!/usr/bin/env python3
"""Train and evaluate the prevalence and prenatal logistic-regression baselines."""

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
import polars as pl
import scipy.sparse as sp
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src.modeling.metrics import (
    apply_logistic_recalibration,
    calibration_bins,
    calibration_parameters,
    prediction_metrics,
)
from src.modeling.preprocessing import configured_columns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "model_feature_sets.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "interim" / "natality_harmonised"
DEFAULT_PREPROCESSOR = PROJECT_ROOT / "artifacts" / "preprocessing" / "prenatal_baseline" / "preprocessor.joblib"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "models" / "ptb_prenatal_logistic"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "modeling" / "logistic_baseline"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--preprocessor", type=Path, default=DEFAULT_PREPROCESSOR)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--c-values", type=float, nargs="+", default=(0.001, 0.01, 0.1, 1.0))
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--tolerance", type=float, default=1e-4)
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


def load_model_frame(path: Path, features: tuple[str, ...], limit: int | None) -> tuple[Any, np.ndarray]:
    lazy = pl.scan_parquet(path).filter(pl.col("ptb").is_not_null()).select([*features, "ptb"])
    if limit is not None:
        lazy = lazy.head(limit)
    frame = lazy.collect()
    y = frame["ptb"].to_numpy().astype(np.int8, copy=False)
    pandas_frame = frame.select(list(features)).to_pandas()
    del frame
    gc.collect()
    return pandas_frame, y


def metrics_row(model_name: str, c_value: float | None, split: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {"model": model_name, "C": c_value, "split": split, **metrics}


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
    data_paths = {year: data_dir / f"natality_{year}_harmonised.parquet" for year in (2022, 2023)}

    matrices: dict[int, sp.csr_matrix] = {}
    outcomes: dict[int, np.ndarray] = {}
    for year in (2022, 2023):
        print(f"loading and transforming {year}", flush=True)
        frame, y = load_model_frame(data_paths[year], columns.all, args.limit)
        transformed = preprocessor.transform(frame)
        if not sp.issparse(transformed):
            raise ValueError("expected sparse preprocessing output")
        matrix = transformed.tocsr().astype(np.float32, copy=False)
        if not np.isfinite(matrix.data).all():
            raise ValueError(f"non-finite values in {year} matrix")
        matrices[year] = matrix
        outcomes[year] = y
        del frame, transformed
        gc.collect()

    prevalence_2022 = float(outcomes[2022].mean())
    prevalence_predictions = {
        year: np.full(outcomes[year].shape, prevalence_2022, dtype=np.float64)
        for year in (2022, 2023)
    }
    metric_rows = [
        metrics_row("prevalence_only", None, str(year), prediction_metrics(outcomes[year], prevalence_predictions[year]))
        for year in (2022, 2023)
    ]

    candidates: list[dict[str, Any]] = []
    fitted_models: dict[float, LogisticRegression] = {}
    for c_value in sorted(set(args.c_values)):
        print(f"fitting logistic regression C={c_value}", flush=True)
        estimator = LogisticRegression(
            penalty="l2",
            C=c_value,
            solver="saga",
            fit_intercept=True,
            class_weight=None,
            max_iter=args.max_iter,
            tol=args.tolerance,
            random_state=2026,
        )
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(matrices[2022], outcomes[2022])
        elapsed = time.perf_counter() - started
        converged = not any(issubclass(item.category, ConvergenceWarning) for item in captured)
        fitted_models[c_value] = estimator
        candidate = {
            "C": c_value,
            "elapsed_seconds": elapsed,
            "iterations": int(estimator.n_iter_[0]),
            "converged": converged,
            "splits": {},
        }
        for year in (2022, 2023):
            probabilities = estimator.predict_proba(matrices[year])[:, 1]
            metrics = prediction_metrics(outcomes[year], probabilities)
            candidate["splits"][str(year)] = metrics
            metric_rows.append(metrics_row("logistic_l2", c_value, str(year), metrics))
        candidates.append(candidate)

    converged_candidates = [candidate for candidate in candidates if candidate["converged"]]
    if not converged_candidates:
        raise RuntimeError("no logistic-regression candidate converged")
    selected = min(
        converged_candidates,
        key=lambda row: (row["splits"]["2023"]["brier_score"], row["C"]),
    )
    selected_c = float(selected["C"])
    selected_model = fitted_models[selected_c]
    base_2023 = selected_model.predict_proba(matrices[2023])[:, 1]
    calibration = calibration_parameters(outcomes[2023], base_2023)
    if calibration["slope"] is None:
        raise ValueError("selected model produced constant probabilities")
    calibrated_2023 = apply_logistic_recalibration(
        base_2023,
        float(calibration["intercept"]),
        float(calibration["slope"]),
    )
    calibrated_metrics = prediction_metrics(outcomes[2023], calibrated_2023)
    metric_rows.append(metrics_row("logistic_l2_recalibrated", selected_c, "2023_in_sample_calibration", calibrated_metrics))
    base_2023_metrics = selected["splits"]["2023"]
    apply_recalibration = (
        calibrated_metrics["brier_score"] < base_2023_metrics["brier_score"]
        and calibrated_metrics["log_loss"] <= base_2023_metrics["log_loss"]
    )

    bundle = {
        "feature_set": "prenatal_baseline",
        "outcome": "ptb",
        "fitted_on_year": 2022,
        "selected_on_year": 2023,
        "selected_C": selected_c,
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
        "config_sha256": sha256(config_path),
        "preprocessor_sha256": sha256(preprocessor_path),
        "input_sha256": {str(year): sha256(path) for year, path in data_paths.items()},
    }
    temporary = artifact_dir / "model_bundle.joblib.tmp"
    model_path = artifact_dir / "model_bundle.joblib"
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(model_path)

    pl.DataFrame(metric_rows).write_csv(report_dir / "model_metrics.csv")
    bin_rows: list[dict[str, Any]] = []
    for label, probabilities in (
        ("prevalence_only", prevalence_predictions[2023]),
        ("selected_uncalibrated", base_2023),
        ("selected_recalibrated", calibrated_2023),
    ):
        for row in calibration_bins(outcomes[2023], probabilities, bins=10):
            bin_rows.append({"model": label, **row})
    pl.DataFrame(bin_rows).write_csv(report_dir / "calibration_bins_2023.csv")

    coefficients = [
        {
            "feature": feature,
            "coefficient": float(value),
            "absolute_coefficient": float(abs(value)),
            "exp_coefficient": float(np.exp(np.clip(value, -20, 20))),
        }
        for feature, value in zip(feature_names, selected_model.coef_[0], strict=True)
    ]
    pl.DataFrame(coefficients).sort("absolute_coefficient", descending=True).write_csv(
        report_dir / "selected_model_coefficients.csv"
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "development_limit": args.limit,
        "development_year": 2022,
        "selection_and_calibration_year": 2023,
        "locked_test_year_loaded": False,
        "prevalence_2022": prevalence_2022,
        "selection_rule": "Lowest 2023 Brier score among converged candidates; smaller C breaks exact ties",
        "candidate_models": candidates,
        "selected_C": selected_c,
        "calibration": calibration,
        "calibration_decision": {
            "applied": apply_recalibration,
            "rule": "Apply only if 2023 Brier score improves and log loss does not worsen",
            "uncalibrated_brier_score": base_2023_metrics["brier_score"],
            "recalibrated_brier_score": calibrated_metrics["brier_score"],
            "uncalibrated_log_loss": base_2023_metrics["log_loss"],
            "recalibrated_log_loss": calibrated_metrics["log_loss"],
        },
        "calibrated_2023_metrics_are_in_sample": True,
        "model_artifact": str(model_path.relative_to(PROJECT_ROOT)),
        "model_artifact_sha256": sha256(model_path),
    }
    (report_dir / "training_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report_dir / "training_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

