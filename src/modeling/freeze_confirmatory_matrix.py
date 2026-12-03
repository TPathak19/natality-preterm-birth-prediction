#!/usr/bin/env python3
"""Audit and freeze the complete pre-2024 confirmatory model matrix."""

from __future__ import annotations

import gc
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl

from src.modeling.metrics import apply_logistic_recalibration, threshold_metrics
from src.modeling.preprocessing import configured_columns
from src.modeling.train_confirmatory_analysis import load_frame


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MATRIX_PATH = PROJECT_ROOT / "config" / "confirmatory_analysis_matrix.json"
FEATURE_CONFIG_PATH = PROJECT_ROOT / "config" / "model_feature_sets.json"
DATA_DIR = PROJECT_ROOT / "data" / "interim" / "natality_harmonised"
PROTOCOL_PATH = PROJECT_ROOT / "config" / "locked_confirmatory_evaluation_protocol.json"
REPORT_DIR = PROJECT_ROOT / "reports" / "modeling" / "confirmatory"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def paths_for(analysis_id: str, family: str) -> tuple[Path, Path]:
    if analysis_id == "ptb_prenatal":
        special = {
            "logistic_l2": (
                "artifacts/models/ptb_prenatal_logistic/model_bundle.joblib",
                "reports/modeling/logistic_baseline/training_summary.json",
            ),
            "spline_logistic_sensitivity": (
                "artifacts/models/ptb_prenatal_spline_logistic/model_bundle.joblib",
                "reports/modeling/spline_logistic/training_summary.json",
            ),
            "histogram_gradient_boosting": (
                "artifacts/models/ptb_prenatal_gradient_boosting/model_bundle.joblib",
                "reports/modeling/gradient_boosting/training_summary.json",
            ),
        }
        if family in special:
            artifact, report = special[family]
            return PROJECT_ROOT / artifact, PROJECT_ROOT / report
    base = Path("reports/modeling/confirmatory") / analysis_id / family
    return (
        PROJECT_ROOT / "artifacts" / "models" / analysis_id / family / "model_bundle.joblib",
        PROJECT_ROOT / base / "training_summary.json",
    )


def selected_candidate(summary: dict[str, Any]) -> dict[str, Any]:
    candidates = summary.get("candidates", summary.get("candidate_models"))
    if candidates is None:
        raise ValueError("training summary has no candidate list")
    marked = [item for item in candidates if item.get("selected")]
    if len(marked) == 1:
        return marked[0]
    if "selected_C" in summary:
        matches = [item for item in candidates if float(item["C"]) == float(summary["selected_C"])]
    elif "selected_candidate" in summary:
        matches = [item for item in candidates if item.get("candidate") == summary["selected_candidate"]]
    else:
        raise ValueError("training summary has no selected candidate marker")
    if len(matches) != 1:
        raise ValueError("selected candidate does not resolve exactly once")
    return matches[0]


def final_metrics(summary: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    result = dict(candidate["splits"]["2023"])
    decision = summary["calibration_decision"]
    if decision["applied"]:
        result["brier_score"] = decision["recalibrated_brier_score"]
        result["log_loss"] = decision["recalibrated_log_loss"]
        result["calibration_intercept"] = 0.0
        result["calibration_slope"] = 1.0
    return result


def main() -> int:
    if (DATA_DIR / "natality_2024_harmonised.parquet").exists():
        raise SystemExit("ERROR: 2024 must remain locked while freezing the model matrix")
    for output in (
        PROTOCOL_PATH,
        REPORT_DIR / "model_family_comparison_2023.csv",
        REPORT_DIR / "artifact_inventory.json",
    ):
        if output.exists():
            raise SystemExit(f"ERROR: refusing to overwrite frozen output: {output}")

    matrix = load_json(MATRIX_PATH)
    feature_config = load_json(FEATURE_CONFIG_PATH)
    analyses_by_id = {item["analysis_id"]: item for item in matrix["analyses"]}
    inventory: list[dict[str, Any]] = []
    comparison: list[dict[str, Any]] = []
    protocol_analyses: list[dict[str, Any]] = []

    for analysis in matrix["analyses"]:
        analysis_id = analysis["analysis_id"]
        model_records: list[dict[str, Any]] = []
        for family in analysis["model_families"]:
            artifact_path, report_path = paths_for(analysis_id, family)
            if not artifact_path.is_file() or not report_path.is_file():
                raise FileNotFoundError(f"missing frozen input: {artifact_path} or {report_path}")
            bundle = joblib.load(artifact_path)
            if bundle.get("outcome") != analysis["outcome"]:
                raise ValueError(f"outcome mismatch in {artifact_path}")
            if bundle.get("feature_set") != analysis["feature_set"]:
                raise ValueError(f"feature-set mismatch in {artifact_path}")
            summary = load_json(report_path)
            candidate = selected_candidate(summary)
            metrics = final_metrics(summary, candidate)
            model_id = f"{analysis_id}__{family}"
            record = {
                "model_id": model_id,
                "analysis_id": analysis_id,
                "outcome": analysis["outcome"],
                "feature_set": analysis["feature_set"],
                "model_family": family,
                "artifact": str(artifact_path.relative_to(PROJECT_ROOT)),
                "artifact_sha256": sha256(artifact_path),
                "training_report": str(report_path.relative_to(PROJECT_ROOT)),
                "training_report_sha256": sha256(report_path),
                "calibration_applied": bool(bundle["calibration"]["applied"]),
                "auroc_2023": metrics["auroc"],
                "average_precision_2023": metrics["average_precision"],
                "brier_score_2023": metrics["brier_score"],
                "log_loss_2023": metrics["log_loss"],
            }
            inventory.append(record)
            comparison.append(dict(record))
            model_records.append(record)
            del bundle
            gc.collect()

        primary = next(
            item for item in model_records
            if item["model_family"] == "histogram_gradient_boosting"
        )
        if primary["brier_score_2023"] > min(item["brier_score_2023"] for item in model_records) + 1e-12:
            raise ValueError(f"HGB is not the lowest-Brier model for {analysis_id}")

        feature_columns = configured_columns(feature_config, analysis["feature_set"]).all
        data_path = DATA_DIR / "natality_2023_harmonised.parquet"
        term_only = analysis_id == "lbw_term_prenatal_sensitivity"
        X, y = load_frame(
            data_path,
            feature_columns,
            analysis["outcome"],
            term_only,
            limit=None,
        )
        bundle = joblib.load(PROJECT_ROOT / primary["artifact"])
        base_probability = bundle["estimator"].predict_proba(bundle["preprocessor"].transform(X))[:, 1]
        calibration = bundle["calibration"]
        probability = apply_logistic_recalibration(
            base_probability,
            float(calibration["final_intercept"]),
            float(calibration["final_slope"]),
        )
        if probability.shape != y.shape or not np.isfinite(probability).all():
            raise ValueError(f"invalid reloaded primary predictions for {analysis_id}")
        threshold = float(np.quantile(probability, 0.90, method="higher"))
        threshold_result = threshold_metrics(y, probability, threshold)
        protocol_analyses.append(
            {
                "analysis_id": analysis_id,
                "outcome": analysis["outcome"],
                "cohort_filter": analysis["cohort_filter"],
                "feature_set": analysis["feature_set"],
                "role": analysis["role"],
                "primary_model_id": primary["model_id"],
                "reference_probability": float(y.mean()) if analysis["outcome"] == "lbw" else None,
                "threshold": {
                    "derivation": "Higher empirical 90th percentile of final calibrated 2023 primary-model probabilities",
                    "fixed_probability": threshold,
                    "development_check": threshold_result,
                },
                "models": [
                    {
                        "model_id": item["model_id"],
                        "model_family": item["model_family"],
                        "artifact": item["artifact"],
                        "sha256": item["artifact_sha256"],
                    }
                    for item in model_records
                ],
            }
        )
        del X, y, bundle, base_probability, probability
        gc.collect()

    # Replace reference probabilities with their exact 2022 development prevalences.
    for item in protocol_analyses:
        primary_record = next(row for row in inventory if row["model_id"] == item["primary_model_id"])
        bundle = joblib.load(PROJECT_ROOT / primary_record["artifact"])
        item["reference_probability"] = float(bundle.get("development_prevalence", 0.08669234873684409))

    protocol = {
        "version": "0.2",
        "frozen_on": datetime.now(timezone.utc).isoformat(),
        "purpose": "Single locked 2024 evaluation of the complete proposal-aligned PTB and LBW matrix",
        "development_year": 2022,
        "selection_and_calibration_year": 2023,
        "locked_test_year": 2024,
        "analysis_matrix_sha256": sha256(MATRIX_PATH),
        "feature_config_sha256": sha256(FEATURE_CONFIG_PATH),
        "analyses": protocol_analyses,
        "confidence_intervals": {
            "level": 0.95,
            "auroc": "DeLong large-sample interval",
            "brier_score": "Normal interval from observation-level squared-error influence values",
            "paired_brier_difference": "Normal interval from paired observation-level loss differences",
            "other_metrics": "Point estimates; no inferential claim"
        },
        "subgroup_reporting": {
            "variables": [
                "maternal_age_group",
                "maternal_race_ethnicity",
                "maternal_education",
                "bmi_group",
                "smoked_during_pregnancy",
                "wic",
                "payment_source"
            ],
            "minimum_n": 1000,
            "minimum_events": 100,
            "minimum_non_events": 100,
            "below_rule": "Suppress performance estimates and report counts only",
            "primary_models_only": True,
            "interpretation": "Descriptive equity audit; no causal interpretation or unadjusted ranking of groups"
        },
        "locked_rules": [
            "Harmonise and load 2024 once only after every hash and schema check passes.",
            "Do not refit preprocessing, models, calibration or thresholds on 2024.",
            "Report all frozen analyses and models regardless of 2024 performance.",
            "Label retrospective benchmarks as non-antenatal and term-LBW as sensitivity analysis.",
            "Any later model development is post hoc and must not replace locked results."
        ]
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(comparison).sort(["outcome", "analysis_id", "brier_score_2023"]).write_csv(
        REPORT_DIR / "model_family_comparison_2023.csv"
    )
    (REPORT_DIR / "artifact_inventory.json").write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "analysis_matrix": str(MATRIX_PATH.relative_to(PROJECT_ROOT)),
                "analysis_matrix_sha256": sha256(MATRIX_PATH),
                "models": inventory,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    PROTOCOL_PATH.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(PROTOCOL_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
