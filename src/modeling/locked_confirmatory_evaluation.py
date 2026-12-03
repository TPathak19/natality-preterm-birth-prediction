#!/usr/bin/env python3
"""Preflight, dry-run, or execute the complete locked 2024 model matrix."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq

from src.data.harmonise_natality import harmonise_year
from src.modeling.metrics import (
    apply_logistic_recalibration,
    brier_score_interval,
    calibration_bins,
    delong_auroc_interval,
    paired_brier_difference_interval,
    paired_delong_auroc_difference_interval,
    prediction_metrics,
    threshold_metrics,
)
from src.modeling.preprocessing import configured_columns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = PROJECT_ROOT / "config" / "locked_confirmatory_evaluation_protocol.json"
DEFAULT_MATRIX = PROJECT_ROOT / "config" / "confirmatory_analysis_matrix.json"
DEFAULT_FEATURE_CONFIG = PROJECT_ROOT / "config" / "model_feature_sets.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "interim" / "natality_harmonised"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "cdc_natality"
DEFAULT_REGISTRY = PROJECT_ROOT / "config" / "natality_variable_registry.csv"
DEFAULT_QA_DIR = PROJECT_ROOT / "reports" / "harmonisation"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "modeling" / "locked_2024_confirmatory"
CONFIRMATION_TOKEN = "UNBLIND_2024_AND_RUN_COMPLETE_LOCKED_MATRIX"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "dry-run", "execute"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--feature-config", type=Path, default=DEFAULT_FEATURE_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--qa-dir", type=Path, default=DEFAULT_QA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--confirmation-token")
    parser.add_argument("--limit", type=int, help="Dry-run-only eligible-row limit per analysis")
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


def verify_frozen_inputs(
    protocol_path: Path,
    matrix_path: Path,
    feature_config_path: Path,
    raw_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = load_json(protocol_path)
    matrix = load_json(matrix_path)
    feature_config = load_json(feature_config_path)
    checks: dict[str, Any] = {
        "protocol_sha256": sha256(protocol_path),
        "analysis_matrix_sha256": sha256(matrix_path),
        "feature_config_sha256": sha256(feature_config_path),
        "model_artifacts": {},
    }
    if checks["analysis_matrix_sha256"] != protocol["analysis_matrix_sha256"]:
        raise ValueError("analysis matrix differs from the frozen protocol")
    if checks["feature_config_sha256"] != protocol["feature_config_sha256"]:
        raise ValueError("feature configuration differs from the frozen protocol")
    if protocol["locked_test_year"] != 2024 or matrix["locked_test_year"] != 2024:
        raise ValueError("unexpected locked test year")
    for analysis in protocol["analyses"]:
        for model in analysis["models"]:
            path = PROJECT_ROOT / model["artifact"]
            if not path.is_file():
                raise FileNotFoundError(path)
            actual = sha256(path)
            if actual != model["sha256"]:
                raise ValueError(f"artifact hash mismatch: {model['model_id']}")
            checks["model_artifacts"][model["model_id"]] = actual
    raw_archive = raw_dir / "Nat2024us.zip"
    blind_report_path = PROJECT_ROOT / "reports" / "data_validation" / "natality_2024_validation.json"
    if not raw_archive.is_file() or not blind_report_path.is_file():
        raise FileNotFoundError("2024 raw archive or blinded validation report missing")
    blind_report = load_json(blind_report_path)
    if blind_report.get("outcomes", {}).get("status") != "BLINDED":
        raise ValueError("2024 validation report is not BLINDED")
    if blind_report.get("counts", {}).get("short_records", 1) != 0:
        raise ValueError("2024 raw validation found malformed records")
    checks["raw_2024_archive_sha256"] = sha256(raw_archive)
    checks["blind_validation_report_sha256"] = sha256(blind_report_path)
    return protocol, feature_config, checks


def all_required_columns(protocol: dict[str, Any], feature_config: dict[str, Any]) -> list[str]:
    columns = {"birth_year", "resident_status", "ptb", "lbw", "gestational_age_weeks"}
    columns.update(protocol["subgroup_reporting"]["variables"])
    for analysis in protocol["analyses"]:
        columns.update(configured_columns(feature_config, analysis["feature_set"]).all)
    return sorted(columns)


def validate_parquet_contract(
    path: Path,
    year: int,
    required: list[str],
    *,
    read_values: bool,
) -> dict[str, Any]:
    parquet = pq.ParquetFile(path)
    missing = sorted(set(required) - set(parquet.schema.names))
    if missing:
        raise ValueError(f"required columns missing: {missing}")
    metadata = parquet.schema_arrow.metadata or {}
    cohort = metadata.get(b"cohort", b"").decode("utf-8")
    if cohort != "US-resident singleton births":
        raise ValueError(f"unexpected cohort metadata: {cohort!r}")
    result: dict[str, Any] = {
        "path": str(path),
        "rows": parquet.metadata.num_rows,
        "row_groups": parquet.metadata.num_row_groups,
        "cohort_metadata": cohort,
        "file_sha256": sha256(path),
    }
    if read_values:
        structural = (
            pl.scan_parquet(path)
            .select(
                pl.col("birth_year").min().alias("minimum_year"),
                pl.col("birth_year").max().alias("maximum_year"),
                (~pl.col("resident_status").is_in([1, 2, 3])).sum().alias("invalid_resident_status"),
                pl.col("ptb").is_not_null().sum().alias("ptb_eligible_rows"),
                pl.col("lbw").is_not_null().sum().alias("lbw_eligible_rows"),
            )
            .collect()
            .to_dicts()[0]
        )
        if structural["minimum_year"] != year or structural["maximum_year"] != year:
            raise ValueError(f"birth-year values do not match {year}")
        if structural["invalid_resident_status"]:
            raise ValueError("non-US-resident record present")
        if not structural["ptb_eligible_rows"] or not structural["lbw_eligible_rows"]:
            raise ValueError("one or both outcome cohorts are empty")
        result.update(structural)
    return result


def load_analysis_frame(
    path: Path,
    analysis: dict[str, Any],
    feature_config: dict[str, Any],
    subgroup_variables: list[str],
    limit: int | None,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    features = list(configured_columns(feature_config, analysis["feature_set"]).all)
    outcome = analysis["outcome"]
    predicate = pl.col(outcome).is_not_null()
    if analysis["analysis_id"] == "lbw_term_prenatal_sensitivity":
        predicate &= pl.col("gestational_age_weeks") >= 37
    selected = list(dict.fromkeys([*features, *subgroup_variables, outcome]))
    lazy = pl.scan_parquet(path).filter(predicate).select(selected)
    if limit is not None:
        lazy = lazy.head(limit)
    frame = lazy.collect().to_pandas()
    y = frame[outcome].to_numpy(dtype=np.int8)
    if frame.empty or np.unique(y).size != 2:
        raise ValueError(f"empty or constant outcome for {analysis['analysis_id']}")
    return frame, y, features


def final_probabilities(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    probability = bundle["estimator"].predict_proba(bundle["preprocessor"].transform(X))[:, 1]
    calibration = bundle["calibration"]
    return apply_logistic_recalibration(
        probability,
        float(calibration["final_intercept"]),
        float(calibration["final_slope"]),
    )


def subgroup_rows(
    frame: pd.DataFrame,
    y: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    analysis_id: str,
    rules: dict[str, Any],
    level: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variable in rules["variables"]:
        values = frame[variable].astype(object).where(frame[variable].notna(), "<Missing>")
        for subgroup_level in sorted(values.unique(), key=str):
            mask = values.eq(subgroup_level).to_numpy()
            sy = y[mask]
            sp = probability[mask]
            events = int(sy.sum())
            non_events = int(sy.size - events)
            eligible = (
                sy.size >= rules["minimum_n"]
                and events >= rules["minimum_events"]
                and non_events >= rules["minimum_non_events"]
            )
            row: dict[str, Any] = {
                "analysis_id": analysis_id,
                "subgroup_variable": variable,
                "subgroup_level": str(subgroup_level),
                "n": int(sy.size),
                "events": events,
                "non_events": non_events,
                "prevalence": float(sy.mean()) if sy.size else None,
                "performance_reported": eligible,
                "suppression_reason": None if eligible else "Below frozen minimum cell-size rule",
            }
            if eligible:
                metrics = prediction_metrics(sy, sp)
                auc_interval = delong_auroc_interval(sy, sp, level)
                brier_interval = brier_score_interval(sy, sp, level)
                threshold_result = threshold_metrics(sy, sp, threshold)
                row.update(metrics)
                row.update(
                    {
                        "auroc_ci_lower": auc_interval["lower"],
                        "auroc_ci_upper": auc_interval["upper"],
                        "brier_ci_lower": brier_interval["lower"],
                        "brier_ci_upper": brier_interval["upper"],
                        "threshold": threshold,
                        "selection_rate_at_threshold": threshold_result["selection_rate"],
                        "sensitivity_at_threshold": threshold_result["sensitivity"],
                        "false_negative_rate_at_threshold": threshold_result["false_negative_rate"],
                        "specificity_at_threshold": threshold_result["specificity"],
                        "positive_predictive_value_at_threshold": threshold_result["positive_predictive_value"],
                        "negative_predictive_value_at_threshold": threshold_result["negative_predictive_value"],
                        "f1_score_at_threshold": threshold_result["f1_score"],
                    }
                )
            rows.append(row)
    return rows


def rows_to_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Build a report frame after inspecting every row for optional fields/types."""
    return pl.DataFrame(rows, infer_schema_length=None)


def difference_rows(
    analysis_id: str,
    comparison: str,
    y: np.ndarray,
    probability_a: np.ndarray,
    probability_b: np.ndarray,
    model_a: str,
    model_b: str,
    level: float,
) -> list[dict[str, Any]]:
    auc = paired_delong_auroc_difference_interval(y, probability_a, probability_b, level)
    brier = paired_brier_difference_interval(y, probability_a, probability_b, level)
    return [
        {
            "analysis_id": analysis_id,
            "comparison": comparison,
            "model_a": model_a,
            "model_b": model_b,
            "metric": "auroc_difference_a_minus_b",
            "interpretation": "positive favours model A",
            **auc,
        },
        {
            "analysis_id": analysis_id,
            "comparison": comparison,
            "model_a": model_a,
            "model_b": model_b,
            "metric": "brier_difference_a_minus_b",
            "interpretation": "negative favours model A",
            **brier,
        },
    ]


def evaluate(
    data_path: Path,
    year: int,
    protocol: dict[str, Any],
    feature_config: dict[str, Any],
    checks: dict[str, Any],
    output_dir: Path,
    *,
    mode: str,
    limit: int | None,
) -> dict[str, Any]:
    level = float(protocol["confidence_intervals"]["level"])
    subgroup_rules = protocol["subgroup_reporting"]
    overall_rows: list[dict[str, Any]] = []
    interval_rows: list[dict[str, Any]] = []
    difference_output: list[dict[str, Any]] = []
    bins_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    subgroups: list[dict[str, Any]] = []
    primary_cache: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
    analysis_manifests: list[dict[str, Any]] = []

    for analysis in protocol["analyses"]:
        analysis_id = analysis["analysis_id"]
        print(f"evaluating {analysis_id}", flush=True)
        frame, y, features = load_analysis_frame(
            data_path,
            analysis,
            feature_config,
            subgroup_rules["variables"],
            limit,
        )
        X = frame.loc[:, features]
        probabilities: dict[str, np.ndarray] = {}
        for model in analysis["models"]:
            bundle = joblib.load(PROJECT_ROOT / model["artifact"])
            if bundle.get("outcome") != analysis["outcome"] or bundle.get("feature_set") != analysis["feature_set"]:
                raise ValueError(f"artifact contract mismatch: {model['model_id']}")
            probability = final_probabilities(bundle, X)
            if probability.shape != y.shape or not np.isfinite(probability).all():
                raise ValueError(f"invalid probability: {model['model_id']}")
            probabilities[model["model_id"]] = probability
            metrics = prediction_metrics(y, probability)
            overall_rows.append(
                {
                    "analysis_id": analysis_id,
                    "outcome": analysis["outcome"],
                    "feature_set": analysis["feature_set"],
                    "model_id": model["model_id"],
                    "model_family": model["model_family"],
                    **metrics,
                }
            )
            auc = delong_auroc_interval(y, probability, level)
            brier = brier_score_interval(y, probability, level)
            interval_rows.extend(
                [
                    {"analysis_id": analysis_id, "model_id": model["model_id"], "metric": "auroc", "method": "DeLong", **auc},
                    {"analysis_id": analysis_id, "model_id": model["model_id"], "metric": "brier_score", "method": "Influence normal", **brier},
                ]
            )
            bins_rows.extend(
                {"analysis_id": analysis_id, "model_id": model["model_id"], **row}
                for row in calibration_bins(y, probability, bins=10)
            )
            del bundle
            gc.collect()

        reference_probability = np.full(y.shape, analysis["reference_probability"], dtype=np.float64)
        reference_id = f"{analysis_id}__prevalence_only"
        overall_rows.append(
            {
                "analysis_id": analysis_id,
                "outcome": analysis["outcome"],
                "feature_set": analysis["feature_set"],
                "model_id": reference_id,
                "model_family": "prevalence_only",
                **prediction_metrics(y, reference_probability),
            }
        )
        logistic_id = next(
            model["model_id"] for model in analysis["models"]
            if model["model_family"] == "logistic_l2"
        )
        for model_id, probability in probabilities.items():
            if model_id == logistic_id:
                continue
            difference_output.extend(
                difference_rows(
                    analysis_id,
                    "model_family_vs_logistic",
                    y,
                    probability,
                    probabilities[logistic_id],
                    model_id,
                    logistic_id,
                    level,
                )
            )
        primary_id = analysis["primary_model_id"]
        primary_probability = probabilities[primary_id]
        threshold = float(analysis["threshold"]["fixed_probability"])
        threshold_rows.append(
            {
                "analysis_id": analysis_id,
                "model_id": primary_id,
                **threshold_metrics(y, primary_probability, threshold),
            }
        )
        subgroups.extend(
            subgroup_rows(
                frame,
                y,
                primary_probability,
                threshold,
                analysis_id,
                subgroup_rules,
                level,
            )
        )
        primary_cache[analysis_id] = (y.copy(), primary_probability.copy(), primary_id)
        primary_auc = delong_auroc_interval(y, primary_probability, level)
        primary_brier = prediction_metrics(y, primary_probability)["brier_score"]
        logistic_brier = prediction_metrics(y, probabilities[logistic_id])["brier_score"]
        reference_brier = prediction_metrics(y, reference_probability)["brier_score"]
        analysis_manifests.append(
            {
                "analysis_id": analysis_id,
                "n": int(y.size),
                "events": int(y.sum()),
                "prevalence": float(y.mean()),
                "success": {
                    "primary_brier_lower_than_reference": primary_brier < reference_brier,
                    "primary_brier_no_worse_than_logistic": primary_brier <= logistic_brier,
                    "primary_auroc_lower_ci_above_chance": primary_auc["lower"] > 0.5,
                },
            }
        )
        del frame, X, y, probabilities, reference_probability
        gc.collect()

    for outcome in ("ptb", "lbw"):
        for a_id, b_id in (
            (f"{outcome}_extended", f"{outcome}_prenatal"),
            (f"{outcome}_retrospective", f"{outcome}_prenatal"),
            (f"{outcome}_retrospective", f"{outcome}_extended"),
        ):
            ya, pa, model_a = primary_cache[a_id]
            yb, pb, model_b = primary_cache[b_id]
            if not np.array_equal(ya, yb):
                raise ValueError(f"outcome cohorts differ for paired availability comparison: {a_id}, {b_id}")
            difference_output.extend(
                difference_rows(
                    a_id,
                    "availability_set_primary_models",
                    ya,
                    pa,
                    pb,
                    model_a,
                    model_b,
                    level,
                )
            )

    output_dir.mkdir(parents=True, exist_ok=False)
    outputs = {
        "overall_metrics.csv": overall_rows,
        "confidence_intervals.csv": interval_rows,
        "paired_model_differences.csv": difference_output,
        "calibration_bins.csv": bins_rows,
        "threshold_metrics.csv": threshold_rows,
        "subgroup_metrics.csv": subgroups,
    }
    for filename, rows in outputs.items():
        rows_to_frame(rows).write_csv(output_dir / filename)
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "evaluated_year": year,
        "development_limit": limit,
        "locked_result": mode == "execute",
        "post_test_refitting_performed": False,
        "protocol_checks": checks,
        "data_sha256": sha256(data_path),
        "analyses": analysis_manifests,
        "outputs": [*outputs.keys(), "run_manifest.json"],
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    args = parse_args()
    protocol_path = absolute(args.protocol)
    matrix_path = absolute(args.matrix)
    feature_config_path = absolute(args.feature_config)
    data_dir = absolute(args.data_dir)
    raw_dir = absolute(args.raw_dir)
    registry = absolute(args.registry)
    qa_dir = absolute(args.qa_dir)
    output_dir = absolute(args.output_dir)
    protocol, feature_config, checks = verify_frozen_inputs(
        protocol_path,
        matrix_path,
        feature_config_path,
        raw_dir,
    )
    required = all_required_columns(protocol, feature_config)

    if args.mode == "preflight":
        if args.limit is not None or args.confirmation_token is not None:
            raise SystemExit("ERROR: preflight does not accept --limit or --confirmation-token")
        development_path = data_dir / "natality_2023_harmonised.parquet"
        contract = validate_parquet_contract(development_path, 2023, required, read_values=True)
        result = {
            "status": "PASS",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "checks": checks,
            "analysis_count": len(protocol["analyses"]),
            "model_count": sum(len(item["models"]) for item in protocol["analyses"]),
            "schema_contract_checked_against": contract,
            "locked_parquet_present": (data_dir / "natality_2024_harmonised.parquet").exists(),
            "locked_results_present": DEFAULT_OUTPUT_DIR.exists(),
        }
        print(json.dumps(result, indent=2))
        return 0

    if output_dir.exists():
        raise SystemExit(f"ERROR: output directory already exists; refusing overwrite: {output_dir}")
    if args.mode == "dry-run":
        if args.confirmation_token is not None:
            raise SystemExit("ERROR: dry-run does not accept a confirmation token")
        path = data_dir / "natality_2023_harmonised.parquet"
        manifest = evaluate(path, 2023, protocol, feature_config, checks, output_dir, mode="dry-run", limit=args.limit)
        print(json.dumps(manifest, indent=2))
        return 0


    if args.limit is not None:
        raise SystemExit("ERROR: locked execution cannot use --limit")
    if args.confirmation_token != CONFIRMATION_TOKEN:
        raise SystemExit("ERROR: locked execution requires --confirmation-token " + CONFIRMATION_TOKEN)
    if output_dir != DEFAULT_OUTPUT_DIR:
        raise SystemExit("ERROR: locked execution must use the frozen output directory")
    year = protocol["locked_test_year"]
    path = data_dir / f"natality_{year}_harmonised.parquet"
    if not path.exists():
        path, _ = harmonise_year(
            year,
            raw_dir=raw_dir,
            registry_path=registry,
            output_dir=data_dir,
            qa_dir=qa_dir,
            batch_size=100_000,
            limit=None,
        )
    validate_parquet_contract(path, year, required, read_values=True)
    temporary = output_dir.with_name(output_dir.name + ".tmp")
    if temporary.exists():
        raise SystemExit(f"ERROR: stale temporary output exists: {temporary}")
    try:
        manifest = evaluate(path, year, protocol, feature_config, checks, temporary, mode="execute", limit=None)
        temporary.replace(output_dir)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
