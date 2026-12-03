#!/usr/bin/env python3
"""Preflight, dry-run, or execute the single locked 2024 PTB evaluation."""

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
    prediction_metrics,
    threshold_metrics,
)
from src.modeling.preprocessing import configured_columns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = PROJECT_ROOT / "config" / "evaluation_protocol.json"
DEFAULT_FEATURE_CONFIG = PROJECT_ROOT / "config" / "model_feature_sets.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "interim" / "natality_harmonised"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "cdc_natality"
DEFAULT_REGISTRY = PROJECT_ROOT / "config" / "natality_variable_registry.csv"
DEFAULT_QA_DIR = PROJECT_ROOT / "reports" / "harmonisation"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "modeling" / "locked_2024"
CONFIRMATION_TOKEN = "UNBLIND_2024_AND_RUN_LOCKED_EVALUATION"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "dry-run", "execute"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--feature-config", type=Path, default=DEFAULT_FEATURE_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--qa-dir", type=Path, default=DEFAULT_QA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--confirmation-token")
    parser.add_argument("--limit", type=int, help="Dry-run-only row limit")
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
    feature_config_path: Path,
    raw_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify every frozen input without loading any locked-year outcome."""
    protocol = load_json(protocol_path)
    feature_config = load_json(feature_config_path)
    checks: dict[str, Any] = {
        "protocol_sha256": sha256(protocol_path),
        "feature_config_sha256": sha256(feature_config_path),
        "model_artifacts": {},
    }
    if checks["feature_config_sha256"] != protocol["feature_config_sha256"]:
        raise ValueError("feature configuration hash differs from the frozen protocol")
    if protocol["locked_test_year"] != 2024 or protocol["outcome"] != "ptb":
        raise ValueError("unexpected locked-year protocol")
    if feature_config["locked_test_year"] != protocol["locked_test_year"]:
        raise ValueError("feature and evaluation configurations disagree on the locked year")

    for model in protocol["models"]:
        path = PROJECT_ROOT / model["artifact"]
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256(path)
        if actual != model["sha256"]:
            raise ValueError(f"frozen artifact hash mismatch: {model['name']}")
        checks["model_artifacts"][model["name"]] = actual

    raw_archive = raw_dir / "Nat2024us.zip"
    if not raw_archive.is_file():
        raise FileNotFoundError(raw_archive)
    blind_report_path = PROJECT_ROOT / "reports" / "data_validation" / "natality_2024_validation.json"
    blind_report = load_json(blind_report_path)
    if blind_report.get("outcomes", {}).get("status") != "BLINDED":
        raise ValueError("2024 validation report is not marked BLINDED")
    if blind_report.get("counts", {}).get("short_records", 1) != 0:
        raise ValueError("2024 raw validation reported malformed records")
    checks["raw_2024_archive_sha256"] = sha256(raw_archive)
    checks["blind_validation_report_sha256"] = sha256(blind_report_path)
    return protocol, feature_config, checks


def required_columns(protocol: dict[str, Any], feature_config: dict[str, Any]) -> list[str]:
    features = configured_columns(feature_config, "prenatal_baseline").all
    subgroups = protocol["subgroup_reporting"]["variables"]
    return list(dict.fromkeys([*features, *subgroups, "birth_year", "resident_status", "ptb"]))


def validate_parquet_contract(
    path: Path,
    year: int,
    columns: list[str],
    *,
    read_values: bool,
) -> dict[str, Any]:
    parquet = pq.ParquetFile(path)
    names = set(parquet.schema.names)
    missing = sorted(set(columns) - names)
    if missing:
        raise ValueError(f"required evaluation columns missing: {missing}")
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
                pl.col("ptb").is_not_null().sum().alias("eligible_rows"),
            )
            .collect()
            .to_dicts()[0]
        )
        if structural["minimum_year"] != year or structural["maximum_year"] != year:
            raise ValueError(f"birth-year values do not match {year}")
        if structural["invalid_resident_status"]:
            raise ValueError("non-US-resident record present in harmonised cohort")
        if structural["eligible_rows"] == 0:
            raise ValueError("no outcome-eligible records")
        result.update(structural)
    return result


def load_evaluation_frame(
    path: Path,
    columns: list[str],
    limit: int | None,
) -> pd.DataFrame:
    lazy = pl.scan_parquet(path).filter(pl.col("ptb").is_not_null()).select(columns)
    if limit is not None:
        lazy = lazy.head(limit)
    frame = lazy.collect().to_pandas()
    if frame.empty:
        raise ValueError("evaluation frame is empty")
    return frame


def final_probabilities(bundle: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    matrix = bundle["preprocessor"].transform(frame)
    probability = bundle["estimator"].predict_proba(matrix)[:, 1]
    calibration = bundle["calibration"]
    return apply_logistic_recalibration(
        probability,
        float(calibration["final_intercept"]),
        float(calibration["final_slope"]),
    )


def subgroup_rows(
    frame: pd.DataFrame,
    outcomes: np.ndarray,
    probabilities: np.ndarray,
    protocol: dict[str, Any],
) -> list[dict[str, Any]]:
    rules = protocol["subgroup_reporting"]
    rows: list[dict[str, Any]] = []
    for variable in rules["variables"]:
        values = frame[variable].astype(object).where(frame[variable].notna(), "<Missing>")
        for level in sorted(values.unique(), key=str):
            mask = values.eq(level).to_numpy()
            y = outcomes[mask]
            p = probabilities[mask]
            events = int(y.sum())
            non_events = int(y.size - events)
            eligible = (
                y.size >= rules["minimum_n"]
                and events >= rules["minimum_events"]
                and non_events >= rules["minimum_non_events"]
            )
            row: dict[str, Any] = {
                "subgroup_variable": variable,
                "subgroup_level": str(level),
                "n": int(y.size),
                "events": events,
                "non_events": non_events,
                "prevalence": float(y.mean()) if y.size else None,
                "performance_reported": eligible,
                "suppression_reason": None if eligible else "Below frozen minimum cell-size rule",
            }
            if eligible:
                row.update(prediction_metrics(y, p))
            rows.append(row)
    return rows


def evaluate(
    path: Path,
    year: int,
    protocol: dict[str, Any],
    feature_config: dict[str, Any],
    checks: dict[str, Any],
    output_dir: Path,
    *,
    mode: str,
    limit: int | None,
) -> dict[str, Any]:
    columns = required_columns(protocol, feature_config)
    contract = validate_parquet_contract(path, year, columns, read_values=True)
    frame = load_evaluation_frame(path, columns, limit)
    outcomes = frame["ptb"].to_numpy(dtype=np.int8)
    feature_columns = configured_columns(feature_config, "prenatal_baseline").all
    prediction_frame = frame.loc[:, list(feature_columns)]

    overall_rows: list[dict[str, Any]] = []
    interval_rows: list[dict[str, Any]] = []
    bins_rows: list[dict[str, Any]] = []
    primary_probability = None
    for model in protocol["models"]:
        bundle = joblib.load(PROJECT_ROOT / model["artifact"])
        if bundle.get("outcome") != "ptb" or bundle.get("feature_set") != "prenatal_baseline":
            raise ValueError(f"artifact contract mismatch: {model['name']}")
        probability = final_probabilities(bundle, prediction_frame)
        if probability.shape != outcomes.shape or not np.isfinite(probability).all():
            raise ValueError(f"invalid predictions: {model['name']}")
        metrics = prediction_metrics(outcomes, probability)
        overall_rows.append({"model": model["name"], "role": model["role"], **metrics})
        for method, interval in (
            ("DeLong", delong_auroc_interval(outcomes, probability, protocol["confidence_intervals"]["level"])),
            ("Brier influence normal", brier_score_interval(outcomes, probability, protocol["confidence_intervals"]["level"])),
        ):
            metric = "auroc" if method == "DeLong" else "brier_score"
            interval_rows.append({"model": model["name"], "metric": metric, "method": method, **interval})
        bins_rows.extend(
            {"model": model["name"], **row}
            for row in calibration_bins(outcomes, probability, bins=10)
        )
        if model["name"] == protocol["primary_model"]:
            primary_probability = probability
        del bundle
        gc.collect()

    reference_probability = np.full(outcomes.shape, protocol["reference_model"]["probability"], dtype=np.float64)
    overall_rows.append(
        {
            "model": "prevalence_only_reference",
            "role": "frozen reference",
            **prediction_metrics(outcomes, reference_probability),
        }
    )
    if primary_probability is None:
        raise ValueError("primary-model predictions were not produced")

    threshold_result = threshold_metrics(
        outcomes,
        primary_probability,
        protocol["threshold_reporting"]["fixed_probability_threshold"],
    )
    subgroups = subgroup_rows(frame, outcomes, primary_probability, protocol)
    primary_metrics = next(row for row in overall_rows if row["model"] == protocol["primary_model"])
    baseline_metrics = next(row for row in overall_rows if row["model"] == "linear_logistic")
    reference_metrics = next(row for row in overall_rows if row["model"] == "prevalence_only_reference")
    primary_auc_interval = next(
        row for row in interval_rows
        if row["model"] == protocol["primary_model"] and row["metric"] == "auroc"
    )
    success = {
        "lower_brier_than_prevalence_reference": primary_metrics["brier_score"] < reference_metrics["brier_score"],
        "brier_no_worse_than_linear_logistic": primary_metrics["brier_score"] <= baseline_metrics["brier_score"],
        "auroc_lower_95_ci_above_chance": primary_auc_interval["lower"] > 0.5,
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    pl.DataFrame(overall_rows).write_csv(output_dir / "overall_metrics.csv")
    pl.DataFrame(interval_rows).write_csv(output_dir / "confidence_intervals.csv")
    pl.DataFrame(bins_rows).write_csv(output_dir / "calibration_bins.csv")
    pl.DataFrame(subgroups).write_csv(output_dir / "subgroup_metrics.csv")
    (output_dir / "threshold_metrics.json").write_text(
        json.dumps(threshold_result, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "evaluated_year": year,
        "development_limit": limit,
        "locked_result": mode == "execute",
        "post_test_refitting_performed": False,
        "protocol_checks": checks,
        "data_contract": contract,
        "eligible_rows_evaluated": int(outcomes.size),
        "events": int(outcomes.sum()),
        "prevalence": float(outcomes.mean()),
        "success_criteria": success,
        "outputs": [
            "calibration_bins.csv",
            "confidence_intervals.csv",
            "overall_metrics.csv",
            "run_manifest.json",
            "subgroup_metrics.csv",
            "threshold_metrics.json"
        ],
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def preflight_report(
    protocol: dict[str, Any],
    feature_config: dict[str, Any],
    checks: dict[str, Any],
    data_dir: Path,
) -> dict[str, Any]:
    development_path = data_dir / "natality_2023_harmonised.parquet"
    contract = validate_parquet_contract(
        development_path,
        protocol["selection_and_calibration_year"],
        required_columns(protocol, feature_config),
        read_values=True,
    )
    locked_path = data_dir / f"natality_{protocol['locked_test_year']}_harmonised.parquet"
    return {
        "status": "PASS",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_input_checks": checks,
        "schema_contract_checked_against": contract,
        "locked_parquet_present": locked_path.exists(),
        "locked_results_present": DEFAULT_OUTPUT_DIR.exists(),
        "next_authorised_action": "dry-run" if not locked_path.exists() else "execute only with explicit token",
    }


def main() -> int:
    args = parse_args()
    protocol_path = absolute(args.protocol)
    feature_config_path = absolute(args.feature_config)
    data_dir = absolute(args.data_dir)
    raw_dir = absolute(args.raw_dir)
    registry = absolute(args.registry)
    qa_dir = absolute(args.qa_dir)
    output_dir = absolute(args.output_dir)
    protocol, feature_config, checks = verify_frozen_inputs(
        protocol_path,
        feature_config_path,
        raw_dir,
    )

    if args.mode == "preflight":
        if args.limit is not None or args.confirmation_token is not None:
            raise SystemExit("ERROR: preflight does not accept --limit or --confirmation-token")
        print(json.dumps(preflight_report(protocol, feature_config, checks, data_dir), indent=2))
        return 0

    if output_dir.exists():
        raise SystemExit(f"ERROR: output directory already exists; refusing overwrite: {output_dir}")

    if args.mode == "dry-run":
        if args.confirmation_token is not None:
            raise SystemExit("ERROR: dry-run does not accept a confirmation token")
        year = protocol["selection_and_calibration_year"]
        path = data_dir / f"natality_{year}_harmonised.parquet"
        manifest = evaluate(
            path,
            year,
            protocol,
            feature_config,
            checks,
            output_dir,
            mode="dry-run",
            limit=args.limit,
        )
        print(json.dumps(manifest, indent=2))
        return 0


    if args.limit is not None:
        raise SystemExit("ERROR: a locked execution cannot use --limit")
    if args.confirmation_token != CONFIRMATION_TOKEN:
        raise SystemExit(
            "ERROR: locked execution requires --confirmation-token " + CONFIRMATION_TOKEN
        )
    if output_dir != DEFAULT_OUTPUT_DIR:
        raise SystemExit("ERROR: locked execution must use the frozen default output directory")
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
    temporary_output = output_dir.with_name(output_dir.name + ".tmp")
    if temporary_output.exists():
        raise SystemExit(f"ERROR: stale temporary output exists: {temporary_output}")
    try:
        manifest = evaluate(
            path,
            year,
            protocol,
            feature_config,
            checks,
            temporary_output,
            mode="execute",
            limit=None,
        )
        temporary_output.replace(output_dir)
    except Exception:
        if temporary_output.exists():
            shutil.rmtree(temporary_output)
        raise
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
