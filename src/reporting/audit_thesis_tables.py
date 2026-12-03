#!/usr/bin/env python3
"""Independently audit the immutable Phase A3 thesis-table release."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import polars as pl


ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "reports" / "thesis_tables"
LOCKED = ROOT / "reports" / "modeling" / "locked_2024_confirmatory"
AUDIT_PATH = RELEASE / "thesis_tables_audit.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def check(name: str, condition: bool, detail: str, checks: list[dict[str, object]]) -> None:
    checks.append({"check": name, "passed": bool(condition), "detail": detail})


def main() -> int:
    if AUDIT_PATH.exists():
        raise FileExistsError(f"refusing to overwrite existing audit: {AUDIT_PATH}")

    manifest = json.loads((RELEASE / "thesis_tables_manifest.json").read_text(encoding="utf-8"))
    checks: list[dict[str, object]] = []

    for relative, expected in manifest["source_hashes"].items():
        actual = sha256(ROOT / relative)
        check(f"source hash: {relative}", actual == expected, f"expected={expected}; actual={actual}", checks)
    for relative, expected in manifest["outputs"].items():
        actual = sha256(ROOT / relative)
        check(f"output hash: {relative}", actual == expected, f"expected={expected}; actual={actual}", checks)

    primary = pl.read_csv(RELEASE / "primary_performance_2024.csv")
    full = pl.read_csv(RELEASE / "full_model_performance_2024.csv")
    family = pl.read_csv(RELEASE / "model_family_differences_2024.csv")
    availability = pl.read_csv(RELEASE / "availability_differences_2024.csv")
    temporal = pl.read_csv(RELEASE / "temporal_stability_2023_2024.csv")
    threshold = pl.read_csv(RELEASE / "threshold_performance_2024.csv")
    sensitivity = pl.read_csv(RELEASE / "sensitivity_analyses_2024.csv")
    overall = pl.read_csv(LOCKED / "overall_metrics.csv")
    paired = pl.read_csv(LOCKED / "paired_model_differences.csv")
    frozen_threshold = pl.read_csv(LOCKED / "threshold_metrics.csv")

    check("primary row count", primary.height == 7, f"rows={primary.height}", checks)
    check("full fitted-model row count", full.height == 21, f"rows={full.height}", checks)
    check("model-family comparison count", family.height == 14, f"rows={family.height}", checks)
    check("availability comparison count", availability.height == 6, f"rows={availability.height}", checks)
    check("temporal comparison count", temporal.height == 7, f"rows={temporal.height}", checks)
    check("threshold row count", threshold.height == 7, f"rows={threshold.height}", checks)
    check("sensitivity row count", sensitivity.height == 4, f"rows={sensitivity.height}", checks)

    locked_fitted = overall.filter(pl.col("model_family") != "prevalence_only")
    core_metrics = ["n", "events", "prevalence", "auroc", "average_precision", "brier_score", "calibration_intercept", "calibration_slope"]
    source_primary = locked_fitted.filter(pl.col("model_id").is_in(primary["model_id"].to_list())).select("model_id", *core_metrics)
    release_primary = primary.select("model_id", *core_metrics)
    joined = release_primary.join(source_primary, on="model_id", suffix="_source")
    exact_primary = joined.height == 7 and all(
        joined.filter(pl.col(metric) != pl.col(f"{metric}_source")).is_empty() for metric in core_metrics
    )
    check("primary values reproduce locked source", exact_primary, f"matched_rows={joined.height}", checks)

    threshold_cols = [
        "analysis_id", "model_id", "threshold", "n", "true_positive", "false_positive", "true_negative", "false_negative",
        "selection_rate", "sensitivity", "false_negative_rate", "specificity", "positive_predictive_value",
        "negative_predictive_value", "f1_score",
    ]
    threshold_join = threshold.select(*threshold_cols).join(frozen_threshold.select(*threshold_cols), on=["analysis_id", "model_id"], suffix="_source")
    threshold_exact = threshold_join.height == 7 and all(
        threshold_join.filter(pl.col(column) != pl.col(f"{column}_source")).is_empty()
        for column in threshold_cols if column not in {"analysis_id", "model_id"}
    )
    check("threshold values reproduce frozen source", threshold_exact, f"matched_rows={threshold_join.height}", checks)

    family_source_count = paired.filter(pl.col("comparison") == "model_family_vs_logistic").height
    availability_source_count = paired.filter(pl.col("comparison") == "availability_set_primary_models").height
    check("paired family metrics fully represented", family_source_count == family.height * 2, f"source_metric_rows={family_source_count}", checks)
    check("paired availability metrics fully represented", availability_source_count == availability.height * 2, f"source_metric_rows={availability_source_count}", checks)

    ci_ok = (
        primary.filter((pl.col("auroc") < pl.col("auroc_ci_lower")) | (pl.col("auroc") > pl.col("auroc_ci_upper"))).is_empty()
        and primary.filter((pl.col("brier_score") < pl.col("brier_ci_lower")) | (pl.col("brier_score") > pl.col("brier_ci_upper"))).is_empty()
    )
    check("confidence intervals contain estimates", ci_ok, "AUROC and Brier intervals checked", checks)

    temporal_ok = temporal.filter(
        ((pl.col("auroc_2024") - pl.col("auroc_2023") - pl.col("auroc_change_2024_minus_2023")).abs() > 1e-14)
        | ((pl.col("average_precision_2024") - pl.col("average_precision_2023") - pl.col("average_precision_change_2024_minus_2023")).abs() > 1e-14)
        | ((pl.col("brier_score_2024") - pl.col("brier_score_2023") - pl.col("brier_change_2024_minus_2023")).abs() > 1e-14)
    ).is_empty()
    check("temporal deltas are arithmetic differences", temporal_ok, "2024 minus 2023 recomputed", checks)

    latex_files = sorted(RELEASE.glob("*.tex"))
    latex_ok = True
    latex_details: list[str] = []
    for path in latex_files:
        text = path.read_text(encoding="utf-8")
        valid = (
            text.count(r"\begin{table}") == text.count(r"\end{table}") == 1
            and text.count(r"\begin{tabular}") == text.count(r"\end{tabular}") == 1
            and re.search(r"\b(?:nan|none)\b", text, flags=re.IGNORECASE) is None
        )
        latex_ok &= valid
        latex_details.append(f"{path.name}={'PASS' if valid else 'FAIL'}")
    check("LaTeX fragment structural integrity", latex_ok and len(latex_files) == 7, "; ".join(latex_details), checks)

    passed = all(item["passed"] for item in checks)
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if passed else "FAIL",
        "scope": "Independent reporting-only audit of Phase A3 thesis tables",
        "model_calibration_or_threshold_change_performed": False,
        "checks_passed": sum(bool(item["passed"]) for item in checks),
        "checks_total": len(checks),
        "checks": checks,
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"{audit['status']}: {audit['checks_passed']}/{audit['checks_total']} checks")
    print(AUDIT_PATH)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
