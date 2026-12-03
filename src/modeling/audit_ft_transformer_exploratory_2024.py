#!/usr/bin/env python3
"""Audit the completed one-use FT-Transformer 2024 extension evaluation.

This audit reads only aggregate artefacts. It does not reopen record-level 2024 data.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "reports" / "deep_learning_extension" / "exploratory_2024"
FREEZE = ROOT / "config" / "ft_transformer_extension_freeze.json"
RESULT = OUTPUT_DIR / "exploratory_2024_results.json"
MANIFEST = OUTPUT_DIR / "completion_manifest.json"
LOCKED_METRICS = ROOT / "reports" / "modeling" / "locked_2024_confirmatory" / "overall_metrics.csv"
AUDIT = OUTPUT_DIR / "audit.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_locked_hgb() -> dict[str, str]:
    with LOCKED_METRICS.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        matches = [
            row for row in rows
            if row["analysis_id"] == "ptb_prenatal"
            and row["model_family"] == "histogram_gradient_boosting"
        ]
    if len(matches) != 1:
        raise RuntimeError(f"expected one locked prenatal PTB HGB row; found {len(matches)}")
    return matches[0]


def exact_metric_checks(result_metrics: dict[str, Any], locked: dict[str, str]) -> dict[str, bool]:
    fields = (
        "n",
        "events",
        "prevalence",
        "mean_predicted_risk",
        "auroc",
        "average_precision",
        "pr_auc",
        "pr_auc_trapezoidal",
        "brier_score",
        "log_loss",
        "calibration_intercept",
        "calibration_slope",
    )
    checks: dict[str, bool] = {}
    for field in fields:
        expected = int(locked[field]) if field in {"n", "events"} else float(locked[field])
        checks[field] = result_metrics[field] == expected
    return checks


def main() -> None:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    locked_hgb = load_locked_hgb()

    comparator_checks = exact_metric_checks(
        result["frozen_hgb_comparator"]["metrics"], locked_hgb
    )
    checks = {
        "result_hash_matches_completion_manifest": sha256(RESULT) == manifest["result_sha256"],
        "freeze_hash_matches_completion_manifest": sha256(FREEZE) == manifest["freeze_sha256"],
        "freeze_hash_matches_result": sha256(FREEZE) == result["freeze_sha256"],
        "data_hash_matches_frozen_expectation": (
            result["data_sha256"] == freeze["expected_2024"]["sha256"]
        ),
        "cohort_size_matches_frozen_expectation": (
            result["n"] == freeze["expected_2024"]["ptb_eligible_records"]
        ),
        "event_count_matches_frozen_expectation": (
            result["events"] == freeze["expected_2024"]["ptb_events"]
        ),
        "evaluation_status_complete": (
            result["status"] == "EXPLORATORY_2024_EVALUATION_COMPLETE"
        ),
        "reporting_status_is_post_hoc_exploratory": (
            result["reporting_status"] == "post_hoc_exploratory"
        ),
        "no_post_test_refitting": result["post_test_refitting_performed"] is False,
        "single_run_recorded_complete": manifest["single_run_complete"] is True,
        "model_recorded_unchanged": manifest["models_unchanged"] is True,
        "calibration_recorded_unchanged": manifest["calibration_unchanged"] is True,
        "threshold_recorded_unchanged": manifest["threshold_unchanged"] is True,
        "practical_added_value_not_met": result["practical_added_value_met"] is False,
        "all_locked_hgb_metrics_reproduced_exactly": all(comparator_checks.values()),
        "one_use_output_directory_present": OUTPUT_DIR.exists(),
    }
    passed = all(checks.values())
    report = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if passed else "FAIL",
        "scope": "aggregate artefacts only; record-level 2024 data not opened",
        "checks": checks,
        "locked_hgb_exact_metric_checks": comparator_checks,
        "result_sha256": sha256(RESULT),
        "completion_manifest_sha256": sha256(MANIFEST),
        "freeze_sha256": sha256(FREEZE),
    }
    AUDIT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"exploratory 2024 audit: {report['status']}", flush=True)
    if not passed:
        failed = [name for name, value in checks.items() if not value]
        raise RuntimeError(f"exploratory 2024 audit failed: {failed}")


if __name__ == "__main__":
    main()
