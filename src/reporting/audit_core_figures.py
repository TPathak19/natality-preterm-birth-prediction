#!/usr/bin/env python3
"""Independently audit the Phase B core-figure release and plotted sidecar data."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "reports" / "figures" / "core"
LOCKED = ROOT / "reports" / "modeling" / "locked_2024_confirmatory"
AUDIT = RELEASE / "core_figures_audit.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def add(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"check": name, "passed": bool(passed), "detail": detail})


def main() -> int:
    if AUDIT.exists() and os.environ.get("REFRESH_AUDIT") != "1":
        raise FileExistsError(f"refusing to overwrite figure audit: {AUDIT}")
    manifest = json.loads((RELEASE / "core_figures_manifest.json").read_text(encoding="utf-8"))
    plotted = json.loads((RELEASE / "core_figure_data.json").read_text(encoding="utf-8"))
    protocol = json.loads((ROOT / "config" / "locked_confirmatory_evaluation_protocol.json").read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []

    add(checks, "release marked reporting-only", manifest["reporting_only"] is True, str(manifest["reporting_only"]))
    add(checks, "no analytical change flag", manifest["model_calibration_or_threshold_change_performed"] is False, str(manifest["model_calibration_or_threshold_change_performed"]))
    for relative, expected in manifest["source_hashes"].items():
        actual = sha256(ROOT / relative)
        add(checks, f"source hash: {relative}", actual == expected, f"expected={expected}; actual={actual}")
    for relative, expected in manifest["figure_outputs"].items():
        actual = sha256(ROOT / relative)
        add(checks, f"output hash: {relative}", actual == expected, f"expected={expected}; actual={actual}")

    pdfs = sorted(RELEASE.glob("F*.pdf"))
    pngs = sorted(RELEASE.glob("F*.png"))
    add(checks, "eight vector PDFs present", len(pdfs) == 8, f"count={len(pdfs)}")
    add(checks, "eight PNG previews present", len(pngs) == 8, f"count={len(pngs)}")
    for path in pdfs:
        reader = PdfReader(path)
        box = reader.pages[0].mediabox if reader.pages else None
        if path.stem == "F1_study_design":
            valid = len(reader.pages) == 1 and box is not None and float(box.width) >= 750 and float(box.height) >= 280
        else:
            valid = len(reader.pages) == 1 and box is not None and float(box.width) > 800 and float(box.height) > 400
        add(checks, f"valid one-page vector file: {path.name}", valid, f"pages={len(reader.pages)}; size={box.width if box else 0}x{box.height if box else 0}")
    for path in pngs:
        with Image.open(path) as image:
            if path.stem == "F1_study_design":
                valid = image.format == "PNG" and image.width >= 2200 and image.height >= 800
            else:
                valid = image.format == "PNG" and image.width >= 2700 and image.height >= 1200
            add(checks, f"high-resolution preview: {path.name}", valid, f"format={image.format}; pixels={image.width}x{image.height}")

    captions = (RELEASE / "captions.md").read_text(encoding="utf-8")
    add(checks, "eight self-contained captions", captions.count("Figure ") == 8, f"caption_count={captions.count('Figure ')}")

    cohort = read_csv(ROOT / "reports" / "tables" / "cohort_flow_2022_2024.csv")
    overall = read_csv(LOCKED / "overall_metrics.csv")
    intervals = read_csv(LOCKED / "confidence_intervals.csv")
    differences = read_csv(LOCKED / "paired_model_differences.csv")
    temporal = read_csv(ROOT / "reports" / "thesis_tables" / "temporal_stability_2023_2024.csv")
    bins = read_csv(LOCKED / "calibration_bins.csv")
    thresholds = read_csv(LOCKED / "threshold_metrics.csv")
    main_ids = {"ptb_prenatal", "ptb_extended", "ptb_retrospective", "lbw_prenatal", "lbw_extended", "lbw_retrospective"}
    expected = {
        "F2_cohort_flow": cohort,
        "F4_metrics": [r for r in overall if r["analysis_id"] in main_ids and r["model_family"] != "prevalence_only"],
        "F4_intervals": [r for r in intervals if r["analysis_id"] in main_ids and r["metric"] == "auroc"],
        "F5_availability_gains": [r for r in differences if r["comparison"] == "availability_set_primary_models"],
        "F6_temporal_stability": [r for r in temporal if r["analysis_id"] in main_ids],
        "F7_calibration": [r for r in bins if r["analysis_id"] in main_ids and r["model_id"] in {a["primary_model_id"] for a in protocol["analyses"]}],
        "F8_threshold_performance": thresholds,
    }
    comparisons = {
        "F2_cohort_flow": plotted["F2_cohort_flow"],
        "F4_metrics": plotted["F4_overall_discrimination"]["metrics"],
        "F4_intervals": plotted["F4_overall_discrimination"]["auroc_intervals"],
        "F5_availability_gains": plotted["F5_availability_gains"],
        "F6_temporal_stability": plotted["F6_temporal_stability"],
        "F7_calibration": plotted["F7_calibration"],
        "F8_threshold_performance": plotted["F8_threshold_performance"],
    }
    for key, expected_rows in expected.items():
        actual_rows = comparisons[key]
        add(checks, f"plotted data exactly reproduce source: {key}", actual_rows == expected_rows, f"source_rows={len(expected_rows)}; plotted_rows={len(actual_rows)}")

    calibration_groups: dict[tuple[str, str], int] = {}
    for row in plotted["F7_calibration"]:
        key = (row["analysis_id"], row["model_id"])
        calibration_groups[key] = calibration_groups.get(key, 0) + 1
    add(checks, "six calibration panels with ten bins", len(calibration_groups) == 6 and set(calibration_groups.values()) == {10}, str(calibration_groups))

    primary_ids = {item["primary_model_id"] for item in protocol["analyses"]}
    threshold_ids = {row["model_id"] for row in plotted["F8_threshold_performance"]}
    add(checks, "threshold panels use frozen primary models", threshold_ids == primary_ids, f"threshold_ids={len(threshold_ids)}; primary_ids={len(primary_ids)}")
    add(checks, "all threshold values within probability bounds", all(0 < float(row["threshold"]) < 1 for row in thresholds), "all 7 thresholds checked")

    passed = all(item["passed"] for item in checks)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if passed else "FAIL",
        "scope": "Independent numerical, provenance and file-integrity audit for Phase B core figures",
        "model_calibration_or_threshold_change_performed": False,
        "checks_passed": sum(bool(item["passed"]) for item in checks),
        "checks_total": len(checks),
        "checks": checks,
    }
    AUDIT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['status']}: {report['checks_passed']}/{report['checks_total']} checks")
    print(AUDIT)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
