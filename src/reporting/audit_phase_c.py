#!/usr/bin/env python3
"""Audit Phase C interpretation, subgroup completeness and rendered outputs."""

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
INTERPRET = ROOT / "reports" / "interpretability"
FIGURES = ROOT / "reports" / "figures" / "interpretability_subgroups"
SUBGROUP = ROOT / "reports" / "modeling" / "locked_2024_confirmatory" / "subgroup_metrics.csv"
AUDIT = FIGURES / "phase_c_audit.json"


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
        raise FileExistsError(f"refusing to overwrite Phase C audit: {AUDIT}")
    interpretation_manifest = json.loads((INTERPRET / "interpretability_manifest.json").read_text(encoding="utf-8"))
    phase_manifest = json.loads((FIGURES / "phase_c_manifest.json").read_text(encoding="utf-8"))
    plotted = json.loads((FIGURES / "phase_c_figure_data.json").read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []

    add(checks, "interpretation excluded locked 2024 outcomes", interpretation_manifest["locked_2024_outcomes_used"] is False, str(interpretation_manifest["locked_2024_outcomes_used"]))
    add(checks, "no model/calibration/threshold change", interpretation_manifest["model_calibration_or_threshold_change_performed"] is False and phase_manifest["model_calibration_or_threshold_change_performed"] is False, "both manifests false")
    add(checks, "causal interpretation prohibited", phase_manifest["causal_interpretation_permitted"] is False, str(phase_manifest["causal_interpretation_permitted"]))
    add(checks, "all subgroup levels declared retained", phase_manifest["all_prespecified_subgroup_levels_retained"] is True, str(phase_manifest["all_prespecified_subgroup_levels_retained"]))
    for manifest in (interpretation_manifest, phase_manifest):
        for relative, expected in manifest["source_hashes"].items():
            actual = sha256(ROOT / relative)
            add(checks, f"source hash: {relative}", actual == expected, f"expected={expected}; actual={actual}")
    for relative, expected in interpretation_manifest["output_hashes"].items():
        actual = sha256(ROOT / relative)
        add(checks, f"interpretation output hash: {relative}", actual == expected, f"expected={expected}; actual={actual}")
    for relative, expected in phase_manifest["output_hashes"].items():
        actual = sha256(ROOT / relative)
        add(checks, f"Phase C output hash: {relative}", actual == expected, f"expected={expected}; actual={actual}")

    sources = {
        "F9a_ebm_term_importance": read_csv(INTERPRET / "ebm_term_importance.csv"),
        "F9b_ebm_feature_functions": read_csv(INTERPRET / "ebm_feature_functions.csv"),
        "F9c_hgb_permutation_importance": read_csv(INTERPRET / "hgb_permutation_importance_2023.csv"),
        "F9d_hgb_ale": read_csv(INTERPRET / "hgb_ale_2023.csv"),
    }
    subgroup = read_csv(SUBGROUP)
    sources["F10_ptb_subgroup_audit"] = [r for r in subgroup if r["analysis_id"] == "ptb_prenatal"]
    sources["F11_lbw_subgroup_audit"] = [r for r in subgroup if r["analysis_id"] == "lbw_prenatal"]
    for key, rows in sources.items():
        add(checks, f"plotted data exactly reproduce source: {key}", plotted[key] == rows, f"source_rows={len(rows)}; plotted_rows={len(plotted[key])}")

    permutation = sources["F9c_hgb_permutation_importance"]
    permutation_groups: dict[tuple[str, str], set[int]] = {}
    for row in permutation:
        permutation_groups.setdefault((row["outcome"], row["feature"]), set()).add(int(row["repeat"]))
    add(checks, "all raw features have five permutation repeats", len(permutation_groups) == 18 and all(repeats == {1, 2, 3, 4, 5} for repeats in permutation_groups.values()), f"feature-outcome groups={len(permutation_groups)}")

    ale = sources["F9d_hgb_ale"]
    ale_groups = {(r["outcome"], r["feature"]) for r in ale}
    add(checks, "ALE covers both outcomes and both prespecified features", ale_groups == {("PTB", "maternal_age"), ("PTB", "prepregnancy_bmi"), ("LBW", "maternal_age"), ("LBW", "prepregnancy_bmi")}, str(sorted(ale_groups)))
    weighted_centers = {}
    for group in ale_groups:
        rows = [r for r in ale if (r["outcome"], r["feature"]) == group]
        total = sum(int(r["sample_n"]) for r in rows)
        weighted_centers[group] = sum(int(r["sample_n"]) * float(r["centered_ale_probability_change"]) for r in rows) / total
    add(checks, "ALE functions are weighted-centered at zero", all(abs(value) < 1e-12 for value in weighted_centers.values()), str(weighted_centers))

    for outcome, key in (("PTB", "F10_ptb_subgroup_audit"), ("LBW", "F11_lbw_subgroup_audit")):
        rows = sources[key]
        variables = {r["subgroup_variable"] for r in rows}
        suppressed_source = {(r["subgroup_variable"], r["subgroup_level"]) for r in rows if r["performance_reported"].lower() != "true"}
        suppressed_plot = {(r["subgroup_variable"], r["subgroup_level"]) for r in plotted[key] if r["performance_reported"].lower() != "true"}
        add(checks, f"{outcome} includes all 44 prespecified levels", len(rows) == 44 and len(variables) == 7, f"rows={len(rows)}; variables={len(variables)}")
        add(checks, f"{outcome} suppression status preserved", suppressed_source == suppressed_plot, f"suppressed={len(suppressed_source)}")

    focused = read_csv(INTERPRET / "focused_subgroup_summary.csv")
    expected_keys = {(r["subgroup_variable"], r["subgroup_level"]) for r in sources["F10_ptb_subgroup_audit"]}
    actual_keys = {(r["subgroup_variable"], r["subgroup_level"]) for r in focused}
    add(checks, "focused subgroup table retains every level", len(focused) == 44 and actual_keys == expected_keys, f"rows={len(focused)}")

    captions = (FIGURES / "captions.md").read_text(encoding="utf-8").lower()
    caption_count = captions.count("\n\nfigure ")
    add(checks, "captions contain six complete figure descriptions", caption_count == 6, f"caption_count={caption_count}")
    add(checks, "captions state non-causal boundary", "must not be interpreted as causal" in captions and "not causal" in captions and "do not establish causation" in captions, "EBM, permutation/ALE and subgroup boundaries found")

    pdfs = sorted(FIGURES.glob("F*.pdf"))
    pngs = sorted(FIGURES.glob("F*.png"))
    add(checks, "six vector PDFs present", len(pdfs) == 6, f"count={len(pdfs)}")
    add(checks, "six high-resolution PNGs present", len(pngs) == 6, f"count={len(pngs)}")
    for path in pdfs:
        reader = PdfReader(path)
        minimum_width = 880 if path.stem in {"F10_ptb_subgroup_audit", "F11_lbw_subgroup_audit"} else 1000
        valid = len(reader.pages) == 1 and float(reader.pages[0].mediabox.width) >= minimum_width
        add(checks, f"valid vector figure: {path.name}", valid, f"pages={len(reader.pages)}; width={reader.pages[0].mediabox.width if reader.pages else 0}")
    for path in pngs:
        with Image.open(path) as image:
            if path.stem in {"F9a_ebm_term_importance", "F9c_hgb_permutation_importance"}:
                minimum_height = 1450
            elif path.stem in {"F9b_ebm_feature_functions", "F9d_hgb_ale"}:
                minimum_height = 1650
            else:
                minimum_height = 2900
            minimum_width = 2700 if path.stem in {"F10_ptb_subgroup_audit", "F11_lbw_subgroup_audit"} else 3200
            valid = image.format == "PNG" and image.width >= minimum_width and image.height >= minimum_height
            add(checks, f"high-resolution preview: {path.name}", valid, f"pixels={image.width}x{image.height}")

    latex = (INTERPRET / "focused_subgroup_summary.tex").read_text(encoding="utf-8")
    add(checks, "LaTeX subgroup table structurally complete", latex.count(r"\begin{longtable}") == 1 and latex.count(r"\end{longtable}") == 1 and "All prespecified subgroup levels are retained" in latex, "longtable and boundary note found")

    passed = all(item["passed"] for item in checks)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if passed else "FAIL",
        "scope": "Independent Phase C interpretation, subgroup completeness, provenance and render audit",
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
