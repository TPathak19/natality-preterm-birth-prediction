#!/usr/bin/env python3
"""Audit the extension freeze without opening the 2024 parquet."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / "config" / "ft_transformer_extension_freeze.json"
AUDIT = ROOT / "reports" / "deep_learning_extension" / "freeze_audit.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    checks = []
    for item in freeze["frozen_files"]:
        path = ROOT / item["path"]
        actual = sha256(path) if path.exists() else None
        checks.append({
            "path": item["path"],
            "role": item["role"],
            "expected_sha256": item["sha256"],
            "actual_sha256": actual,
            "pass": actual == item["sha256"]
        })
    command_ok = (
        sha256(ROOT / "src/modeling/run_ft_transformer_exploratory_2024.py")
        == freeze["evaluation"]["command_sha256"]
    )
    completion = json.loads(
        (ROOT / "reports/modeling/locked_2024_confirmatory/completion_audit.json").read_text()
    )
    expected_2024_copied = (
        freeze["expected_2024"]["sha256"] == completion["harmonised_data"]["sha256"]
        and freeze["expected_2024"]["ptb_eligible_records"]
        == completion["harmonised_data"]["ptb_eligible_records"]
        and freeze["expected_2024"]["ptb_events"]
        == completion["harmonised_data"]["ptb_events"]
    )
    output_absent = not (ROOT / freeze["evaluation"]["output_directory"]).exists()
    passed = all(item["pass"] for item in checks) and command_ok and expected_2024_copied and output_absent
    report = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if passed else "FAIL",
        "freeze_path": str(FREEZE.relative_to(ROOT)),
        "freeze_sha256": sha256(FREEZE),
        "frozen_file_checks": checks,
        "evaluation_command_hash_pass": command_ok,
        "expected_2024_metadata_matches_prior_completion_audit": expected_2024_copied,
        "exploratory_output_directory_absent": output_absent,
        "opened_2024_parquet": False
    }
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"freeze audit: {report['status']}", flush=True)
    if not passed:
        raise RuntimeError("extension freeze audit failed")


if __name__ == "__main__":
    main()
