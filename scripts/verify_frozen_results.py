#!/usr/bin/env python3
"""Verify the integrity of the published frozen results and evaluation code."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIRMATORY = ROOT / "results" / "frozen_2024" / "confirmatory"
EXPLORATORY = ROOT / "results" / "frozen_2024" / "exploratory_ft_transformer"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise SystemExit(f"FAIL: {path.relative_to(ROOT)}: expected {expected}, got {actual}")
    print(f"PASS: {path.relative_to(ROOT)}")


def main() -> None:
    audit = json.loads((CONFIRMATORY / "completion_audit.json").read_text())
    for name, expected in audit["output_hashes"].items():
        verify(CONFIRMATORY / name, expected)

    frozen_inputs = audit["frozen_input_hashes"]
    verify(
        ROOT / "src" / "modeling" / "locked_confirmatory_evaluation.py",
        frozen_inputs["evaluation_command_sha256"],
    )
    verify(
        ROOT / "config" / "locked_confirmatory_evaluation_protocol.json",
        frozen_inputs["protocol_sha256"],
    )
    verify(
        ROOT / "config" / "confirmatory_analysis_matrix.json",
        frozen_inputs["analysis_matrix_sha256"],
    )
    verify(
        ROOT / "config" / "model_feature_sets.json",
        frozen_inputs["feature_config_sha256"],
    )

    manifest = json.loads((EXPLORATORY / "completion_manifest.json").read_text())
    exploratory_audit = json.loads((EXPLORATORY / "audit.json").read_text())
    verify(EXPLORATORY / "exploratory_2024_results.json", manifest["result_sha256"])
    verify(EXPLORATORY / "completion_manifest.json", exploratory_audit["completion_manifest_sha256"])
    verify(ROOT / "config" / "ft_transformer_extension_freeze.json", manifest["freeze_sha256"])
    verify(
        ROOT / "src" / "modeling" / "run_ft_transformer_exploratory_2024.py",
        json.loads((EXPLORATORY / "exploratory_2024_results.json").read_text())[
            "evaluation_command_sha256"
        ],
    )

    print("All frozen result and code hashes match.")


if __name__ == "__main__":
    main()
