#!/usr/bin/env python3
"""Freeze the exploratory FT-Transformer extension without reading 2024 data."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FREEZE_PATH = PROJECT_ROOT / "config" / "ft_transformer_extension_freeze.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load(path: str) -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / path).read_text(encoding="utf-8"))


def frozen_item(path: str, role: str) -> dict[str, str]:
    target = PROJECT_ROOT / path
    if not target.exists():
        raise FileNotFoundError(path)
    return {"path": path, "sha256": sha256(target), "role": role}


def main() -> None:
    if FREEZE_PATH.exists():
        raise RuntimeError("extension freeze already exists; refusing overwrite")
    selected = load("artifacts/deep_learning_extension/gate2/selected_model_decision.json")
    stability = load("reports/deep_learning_extension/seed_stability/seed_stability.json")
    completion = load("reports/modeling/locked_2024_confirmatory/completion_audit.json")
    protocol = load("config/deep_learning_extension_protocol.json")
    if selected["candidate_id"] != "C" or stability["status"] != "pass":
        raise RuntimeError("selected model or stability gate is not ready to freeze")
    if stability["read_2024"]:
        raise RuntimeError("stability stage unexpectedly reports 2024 access")

    frozen_files = [
        frozen_item("config/deep_learning_extension_protocol.json", "extension protocol"),
        frozen_item("config/deep_learning_seed_stability.json", "seed-stability specification"),
        frozen_item("config/model_feature_sets.json", "feature specification"),
        frozen_item("artifacts/deep_learning_extension/gate2/candidate_C.pt", "selected checkpoint"),
        frozen_item("artifacts/deep_learning_extension/gate2/preprocessor.joblib", "2022-fitted preprocessor"),
        frozen_item("artifacts/deep_learning_extension/gate2/selected_model_decision.json", "selection, calibration and threshold decision"),
        frozen_item("reports/deep_learning_extension/gate2/gate2_candidate_screening.json", "candidate-screening evidence"),
        frozen_item("reports/deep_learning_extension/seed_stability/seed_stability.json", "seed-stability evidence"),
        frozen_item("src/modeling/ft_transformer.py", "model implementation"),
        frozen_item("src/modeling/run_ft_transformer_exploratory_2024.py", "evaluation command"),
        frozen_item("src/modeling/metrics.py", "evaluation metrics"),
        frozen_item("artifacts/models/ptb_prenatal_gradient_boosting/model_bundle.joblib", "frozen HGB comparator"),
    ]
    command_path = PROJECT_ROOT / "src/modeling/run_ft_transformer_exploratory_2024.py"
    hgb_item = next(item for item in frozen_files if item["role"] == "frozen HGB comparator")
    freeze = {
        "version": "1.0",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "EXTENSION_FROZEN_AWAITING_EXPLORATORY_2024",
        "reporting_status": "post_hoc_exploratory",
        "development_specification_closed": True,
        "known_context": "The confirmatory 2024 results were known before this extension began; this run cannot be described as locked confirmatory validation.",
        "model": {
            "analysis_id": "ptb_prenatal_ft_transformer",
            "candidate_id": "C",
            "primary_seed": protocol["common_training"]["screening_seed"],
            "checkpoint_path": selected["checkpoint"],
            "checkpoint_sha256": selected["checkpoint_sha256"],
            "preprocessor_path": "artifacts/deep_learning_extension/gate2/preprocessor.joblib",
            "feature_config_path": "config/model_feature_sets.json",
            "batch_size": protocol["common_training"]["batch_size"],
            "calibration": {
                "retained": selected["recalibration_retained"],
                "intercept": selected["calibration_fit"]["intercept"],
                "slope": selected["calibration_fit"]["slope"],
                "fitted_on_year": 2023
            },
            "threshold": selected["threshold"],
            "threshold_rule": selected["threshold_rule"]
        },
        "comparator": {
            "model_id": "ptb_prenatal__histogram_gradient_boosting",
            "artifact_path": hgb_item["path"],
            "artifact_sha256": hgb_item["sha256"]
        },
        "evaluation": {
            "year": 2024,
            "reporting_status": "post_hoc_exploratory",
            "single_execution": True,
            "command": "python -m src.modeling.run_ft_transformer_exploratory_2024",
            "command_sha256": sha256(command_path),
            "output_directory": "reports/deep_learning_extension/exploratory_2024",
            "practical_added_value": protocol["practical_added_value"]
        },
        "expected_2024": {
            "path": completion["harmonised_data"]["path"],
            "sha256": completion["harmonised_data"]["sha256"],
            "ptb_eligible_records": completion["harmonised_data"]["ptb_eligible_records"],
            "ptb_events": completion["harmonised_data"]["ptb_events"],
            "source": "Copied from the completed confirmatory audit; the 2024 parquet was not opened during this freeze block."
        },
        "frozen_files": frozen_files,
        "prohibited_after_freeze": [
            "model refitting",
            "architecture changes",
            "preprocessing changes",
            "calibration changes",
            "threshold changes",
            "candidate substitution",
            "repeated 2024 execution"
        ]
    }
    FREEZE_PATH.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {FREEZE_PATH.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
