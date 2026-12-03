import hashlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def protocol() -> dict:
    return json.loads((ROOT / "config" / "evaluation_protocol.json").read_text())


def test_frozen_model_artifact_hashes_match() -> None:
    cfg = protocol()
    assert cfg["primary_model"] == "histogram_gradient_boosting"
    artifact_paths = [ROOT / model["artifact"] for model in cfg["models"]]
    if not all(path.exists() for path in artifact_paths):
        pytest.skip("fitted model artifacts are intentionally excluded from the public repository")
    for model in cfg["models"]:
        path = ROOT / model["artifact"]
        assert sha256(path) == model["sha256"]


def test_locked_year_lifecycle_is_consistent() -> None:
    cfg = protocol()
    locked = ROOT / "data" / "interim" / "natality_harmonised" / f"natality_{cfg['locked_test_year']}_harmonised.parquet"
    if not locked.exists():
        return

    manifest_path = ROOT / "reports" / "modeling" / "locked_2024_confirmatory" / "run_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text())
    assert manifest["evaluated_year"] == cfg["locked_test_year"]
    assert manifest["locked_result"] is True
    assert manifest["post_test_refitting_performed"] is False


def test_threshold_and_subgroup_rules_are_frozen() -> None:
    cfg = protocol()
    threshold = cfg["threshold_reporting"]["fixed_probability_threshold"]
    rules = cfg["subgroup_reporting"]
    assert 0.0 < threshold < 1.0
    assert rules["minimum_n"] >= 1000
    assert rules["minimum_events"] >= 100
    assert rules["minimum_non_events"] >= 100
    assert len(rules["variables"]) == len(set(rules["variables"]))
