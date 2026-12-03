import json
from pathlib import Path

import polars as pl
import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    return json.loads((ROOT / "config" / "model_feature_sets.json").read_text())


def flattened_features(config: dict) -> set[str]:
    features: set[str] = set()
    for groups in config["feature_sets"].values():
        for kind in ("numeric", "categorical", "binary"):
            features.update(groups[kind])
    return features


def test_model_features_do_not_include_prohibited_fields() -> None:
    config = load_config()
    features = flattened_features(config)
    assert features.isdisjoint(config["never_predictors"])
    assert not any(feature.endswith("_reporting") for feature in features)
    assert "maternal_race_ethnicity" not in features
    assert "payment_source" not in features


def test_feature_sets_exist_in_both_development_schemas() -> None:
    config = load_config()
    features = flattened_features(config)
    paths = {
        year: ROOT / "data" / "interim" / "natality_harmonised" / f"natality_{year}_harmonised.parquet"
        for year in (2022, 2023)
    }
    if not all(path.exists() for path in paths.values()):
        pytest.skip("record-level development data are intentionally excluded from the public repository")
    schemas = {
        year: pl.scan_parquet(path).collect_schema()
        for year, path in paths.items()
    }
    assert features <= set(schemas[2022].names())
    assert features <= set(schemas[2023].names())
    assert all(schemas[2022][feature] == schemas[2023][feature] for feature in features)


def test_locked_2024_schema_is_compatible_after_authorised_unblinding() -> None:
    path = ROOT / "data" / "interim" / "natality_harmonised" / "natality_2024_harmonised.parquet"
    if not path.exists():
        return

    features = flattened_features(load_config())
    schema = pl.scan_parquet(path).collect_schema()
    assert features <= set(schema.names())
    manifest_path = ROOT / "reports" / "modeling" / "locked_2024_confirmatory" / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["locked_result"] is True
    assert manifest["post_test_refitting_performed"] is False

