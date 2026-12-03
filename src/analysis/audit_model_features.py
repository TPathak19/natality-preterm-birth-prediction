#!/usr/bin/env python3
"""Audit configured model features across the 2022 and 2023 PTB cohorts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import polars as pl


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "model_feature_sets.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "interim" / "natality_harmonised"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "modeling"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def absolute(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def configured_features(config: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for set_name, groups in config["feature_sets"].items():
        for kind in ("numeric", "categorical", "binary"):
            for feature in groups[kind]:
                previous = result.get(feature)
                if previous is not None and previous != kind:
                    raise ValueError(f"{feature} has conflicting types: {previous} and {kind}")
                result[feature] = kind
    return result


def audit_year(path: Path, year: int, features: dict[str, str]) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    lazy = pl.scan_parquet(path).filter(pl.col("ptb").is_not_null())
    schema = lazy.collect_schema()
    missing = sorted(set(features) - set(schema.names()))
    if missing:
        raise ValueError(f"missing configured features in {year}: {missing}")
    cohort_n = lazy.select(pl.len()).collect().item()
    rows: list[dict[str, Any]] = []
    levels: dict[str, set[str]] = {}
    for feature, kind in sorted(features.items()):
        column = pl.col(feature)
        base = lazy.select(
            column.count().alias("nonmissing_n"),
            column.null_count().alias("missing_n"),
            column.n_unique().alias("distinct_n"),
        ).collect().row(0, named=True)
        row: dict[str, Any] = {
            "year": year,
            "feature": feature,
            "configured_type": kind,
            "physical_type": str(schema[feature]),
            "cohort_n": cohort_n,
            "nonmissing_n": base["nonmissing_n"],
            "missing_n": base["missing_n"],
            "missing_percent": 100 * base["missing_n"] / cohort_n,
            "distinct_n_including_null": base["distinct_n"],
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
        }
        if kind == "numeric":
            stats = lazy.select(
                column.min().alias("minimum"),
                column.max().alias("maximum"),
                column.mean().alias("mean"),
                column.median().alias("median"),
            ).collect().row(0, named=True)
            row.update(stats)
        else:
            values = lazy.select(column.cast(pl.String)).unique().collect()[feature].drop_nulls().to_list()
            levels[feature] = {str(value) for value in values}
        rows.append(row)
    return rows, levels


def main() -> int:
    args = parse_args()
    config_path = absolute(args.config)
    data_dir = absolute(args.data_dir)
    output_dir = absolute(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    features = configured_features(config)

    all_rows: list[dict[str, Any]] = []
    levels_by_year: dict[int, dict[str, set[str]]] = {}
    for year in (2022, 2023):
        rows, levels = audit_year(data_dir / f"natality_{year}_harmonised.parquet", year, features)
        all_rows.extend(rows)
        levels_by_year[year] = levels

    level_rows: list[dict[str, Any]] = []
    for feature in sorted(set(levels_by_year[2022]) | set(levels_by_year[2023])):
        development = levels_by_year[2022].get(feature, set())
        validation = levels_by_year[2023].get(feature, set())
        level_rows.append(
            {
                "feature": feature,
                "levels_2022": " | ".join(sorted(development)),
                "levels_2023": " | ".join(sorted(validation)),
                "only_in_2022": " | ".join(sorted(development - validation)),
                "only_in_2023": " | ".join(sorted(validation - development)),
            }
        )

    audit_path = output_dir / "feature_audit_2022_2023.csv"
    levels_path = output_dir / "category_level_audit_2022_2023.csv"
    pl.DataFrame(all_rows).write_csv(audit_path)
    pl.DataFrame(level_rows).write_csv(levels_path)

    unseen = [row for row in level_rows if row["only_in_2023"]]
    maximum_shift = max(
        abs(
            next(r["missing_percent"] for r in all_rows if r["year"] == 2023 and r["feature"] == feature)
            - next(r["missing_percent"] for r in all_rows if r["year"] == 2022 and r["feature"] == feature)
        )
        for feature in features
    )
    report = {
        "config_version": config["version"],
        "features_audited": len(features),
        "development_year": 2022,
        "validation_year": 2023,
        "unseen_2023_categories": unseen,
        "maximum_absolute_missingness_change_percentage_points": maximum_shift,
        "locked_2024_parquet_exists": (data_dir / "natality_2024_harmonised.parquet").exists(),
    }
    if report["locked_2024_parquet_exists"]:
        raise ValueError("locked 2024 Parquet unexpectedly exists")
    (output_dir / "feature_audit_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(audit_path)
    print(levels_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

