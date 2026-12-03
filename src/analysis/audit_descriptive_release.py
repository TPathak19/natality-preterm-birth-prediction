#!/usr/bin/env python3
"""Audit the frozen 2022-2024 descriptive-table release."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TABLE_DIR = PROJECT_ROOT / "reports" / "tables"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--label", default="2022_2024")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> int:
    args = parse_args()
    table_dir = args.table_dir if args.table_dir.is_absolute() else PROJECT_ROOT / args.table_dir
    label = args.label
    manifest_path = table_dir / f"descriptive_manifest_{label}.json"
    audit_path = table_dir / f"descriptive_audit_{label}.json"
    if audit_path.exists():
        raise FileExistsError(f"refusing to overwrite descriptive audit: {audit_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in manifest["outputs"].values():
        path = PROJECT_ROOT / item["path"]
        require(path.is_file(), f"missing output: {path}")
        require(sha256(path) == item["sha256"], f"hash mismatch: {path}")

    cohort = pl.read_csv(table_dir / f"cohort_summary_{label}.csv")
    flow = pl.read_csv(table_dir / f"cohort_flow_{label}.csv")
    quality = pl.read_csv(table_dir / f"quality_control_{label}.csv")
    continuous = pl.read_csv(table_dir / f"continuous_summary_{label}.csv")
    categorical = pl.read_csv(table_dir / f"categorical_summary_{label}.csv")
    missingness = pl.read_csv(table_dir / f"harmonised_missingness_{label}.csv")

    require(cohort["year"].to_list() == [2022, 2023, 2024], "unexpected cohort years")
    require(flow.height == 24, "cohort-flow release must contain 24 rows")
    require(quality.height == 3, "quality-control release must contain three rows")
    require(continuous.height == 120, "continuous release must contain 120 rows")
    require(missingness.height == 156, "missingness release must contain 156 rows")

    old_flow = pl.read_csv(table_dir / "cohort_flow_2022_2023.csv")
    old_continuous = pl.read_csv(table_dir / "continuous_summary_2022_2023.csv")
    old_categorical = pl.read_csv(table_dir / "categorical_summary_2022_2023.csv")
    old_missingness = pl.read_csv(table_dir / "harmonised_missingness_2022_2023.csv")
    require(old_flow.equals(flow.filter(pl.col("year") < 2024).select(old_flow.columns)), "historical flow changed")
    historical_continuous = (
        continuous.filter((pl.col("year") < 2024) & pl.col("group").is_in(["All", "PTB", "Not PTB"]))
        .rename({"group": "ptb_group"})
        .select(old_continuous.columns)
    )
    require(old_continuous.equals(historical_continuous), "historical continuous summaries changed")
    require(
        old_categorical.equals(categorical.filter(pl.col("year") < 2024).select(old_categorical.columns)),
        "historical categorical summaries changed",
    )
    require(
        old_missingness.equals(missingness.filter(pl.col("year") < 2024).select(old_missingness.columns)),
        "historical missingness summaries changed",
    )

    categorical_totals = categorical.group_by(["year", "variable"]).agg(
        pl.col("n").sum().alias("category_n"),
        pl.col("ptb_eligible_n").sum().alias("category_ptb_eligible"),
        pl.col("ptb_cases").sum().alias("category_ptb_cases"),
        pl.col("lbw_eligible_n").sum().alias("category_lbw_eligible"),
        pl.col("lbw_cases").sum().alias("category_lbw_cases"),
    )
    categorical_check = categorical_totals.join(cohort, on="year")
    categorical_errors = categorical_check.filter(
        (pl.col("category_n") != pl.col("singleton_us_resident_records"))
        | (pl.col("category_ptb_eligible") != pl.col("ptb_eligible_records"))
        | (pl.col("category_ptb_cases") != pl.col("ptb_cases"))
        | (pl.col("category_lbw_eligible") != pl.col("lbw_eligible_records"))
        | (pl.col("category_lbw_cases") != pl.col("lbw_cases"))
    )
    require(categorical_errors.is_empty(), "one or more categorical partitions do not reconcile")

    group_counts = (
        continuous.group_by(["year", "stratification", "group"])
        .agg(pl.col("group_n").n_unique().alias("distinct_n"), pl.col("group_n").first().alias("group_n"))
        .join(cohort, on="year")
        .with_columns(
            pl.when(pl.col("group") == "All")
            .then(pl.col("singleton_us_resident_records"))
            .when(pl.col("group") == "PTB")
            .then(pl.col("ptb_cases"))
            .when(pl.col("group") == "Not PTB")
            .then(pl.col("ptb_eligible_records") - pl.col("ptb_cases"))
            .when(pl.col("group") == "LBW")
            .then(pl.col("lbw_cases"))
            .when(pl.col("group") == "Not LBW")
            .then(pl.col("lbw_eligible_records") - pl.col("lbw_cases"))
            .otherwise(None)
            .alias("expected_n")
        )
    )
    require(
        group_counts.filter((pl.col("distinct_n") != 1) | (pl.col("group_n") != pl.col("expected_n"))).is_empty(),
        "continuous group denominators do not reconcile",
    )

    missingness_check = missingness.join(
        cohort.select("year", "singleton_us_resident_records"), on="year"
    ).filter((pl.col("missing_n") < 0) | (pl.col("missing_n") > pl.col("singleton_us_resident_records")))
    require(missingness_check.is_empty(), "invalid missingness count")

    mismatch_columns = [
        "short_records",
        "birth_year_mismatch",
        "ptb_recode_mismatch",
        "birthweight_recode_mismatch",
    ]
    require(
        quality.select(pl.col(mismatch_columns)).sum_horizontal().sum() == 0,
        "quality-control mismatch is non-zero",
    )

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "release_label": label,
        "manifest_sha256": sha256(manifest_path),
        "checks": {
            "manifest_output_hashes_match": True,
            "expected_years_and_row_counts_match": True,
            "historical_2022_2023_values_reproduced_exactly": True,
            "categorical_partitions_reconcile_to_annual_controls": True,
            "continuous_group_denominators_reconcile": True,
            "missingness_counts_within_annual_denominators": True,
            "quality_control_mismatches_are_zero": True,
            "model_calibration_or_threshold_change_performed": False,
        },
        "rows": {
            "cohort_summary": cohort.height,
            "cohort_flow": flow.height,
            "quality_control": quality.height,
            "continuous_summary": continuous.height,
            "categorical_summary": categorical.height,
            "harmonised_missingness": missingness.height,
        },
    }
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(audit_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
