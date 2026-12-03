#!/usr/bin/env python3
"""Generate cohort-flow, missingness and descriptive tables from harmonised data."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "interim" / "natality_harmonised"
DEFAULT_QA_DIR = PROJECT_ROOT / "reports" / "harmonisation"
DEFAULT_TABLE_DIR = PROJECT_ROOT / "reports" / "tables"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "descriptive" / "README.md"

CONTINUOUS_VARIABLES = [
    "maternal_age",
    "prepregnancy_bmi",
    "interpregnancy_interval_months",
    "prenatal_care_start_month",
    "prenatal_visits",
    "gestational_weight_gain_lb",
    "gestational_age_weeks",
    "birthweight_g",
]

CATEGORICAL_VARIABLES = [
    "maternal_age_group",
    "maternal_race_ethnicity",
    "maternal_education",
    "marital_status",
    "bmi_group",
    "interpregnancy_interval_status",
    "wic",
    "smoked_during_pregnancy",
    "prepregnancy_diabetes",
    "gestational_diabetes",
    "prepregnancy_hypertension",
    "gestational_hypertension",
    "previous_preterm_birth",
    "payment_source",
    "infant_sex",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, action="append", choices=(2022, 2023, 2024), required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--qa-dir", type=Path, default=DEFAULT_QA_DIR)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output-label", help="Filename suffix; defaults to the inclusive year span")
    return parser.parse_args()


def absolute(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_qa(qa_dir: Path, year: int) -> dict[str, Any]:
    return json.loads((qa_dir / f"natality_{year}_harmonisation.json").read_text(encoding="utf-8"))


def cohort_flow_rows(qa: dict[str, Any]) -> list[dict[str, Any]]:
    year = qa["year"]
    counts = qa["counts"]
    all_records = counts["total_records"]
    residents = counts["us_resident_records"]
    singletons = counts["singleton_us_resident_records"]
    rows: list[dict[str, Any]] = []
    for outcome, eligible_key in (("PTB", "ptb_eligible_records"), ("LBW", "lbw_eligible_records")):
        stages = [
            ("All archive records", all_records),
            ("US-resident records", residents),
            ("Singleton US-resident records", singletons),
            (f"Valid {outcome} outcome", counts[eligible_key]),
        ]
        previous = None
        for order, (stage, count) in enumerate(stages, start=1):
            rows.append(
                {
                    "year": year,
                    "outcome": outcome,
                    "stage_order": order,
                    "stage": stage,
                    "included_n": count,
                    "excluded_from_previous_n": None if previous is None else previous - count,
                    "retained_from_all_percent": 100 * count / all_records,
                }
            )
            previous = count
    return rows


def cohort_summary_row(qa: dict[str, Any]) -> dict[str, Any]:
    counts = qa["counts"]
    return {
        "year": qa["year"],
        "all_archive_records": counts["total_records"],
        "us_resident_records": counts["us_resident_records"],
        "singleton_us_resident_records": counts["singleton_us_resident_records"],
        "ptb_eligible_records": counts["ptb_eligible_records"],
        "ptb_cases": counts["ptb_cases"],
        "ptb_prevalence": qa["ptb_prevalence"],
        "lbw_eligible_records": counts["lbw_eligible_records"],
        "lbw_cases": counts["lbw_cases"],
        "lbw_prevalence": qa["lbw_prevalence"],
        "both_outcomes_valid": counts["both_outcomes_valid"],
        "excluded_non_us_resident": counts["excluded_non_us_resident"],
        "excluded_multiple_birth": counts["excluded_multiple_birth"],
    }


def quality_control_row(qa: dict[str, Any]) -> dict[str, Any]:
    counts = qa["counts"]
    return {
        "year": qa["year"],
        "written_records": counts["written_records"],
        "short_records": counts.get("short_records", 0),
        "birth_year_mismatch": counts.get("birth_year_mismatch", 0),
        "ptb_recode_mismatch": counts.get("ptb_recode_mismatch", 0),
        "birthweight_recode_mismatch": counts.get("birthweight_recode_mismatch", 0),
        "source_sha256": qa["source_sha256"],
        "registry_sha256": qa["registry_sha256"],
    }


def aggregate_continuous(
    lazy: pl.LazyFrame,
    year: int,
    stratification: str,
    group: str,
    condition: pl.Expr,
) -> list[dict[str, Any]]:
    filtered = lazy.filter(condition)
    expressions: list[pl.Expr] = [pl.len().alias("group_n")]
    for variable in CONTINUOUS_VARIABLES:
        column = pl.col(variable)
        expressions.extend(
            [
                column.count().alias(f"{variable}__n"),
                column.null_count().alias(f"{variable}__missing"),
                column.mean().alias(f"{variable}__mean"),
                column.std().alias(f"{variable}__sd"),
                column.median().alias(f"{variable}__median"),
                column.quantile(0.25).alias(f"{variable}__q1"),
                column.quantile(0.75).alias(f"{variable}__q3"),
                column.min().alias(f"{variable}__min"),
                column.max().alias(f"{variable}__max"),
            ]
        )
    result = filtered.select(expressions).collect().row(0, named=True)
    rows: list[dict[str, Any]] = []
    for variable in CONTINUOUS_VARIABLES:
        rows.append(
            {
                "year": year,
                "stratification": stratification,
                "group": group,
                "group_n": result["group_n"],
                "variable": variable,
                "nonmissing_n": result[f"{variable}__n"],
                "missing_n": result[f"{variable}__missing"],
                "mean": result[f"{variable}__mean"],
                "sd": result[f"{variable}__sd"],
                "median": result[f"{variable}__median"],
                "q1": result[f"{variable}__q1"],
                "q3": result[f"{variable}__q3"],
                "minimum": result[f"{variable}__min"],
                "maximum": result[f"{variable}__max"],
            }
        )
    return rows


def categorical_rows(lazy: pl.LazyFrame, year: int, variable: str, total_rows: int) -> list[dict[str, Any]]:
    grouped = (
        lazy.with_columns(pl.col(variable).cast(pl.String).fill_null("<Missing>").alias("level"))
        .group_by("level")
        .agg(
            pl.len().alias("n"),
            pl.col("ptb").count().alias("ptb_eligible_n"),
            pl.col("ptb").cast(pl.Int64).sum().alias("ptb_cases"),
            pl.col("lbw").count().alias("lbw_eligible_n"),
            pl.col("lbw").cast(pl.Int64).sum().alias("lbw_cases"),
        )
        .sort("level")
        .collect()
    )
    rows: list[dict[str, Any]] = []
    for row in grouped.iter_rows(named=True):
        eligible = row["ptb_eligible_n"]
        cases = row["ptb_cases"] or 0
        lbw_eligible = row["lbw_eligible_n"]
        lbw_cases = row["lbw_cases"] or 0
        rows.append(
            {
                "year": year,
                "variable": variable,
                "level": row["level"],
                "n": row["n"],
                "percent": 100 * row["n"] / total_rows,
                "ptb_eligible_n": eligible,
                "ptb_cases": cases,
                "ptb_prevalence_percent": 100 * cases / eligible if eligible else None,
                "lbw_eligible_n": lbw_eligible,
                "lbw_cases": lbw_cases,
                "lbw_prevalence_percent": 100 * lbw_cases / lbw_eligible if lbw_eligible else None,
            }
        )
    return rows


def missingness_rows(lazy: pl.LazyFrame, year: int, total_rows: int) -> list[dict[str, Any]]:
    schema = lazy.collect_schema()
    expressions = [pl.col(name).null_count().alias(name) for name in schema.names()]
    counts = lazy.select(expressions).collect().row(0, named=True)
    return [
        {
            "year": year,
            "variable": name,
            "missing_n": counts[name],
            "missing_percent": 100 * counts[name] / total_rows,
        }
        for name in schema.names()
    ]


def fmt_int(value: int) -> str:
    return f"{value:,}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def render_report(qas: list[dict[str, Any]], report_path: Path, output_label: str) -> None:
    years = [qa["year"] for qa in qas]
    year_text = ", ".join(str(year) for year in years)
    lines = [
        "# Harmonised cohort and descriptive-analysis report",
        "",
        "## Status",
        "",
        f"The CDC natality files for {year_text} were harmonised into typed Parquet datasets. The 2024 outcomes were included only after the locked temporal evaluation had completed. These tables are post-evaluation descriptive reporting outputs; they did not influence model development, calibration or thresholds.",
        "",
        "## Cohort summary",
        "",
        "| Year | All records | US residents | Singleton residents | PTB eligible | PTB cases | PTB prevalence | LBW eligible | LBW cases | LBW prevalence |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for qa in qas:
        c = qa["counts"]
        lines.append(
            f"| {qa['year']} | {fmt_int(c['total_records'])} | {fmt_int(c['us_resident_records'])} | "
            f"{fmt_int(c['singleton_us_resident_records'])} | {fmt_int(c['ptb_eligible_records'])} | "
            f"{fmt_int(c['ptb_cases'])} | {qa['ptb_prevalence']:.2%} | {fmt_int(c['lbw_eligible_records'])} | "
            f"{fmt_int(c['lbw_cases'])} | {qa['lbw_prevalence']:.2%} |"
        )
    lines.extend(
        [
            "",
            "## Quality-control checks",
            "",
            "| Year | Written rows | Short records | Birth-year mismatches | PTB recode mismatches | Birthweight recode mismatches |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for qa in qas:
        c = qa["counts"]
        lines.append(
            f"| {qa['year']} | {fmt_int(c['written_records'])} | {c.get('short_records', 0)} | "
            f"{c.get('birth_year_mismatch', 0)} | {c.get('ptb_recode_mismatch', 0)} | "
            f"{c.get('birthweight_recode_mismatch', 0)} |"
        )
    lines.extend(
        [
            "",
            "No structural or outcome-recode mismatch is acceptable. The aggregate tables were reconciled against the annual harmonisation reports.",
            "",
            "## Generated tables",
            "",
            f"- `cohort_summary_{output_label}.csv`",
            f"- `cohort_flow_{output_label}.csv`",
            f"- `quality_control_{output_label}.csv`",
            f"- `continuous_summary_{output_label}.csv`",
            f"- `categorical_summary_{output_label}.csv`",
            f"- `harmonised_missingness_{output_label}.csv`",
            f"- `descriptive_manifest_{output_label}.json`",
            "",
            "## Interpretation boundary",
            "",
            "These are descriptive data-quality results, not model-performance results. Associations and group differences must not be interpreted causally. The retrospective variables in the harmonised files remain excluded from the primary prenatal model through the variable registry.",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    years = sorted(set(args.year))
    data_dir = absolute(args.data_dir)
    qa_dir = absolute(args.qa_dir)
    table_dir = absolute(args.table_dir)
    report_path = absolute(args.report)
    if len(years) > 1 and years != list(range(years[0], years[-1] + 1)):
        raise ValueError("years must form a contiguous span for a combined descriptive release")
    output_label = args.output_label or (str(years[0]) if len(years) == 1 else f"{years[0]}_{years[-1]}")
    table_dir.mkdir(parents=True, exist_ok=True)

    qas: list[dict[str, Any]] = []
    cohort_summary: list[dict[str, Any]] = []
    cohort_rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    continuous_rows: list[dict[str, Any]] = []
    categorical_output: list[dict[str, Any]] = []
    missing_output: list[dict[str, Any]] = []

    for year in years:
        qa = load_qa(qa_dir, year)
        qas.append(qa)
        cohort_summary.append(cohort_summary_row(qa))
        cohort_rows.extend(cohort_flow_rows(qa))
        quality_rows.append(quality_control_row(qa))
        path = data_dir / f"natality_{year}_harmonised.parquet"
        lazy = pl.scan_parquet(path)
        structural = (
            lazy.select(
                pl.len().alias("total_rows"),
                pl.col("ptb").count().alias("ptb_eligible"),
                pl.col("ptb").cast(pl.Int64).sum().alias("ptb_cases"),
                pl.col("lbw").count().alias("lbw_eligible"),
                pl.col("lbw").cast(pl.Int64).sum().alias("lbw_cases"),
                pl.col("birth_year").min().alias("minimum_year"),
                pl.col("birth_year").max().alias("maximum_year"),
            )
            .collect()
            .row(0, named=True)
        )
        total_rows = structural["total_rows"]
        expected = qa["counts"]
        checks = {
            "written_records": total_rows,
            "ptb_eligible_records": structural["ptb_eligible"],
            "ptb_cases": structural["ptb_cases"],
            "lbw_eligible_records": structural["lbw_eligible"],
            "lbw_cases": structural["lbw_cases"],
        }
        for key, actual in checks.items():
            if actual != expected[key]:
                raise ValueError(f"{year} {key} mismatch: parquet={actual}, harmonisation={expected[key]}")
        if structural["minimum_year"] != year or structural["maximum_year"] != year:
            raise ValueError(f"{year} birth-year contract failed")

        continuous_rows.extend(aggregate_continuous(lazy, year, "All singleton births", "All", pl.lit(True)))
        continuous_rows.extend(aggregate_continuous(lazy, year, "PTB status", "PTB", pl.col("ptb") == True))  # noqa: E712
        continuous_rows.extend(aggregate_continuous(lazy, year, "PTB status", "Not PTB", pl.col("ptb") == False))  # noqa: E712
        continuous_rows.extend(aggregate_continuous(lazy, year, "LBW status", "LBW", pl.col("lbw") == True))  # noqa: E712
        continuous_rows.extend(aggregate_continuous(lazy, year, "LBW status", "Not LBW", pl.col("lbw") == False))  # noqa: E712
        for variable in CATEGORICAL_VARIABLES:
            categorical_output.extend(categorical_rows(lazy, year, variable, total_rows))
        missing_output.extend(missingness_rows(lazy, year, total_rows))

    output_paths = {
        "cohort_summary": table_dir / f"cohort_summary_{output_label}.csv",
        "cohort_flow": table_dir / f"cohort_flow_{output_label}.csv",
        "quality_control": table_dir / f"quality_control_{output_label}.csv",
        "continuous_summary": table_dir / f"continuous_summary_{output_label}.csv",
        "categorical_summary": table_dir / f"categorical_summary_{output_label}.csv",
        "harmonised_missingness": table_dir / f"harmonised_missingness_{output_label}.csv",
    }
    if any(path.exists() for path in output_paths.values()):
        existing = [str(path) for path in output_paths.values() if path.exists()]
        raise FileExistsError(f"refusing to overwrite descriptive release: {existing}")

    pl.DataFrame(cohort_summary, infer_schema_length=None).write_csv(output_paths["cohort_summary"])
    pl.DataFrame(cohort_rows, infer_schema_length=None).write_csv(output_paths["cohort_flow"])
    pl.DataFrame(quality_rows, infer_schema_length=None).write_csv(output_paths["quality_control"])
    pl.DataFrame(continuous_rows, infer_schema_length=None).write_csv(output_paths["continuous_summary"])
    pl.DataFrame(categorical_output, infer_schema_length=None).write_csv(output_paths["categorical_summary"])
    pl.DataFrame(missing_output, infer_schema_length=None).write_csv(output_paths["harmonised_missingness"])
    render_report(qas, report_path, output_label)

    manifest_path = table_dir / f"descriptive_manifest_{output_label}.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite descriptive manifest: {manifest_path}")
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "years": years,
        "status": "PASS",
        "post_locked_evaluation_reporting_only": 2024 in years,
        "model_or_threshold_change_performed": False,
        "source_harmonisation_reports": {
            str(year): {
                "path": str((qa_dir / f"natality_{year}_harmonisation.json").relative_to(PROJECT_ROOT)),
                "sha256": sha256(qa_dir / f"natality_{year}_harmonisation.json"),
            }
            for year in years
        },
        "outputs": {
            name: {"path": str(path.relative_to(PROJECT_ROOT)), "sha256": sha256(path)}
            for name, path in output_paths.items()
        },
        "reconciliation": {
            "parquet_counts_equal_harmonisation_reports": True,
            "birth_year_contract_passed": True,
            "historical_2022_2023_tables_preserved": True,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(report_path)
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

