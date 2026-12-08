#!/usr/bin/env python3
"""Create typed, harmonised Parquet extracts for the development years.

The script reads the CDC fixed-width records directly from their ZIP archives,
retains singleton US-resident births, decodes documented special values, writes
Parquet in bounded-memory batches, and produces a QA report for each year.
The locked 2024 year is rejected by default.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from src.data.build_natality_dataset import (
    DEFAULT_RAW_DIR,
    DEFAULT_REGISTRY,
    PROJECT_ROOT,
    archive_metadata,
    archive_stream,
    clean_line,
    decode_record,
    find_archive,
    parse_int,
    read_registry,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "interim" / "natality_harmonised"
DEFAULT_QA_DIR = PROJECT_ROOT / "reports" / "harmonisation"

AGE_GROUP = {
    "1": "Under 15",
    "2": "15-19",
    "3": "20-24",
    "4": "25-29",
    "5": "30-34",
    "6": "35-39",
    "7": "40-44",
    "8": "45-49",
    "9": "50-54",
}
RACE6 = {
    "1": "White",
    "2": "Black",
    "3": "American Indian or Alaska Native",
    "4": "Asian",
    "5": "Native Hawaiian or Other Pacific Islander",
    "6": "More than one race",
}
HISPANIC = {
    "0": "Non-Hispanic",
    "1": "Mexican",
    "2": "Puerto Rican",
    "3": "Cuban",
    "4": "Central or South American",
    "5": "Other Hispanic origin",
}
RACE_ETHNICITY = {
    "1": "Non-Hispanic White",
    "2": "Non-Hispanic Black",
    "3": "Non-Hispanic AIAN",
    "4": "Non-Hispanic Asian",
    "5": "Non-Hispanic NHOPI",
    "6": "Non-Hispanic more than one race",
    "7": "Hispanic",
}
MARITAL_STATUS = {"1": "Married", "2": "Unmarried", "3": "Unmarried - separate status"}
EDUCATION = {
    "1": "8th grade or less",
    "2": "9th-12th grade, no diploma",
    "3": "High school or GED",
    "4": "Some college, no degree",
    "5": "Associate degree",
    "6": "Bachelor's degree",
    "7": "Master's degree",
    "8": "Doctorate or professional degree",
}
BMI_GROUP = {
    "1": "Underweight",
    "2": "Normal",
    "3": "Overweight",
    "4": "Obesity I",
    "5": "Obesity II",
    "6": "Obesity III",
}
FETAL_PRESENTATION = {"1": "Cephalic", "2": "Breech", "3": "Other"}
DELIVERY_METHOD = {
    "1": "Vaginal - no previous caesarean",
    "2": "Vaginal after previous caesarean",
    "3": "Primary caesarean",
    "4": "Repeat caesarean",
    "5": "Vaginal - previous caesarean unknown",
    "6": "Caesarean - previous caesarean unknown",
}
PAYMENT_SOURCE = {"1": "Medicaid", "2": "Private insurance", "3": "Self-pay", "4": "Other"}


SCHEMA = pa.schema(
    [
        ("source_row_number", pa.int64()),
        ("birth_year", pa.int16()),
        ("birth_month", pa.int8()),
        ("maternal_age", pa.int8()),
        ("maternal_age_group", pa.string()),
        ("resident_status", pa.int8()),
        ("maternal_race", pa.string()),
        ("maternal_hispanic_origin", pa.string()),
        ("maternal_race_ethnicity", pa.string()),
        ("marital_status", pa.string()),
        ("maternal_education", pa.string()),
        ("education_reporting", pa.bool_()),
        ("live_birth_order", pa.int8()),
        ("total_birth_order", pa.int8()),
        ("interpregnancy_interval_code", pa.string()),
        ("interpregnancy_interval_months", pa.int16()),
        ("interpregnancy_interval_status", pa.string()),
        ("prenatal_care_start_month", pa.int8()),
        ("prenatal_visits", pa.int8()),
        ("wic", pa.bool_()),
        ("wic_reporting", pa.bool_()),
        ("smoked_during_pregnancy", pa.bool_()),
        ("tobacco_reporting", pa.bool_()),
        ("prepregnancy_bmi", pa.float32()),
        ("bmi_group", pa.string()),
        ("bmi_reporting", pa.bool_()),
        ("gestational_weight_gain_lb", pa.int8()),
        ("weight_gain_capped", pa.bool_()),
        ("weight_gain_reporting", pa.bool_()),
        ("prepregnancy_diabetes", pa.bool_()),
        ("gestational_diabetes", pa.bool_()),
        ("prepregnancy_hypertension", pa.bool_()),
        ("gestational_hypertension", pa.bool_()),
        ("previous_preterm_birth", pa.bool_()),
        ("prepregnancy_diabetes_reporting", pa.bool_()),
        ("gestational_diabetes_reporting", pa.bool_()),
        ("prepregnancy_hypertension_reporting", pa.bool_()),
        ("gestational_hypertension_reporting", pa.bool_()),
        ("previous_preterm_birth_reporting", pa.bool_()),
        ("induction_of_labor", pa.bool_()),
        ("induction_reporting", pa.bool_()),
        ("fetal_presentation", pa.string()),
        ("fetal_presentation_reporting", pa.bool_()),
        ("delivery_method", pa.string()),
        ("delivery_method_reporting", pa.bool_()),
        ("payment_source", pa.string()),
        ("payment_reporting", pa.bool_()),
        ("infant_sex", pa.string()),
        ("gestational_age_weeks", pa.int8()),
        ("ptb", pa.bool_()),
        ("birthweight_g", pa.int16()),
        ("lbw", pa.bool_()),
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, action="append", choices=(2022, 2023, 2024), required=True)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--qa-dir", type=Path, default=DEFAULT_QA_DIR)
    parser.add_argument("--batch-size", type=int, default=100_000)
    parser.add_argument("--limit", type=int, help="Development-only record limit")
    parser.add_argument("--allow-2024", action="store_true", help="Allow the locked final-test year")
    return parser.parse_args()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def as_int(value: str, minimum: int, maximum: int) -> int | None:
    parsed = parse_int(value)
    return parsed if parsed is not None and minimum <= parsed <= maximum else None


def as_float(value: str, minimum: float, maximum: float) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if minimum <= parsed <= maximum else None


def yes_no(value: str) -> bool | None:
    return True if value == "Y" else False if value == "N" else None


def reporting_flag(value: str) -> bool | None:
    return True if value == "1" else False if value == "0" else None


def mapped(value: str, mapping: dict[str, str]) -> str | None:
    return mapping.get(value)


def interpregnancy(value: str) -> tuple[int | None, str]:
    parsed = parse_int(value)
    if parsed is not None and 4 <= parsed <= 300:
        return parsed, "Previous pregnancy"
    if value == "888":
        return None, "No previous pregnancy"
    if value in {"000", "001", "002", "003"}:
        return None, "Plural delivery / 0-3 months"
    return None, "Unknown or not stated"


def expected_birthweight_recode(weight: int | None) -> str | None:
    if weight is None:
        return None
    bounds = (499, 999, 1499, 1999, 2499, 2999, 3499, 3999, 4499, 4999, 8165)
    for index, upper in enumerate(bounds, start=1):
        if weight <= upper:
            return f"{index:02d}"
    return None


def transform_record(raw: dict[str, str], row_number: int, expected_year: int) -> dict[str, Any]:
    interval_months, interval_status = interpregnancy(raw["ILP_R"])
    gestation = as_int(raw["OEGest_Comb"], 17, 47)
    birthweight = as_int(raw["DBWT"], 227, 8165)
    weight_gain = as_int(raw["WTGAIN"], 0, 98)
    return {
        "source_row_number": row_number,
        "birth_year": as_int(raw["DOB_YY"], expected_year, expected_year),
        "birth_month": as_int(raw["DOB_MM"], 1, 12),
        "maternal_age": as_int(raw["MAGER"], 10, 50),
        "maternal_age_group": mapped(raw["MAGER9"], AGE_GROUP),
        "resident_status": as_int(raw["RESTATUS"], 1, 3),
        "maternal_race": mapped(raw["MRACE6"], RACE6),
        "maternal_hispanic_origin": mapped(raw["MHISP_R"], HISPANIC),
        "maternal_race_ethnicity": mapped(raw["MRACEHISP"], RACE_ETHNICITY),
        "marital_status": mapped(raw["DMAR"], MARITAL_STATUS),
        "maternal_education": mapped(raw["MEDUC"], EDUCATION),
        "education_reporting": reporting_flag(raw["F_MEDUC"]),
        "live_birth_order": as_int(raw["LBO_REC"], 1, 8),
        "total_birth_order": as_int(raw["TBO_REC"], 1, 8),
        "interpregnancy_interval_code": raw["ILP_R"] or None,
        "interpregnancy_interval_months": interval_months,
        "interpregnancy_interval_status": interval_status,
        "prenatal_care_start_month": as_int(raw["PRECARE"], 0, 10),
        "prenatal_visits": as_int(raw["PREVIS"], 0, 98),
        "wic": yes_no(raw["WIC"]),
        "wic_reporting": reporting_flag(raw["F_WIC"]),
        "smoked_during_pregnancy": yes_no(raw["CIG_REC"]),
        "tobacco_reporting": reporting_flag(raw["F_TOBACO"]),
        "prepregnancy_bmi": as_float(raw["BMI"], 13.0, 69.9),
        "bmi_group": mapped(raw["BMI_R"], BMI_GROUP),
        "bmi_reporting": reporting_flag(raw["F_M_HT"]),
        "gestational_weight_gain_lb": weight_gain,
        "weight_gain_capped": weight_gain == 98 if weight_gain is not None else None,
        "weight_gain_reporting": reporting_flag(raw["F_WTGAIN"]),
        "prepregnancy_diabetes": yes_no(raw["RF_PDIAB"]),
        "gestational_diabetes": yes_no(raw["RF_GDIAB"]),
        "prepregnancy_hypertension": yes_no(raw["RF_PHYPE"]),
        "gestational_hypertension": yes_no(raw["RF_GHYPE"]),
        "previous_preterm_birth": yes_no(raw["RF_PPTERM"]),
        "prepregnancy_diabetes_reporting": reporting_flag(raw["F_RF_PDIAB"]),
        "gestational_diabetes_reporting": reporting_flag(raw["F_RF_GDIAB"]),
        "prepregnancy_hypertension_reporting": reporting_flag(raw["F_RF_PHYPER"]),
        "gestational_hypertension_reporting": reporting_flag(raw["F_RF_GHYPER"]),
        "previous_preterm_birth_reporting": reporting_flag(raw["F_RF_PPB"]),
        "induction_of_labor": yes_no(raw["LD_INDL"]),
        "induction_reporting": reporting_flag(raw["F_LD_INDL"]),
        "fetal_presentation": mapped(raw["ME_PRES"], FETAL_PRESENTATION),
        "fetal_presentation_reporting": reporting_flag(raw["F_ME_PRES"]),
        "delivery_method": mapped(raw["RDMETH_REC"], DELIVERY_METHOD),
        "delivery_method_reporting": reporting_flag(raw["F_DMETH_REC"]),
        "payment_source": mapped(raw["PAY_REC"], PAYMENT_SOURCE),
        "payment_reporting": reporting_flag(raw["F_PAY_REC"]),
        "infant_sex": raw["SEX"] if raw["SEX"] in {"M", "F"} else None,
        "gestational_age_weeks": gestation,
        "ptb": gestation < 37 if gestation is not None else None,
        "birthweight_g": birthweight,
        "lbw": birthweight < 2500 if birthweight is not None else None,
    }


def flush_batch(columns: dict[str, list[Any]], writer: pq.ParquetWriter) -> int:
    if not columns[SCHEMA.names[0]]:
        return 0
    batch = pa.RecordBatch.from_pydict(columns, schema=SCHEMA)
    writer.write_batch(batch)
    rows = batch.num_rows
    for values in columns.values():
        values.clear()
    return rows


def harmonise_year(
    year: int,
    raw_dir: Path,
    registry_path: Path,
    output_dir: Path,
    qa_dir: Path,
    batch_size: int,
    limit: int | None,
) -> tuple[Path, Path]:
    fields = read_registry(registry_path)
    archive_path = find_archive(raw_dir, year)
    member, uncompressed_bytes, compression_method = archive_metadata(archive_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"natality_{year}_harmonised.parquet"
    temporary_path = output_path.with_suffix(".parquet.tmp")
    qa_path = qa_dir / f"natality_{year}_harmonisation.json"

    metadata = {
        b"source_archive": str(archive_path.relative_to(PROJECT_ROOT)).encode(),
        b"source_member": member.encode(),
        b"source_sha256": file_sha256(archive_path).encode(),
        b"registry_sha256": file_sha256(registry_path).encode(),
        b"created_at_utc": datetime.now(timezone.utc).isoformat().encode(),
        b"cohort": b"US-resident singleton births",
    }
    schema = SCHEMA.with_metadata(metadata)
    columns: dict[str, list[Any]] = {name: [] for name in schema.names}
    counts = Counter()
    line_lengths = Counter()

    with pq.ParquetWriter(temporary_path, schema, compression="zstd", use_dictionary=True) as writer:
        with archive_stream(archive_path) as stream:
            for row_number, raw_line in enumerate(stream, start=1):
                if limit is not None and counts["total_records"] >= limit:
                    break
                line = clean_line(raw_line)
                counts["total_records"] += 1
                line_lengths[len(line)] += 1
                if len(line) < 510:
                    counts["short_records"] += 1
                    continue
                raw = decode_record(line, fields)
                if raw["DOB_YY"] != str(year):
                    counts["birth_year_mismatch"] += 1
                if raw["RESTATUS"] not in {"1", "2", "3"}:
                    counts["excluded_non_us_resident"] += 1
                    continue
                counts["us_resident_records"] += 1
                if raw["DPLURAL"] != "1":
                    counts["excluded_multiple_birth"] += 1
                    continue
                counts["singleton_us_resident_records"] += 1

                transformed = transform_record(raw, row_number, year)
                gestation = transformed["gestational_age_weeks"]
                birthweight = transformed["birthweight_g"]
                if gestation is not None:
                    counts["ptb_eligible_records"] += 1
                    counts["ptb_cases"] += int(bool(transformed["ptb"]))
                    expected_ptb_recode = "1" if gestation < 37 else "2"
                    if raw["OEGest_R3"] != expected_ptb_recode:
                        counts["ptb_recode_mismatch"] += 1
                if birthweight is not None:
                    counts["lbw_eligible_records"] += 1
                    counts["lbw_cases"] += int(bool(transformed["lbw"]))
                    if raw["BWTR12"] != expected_birthweight_recode(birthweight):
                        counts["birthweight_recode_mismatch"] += 1
                if gestation is not None and birthweight is not None:
                    counts["both_outcomes_valid"] += 1

                for name in schema.names:
                    columns[name].append(transformed[name])
                if len(columns[schema.names[0]]) >= batch_size:
                    counts["written_records"] += flush_batch(columns, writer)
        counts["written_records"] += flush_batch(columns, writer)

    if counts["short_records"] or counts["birth_year_mismatch"]:
        temporary_path.unlink(missing_ok=True)
        raise ValueError(f"structural QA failed for {year}: {dict(counts)}")
    if counts["written_records"] != counts["singleton_us_resident_records"]:
        temporary_path.unlink(missing_ok=True)
        raise ValueError(f"row reconciliation failed for {year}: {dict(counts)}")
    temporary_path.replace(output_path)

    ptb_denominator = counts["ptb_eligible_records"]
    lbw_denominator = counts["lbw_eligible_records"]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "year": year,
        "source_archive": str(archive_path.relative_to(PROJECT_ROOT)),
        "archive_member": member,
        "archive_compression_method": compression_method,
        "uncompressed_bytes": uncompressed_bytes,
        "record_limit": limit,
        "output": str(output_path.relative_to(PROJECT_ROOT)),
        "output_bytes": output_path.stat().st_size,
        "line_length_frequencies": dict(sorted(line_lengths.items())),
        "counts": dict(counts),
        "ptb_prevalence": counts["ptb_cases"] / ptb_denominator if ptb_denominator else None,
        "lbw_prevalence": counts["lbw_cases"] / lbw_denominator if lbw_denominator else None,
        "schema": {field.name: str(field.type) for field in schema},
        "source_sha256": metadata[b"source_sha256"].decode(),
        "registry_sha256": metadata[b"registry_sha256"].decode(),
    }
    qa_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return output_path, qa_path


def main() -> int:
    args = parse_args()
    raw_dir = project_path(args.raw_dir)
    registry = project_path(args.registry)
    output_dir = project_path(args.output_dir)
    qa_dir = project_path(args.qa_dir)
    years = sorted(set(args.year))
    if 2024 in years and not args.allow_2024:
        raise SystemExit("ERROR: 2024 is locked; omit it until the formal analysis freeze")
    for year in years:
        output, report = harmonise_year(
            year,
            raw_dir=raw_dir,
            registry_path=registry,
            output_dir=output_dir,
            qa_dir=qa_dir,
            batch_size=args.batch_size,
            limit=args.limit,
        )
        print(output)
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

