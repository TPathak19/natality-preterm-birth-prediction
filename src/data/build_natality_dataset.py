#!/usr/bin/env python3
"""Stream selected CDC natality fields and produce harmonised extracts or QA reports.

The reader supports ordinary ZIP deflate through Python. CDC 2023 and 2024 archives
use Deflate64 (ZIP method 9), which requires an external `7zz` or `7z` executable.
Raw archives are never modified or unpacked permanently.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = PROJECT_ROOT / "config" / "natality_variable_registry.csv"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "cdc_natality"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "data_validation"


@dataclass(frozen=True)
class FieldSpec:
    name: str
    start: int
    end: int
    role: str
    timing: str
    missing_codes: frozenset[str]

    @property
    def python_slice(self) -> slice:
        return slice(self.start - 1, self.end)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, action="append", choices=(2022, 2023, 2024), required=True)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--output-dir", type=Path, help="Write harmonised CSV.GZ extracts here")
    parser.add_argument("--validate-only", action="store_true", help="Do not write record-level extracts")
    parser.add_argument("--limit", type=int, help="Process at most this many records per year")
    parser.add_argument(
        "--blind-year",
        type=int,
        action="append",
        default=[2024],
        help="Suppress outcome counts in reports for this year (default: 2024)",
    )
    parser.add_argument("--allow-2024-outcomes", action="store_true", help="Explicitly unblind 2024 outcome summaries")
    args = parser.parse_args()
    if not args.validate_only and args.output_dir is None:
        parser.error("use --validate-only or provide --output-dir")
    return args


def read_registry(path: Path) -> list[FieldSpec]:
    fields: list[FieldSpec] = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            start = int(row["start"])
            end = int(row["end"])
            declared_length = int(row["length"])
            if end - start + 1 != declared_length:
                raise ValueError(f"invalid length for {row['field']}: {start}-{end}")
            missing = frozenset(code for code in row["missing_codes"].split("|") if code and code != "blank")
            fields.append(
                FieldSpec(
                    name=row["field"],
                    start=start,
                    end=end,
                    role=row["role"],
                    timing=row["timing"],
                    missing_codes=missing,
                )
            )
    names = [field.name for field in fields]
    if len(names) != len(set(names)):
        raise ValueError("registry contains duplicate field names")
    return fields


def find_archive(raw_dir: Path, year: int) -> Path:
    path = raw_dir / f"Nat{year}us.zip"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def archive_metadata(path: Path) -> tuple[str, int, int]:
    with zipfile.ZipFile(path) as archive:
        members = [item for item in archive.infolist() if not item.is_dir()]
        if len(members) != 1:
            raise ValueError(f"expected one data member in {path}, found {len(members)}")
        member = members[0]
        return member.filename, member.file_size, member.compress_type


@contextmanager
def archive_stream(path: Path) -> Iterator[BinaryIO]:
    member, _, method = archive_metadata(path)
    if method in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA}:
        with zipfile.ZipFile(path) as archive, archive.open(member) as stream:
            yield stream
        return

    extractor = shutil.which("7zz") or shutil.which("7z")
    if not extractor:
        raise RuntimeError(
            f"{path.name} uses ZIP compression method {method}. Install 7-Zip so `7zz` or `7z` "
            "is available; macOS unzip and bsdtar do not support CDC's Deflate64 archives."
        )
    process = subprocess.Popen(
        [extractor, "x", "-so", str(path), member],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    try:
        yield process.stdout
    finally:
        process.stdout.close()
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        return_code = process.wait()
        # A limited validation run intentionally closes stdout early. 7-Zip then
        # exits on SIGPIPE (-13 on POSIX, sometimes reported as 141 by a shell).
        if return_code not in {0, -13, 141}:
            detail = stderr.strip() or "no diagnostic output"
            raise RuntimeError(f"7-Zip failed for {path.name} (exit {return_code}): {detail}")


def clean_line(raw_line: bytes) -> bytes:
    return raw_line.rstrip(b"\r\n")


def decode_record(line: bytes, fields: list[FieldSpec]) -> dict[str, str]:
    return {
        field.name: line[field.python_slice].decode("ascii", errors="strict").strip()
        for field in fields
    }


def is_missing(value: str, field: FieldSpec) -> bool:
    return value == "" or value in field.missing_codes


def parse_int(value: str) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def derived_values(record: dict[str, str]) -> tuple[int | None, int | None]:
    gestation = parse_int(record["OEGest_Comb"])
    birthweight = parse_int(record["DBWT"])
    ptb = int(gestation < 37) if gestation is not None and 17 <= gestation <= 47 else None
    lbw = int(birthweight < 2500) if birthweight is not None and 227 <= birthweight <= 8165 else None
    return ptb, lbw


def process_year(
    year: int,
    fields: list[FieldSpec],
    raw_dir: Path,
    report_dir: Path,
    output_dir: Path | None,
    validate_only: bool,
    limit: int | None,
    blinded: bool,
) -> Path:
    archive_path = find_archive(raw_dir, year)
    member, uncompressed_bytes, compression_method = archive_metadata(archive_path)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"natality_{year}_validation.json"

    output_stream = None
    writer = None
    output_path = None
    output_fields = ["birth_year", *[field.name for field in fields], "ptb", "lbw"]
    if not validate_only:
        if blinded:
            raise ValueError(
                f"record-level output for blinded year {year} is disabled; freeze the analysis and use "
                "--allow-2024-outcomes before creating an extract"
            )
        assert output_dir is not None
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"natality_{year}_selected.csv.gz"
        output_stream = gzip.open(output_path, "wt", encoding="utf-8", newline="")
        writer = csv.DictWriter(output_stream, fieldnames=output_fields)
        writer.writeheader()

    field_by_name = {field.name: field for field in fields}
    missing_counts = Counter({field.name: 0 for field in fields})
    counts = Counter()
    line_lengths = Counter()
    try:
        with archive_stream(archive_path) as stream:
            for raw_line in stream:
                if limit is not None and counts["total_records"] >= limit:
                    break
                line = clean_line(raw_line)
                counts["total_records"] += 1
                line_lengths[len(line)] += 1
                if len(line) < max(field.end for field in fields):
                    counts["short_records"] += 1
                    continue

                record = decode_record(line, fields)
                for field in fields:
                    if is_missing(record[field.name], field):
                        missing_counts[field.name] += 1

                resident = record["RESTATUS"] in {"1", "2", "3"}
                singleton = record["DPLURAL"] == "1"
                if resident:
                    counts["us_resident_records"] += 1
                if resident and singleton:
                    counts["singleton_us_resident_records"] += 1

                ptb, lbw = derived_values(record)
                if resident and singleton and ptb is not None:
                    counts["ptb_eligible_records"] += 1
                    counts["ptb_cases"] += ptb
                if resident and singleton and lbw is not None:
                    counts["lbw_eligible_records"] += 1
                    counts["lbw_cases"] += lbw
                if resident and singleton and ptb is not None and lbw is not None:
                    counts["both_outcomes_valid"] += 1

                if writer is not None and resident and singleton:
                    writer.writerow({"birth_year": year, **record, "ptb": ptb, "lbw": lbw})
                    counts["written_records"] += 1
    finally:
        if output_stream is not None:
            output_stream.close()

    outcome_summary: dict[str, object]
    if blinded:
        outcome_summary = {"status": "BLINDED", "message": "Outcome counts suppressed by protocol."}
    else:
        ptb_denominator = counts["ptb_eligible_records"]
        lbw_denominator = counts["lbw_eligible_records"]
        outcome_summary = {
            "status": "AVAILABLE",
            "ptb_eligible_records": ptb_denominator,
            "ptb_cases": counts["ptb_cases"],
            "ptb_prevalence": counts["ptb_cases"] / ptb_denominator if ptb_denominator else None,
            "lbw_eligible_records": lbw_denominator,
            "lbw_cases": counts["lbw_cases"],
            "lbw_prevalence": counts["lbw_cases"] / lbw_denominator if lbw_denominator else None,
        }

    total = counts["total_records"]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "year": year,
        "source_archive": str(archive_path.relative_to(PROJECT_ROOT)),
        "archive_member": member,
        "archive_compression_method": compression_method,
        "uncompressed_bytes": uncompressed_bytes,
        "record_limit": limit,
        "counts": {
            "total_records": total,
            "short_records": counts["short_records"],
            "us_resident_records": counts["us_resident_records"],
            "singleton_us_resident_records": counts["singleton_us_resident_records"],
            "both_outcomes_valid": counts["both_outcomes_valid"],
            "written_records": counts["written_records"],
        },
        "line_length_frequencies": dict(sorted(line_lengths.items())),
        "outcomes": outcome_summary,
        "missingness_all_records": {
            name: {
                "count": missing_counts[name],
                "proportion": missing_counts[name] / total if total else None,
            }
            for name in sorted(field_by_name)
        },
        "record_level_output": str(output_path.relative_to(PROJECT_ROOT)) if output_path else None,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report_path


def main() -> int:
    args = parse_args()
    for attribute in ("registry", "raw_dir", "report_dir", "output_dir"):
        path = getattr(args, attribute)
        if path is not None and not path.is_absolute():
            setattr(args, attribute, PROJECT_ROOT / path)
    fields = read_registry(args.registry)
    blind_years = set(args.blind_year)
    if args.allow_2024_outcomes:
        blind_years.discard(2024)

    for year in sorted(set(args.year)):
        report = process_year(
            year=year,
            fields=fields,
            raw_dir=args.raw_dir,
            report_dir=args.report_dir,
            output_dir=args.output_dir,
            validate_only=args.validate_only,
            limit=args.limit,
            blinded=year in blind_years,
        )
        print(report)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError, zipfile.BadZipFile) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)

