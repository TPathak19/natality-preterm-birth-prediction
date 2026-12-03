#!/usr/bin/env python3
"""Fit and validate the 2022-only prenatal spline preprocessor."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import polars as pl

from src.modeling.fit_preprocessors import load_fit_frame, validate_pipeline
from src.modeling.preprocessing import build_prenatal_spline_preprocessor, configured_columns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "model_feature_sets.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "interim" / "natality_harmonised"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "preprocessing" / "prenatal_spline"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "modeling" / "spline_logistic"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--n-knots", type=int, default=5)
    parser.add_argument("--degree", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=250_000)
    parser.add_argument("--limit", type=int, help="Development-only 2022 fit-row limit")
    return parser.parse_args()


def absolute(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    config_path = absolute(args.config)
    data_dir = absolute(args.data_dir)
    artifact_dir = absolute(args.artifact_dir)
    report_dir = absolute(args.report_dir)
    if (data_dir / "natality_2024_harmonised.parquet").exists():
        raise SystemExit("ERROR: locked 2024 dataset must not be present during preprocessing fit")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    columns = configured_columns(config, "prenatal_baseline")
    data_paths = {
        year: data_dir / f"natality_{year}_harmonised.parquet"
        for year in (2022, 2023)
    }

    frame = load_fit_frame(data_paths[2022], columns.all)
    if args.limit is not None:
        frame = frame.head(args.limit)
    pipeline = build_prenatal_spline_preprocessor(
        config,
        n_knots=args.n_knots,
        degree=args.degree,
    )
    print(f"fitting spline preprocessor on {len(frame):,} 2022 rows", flush=True)
    pipeline.fit(frame)
    del frame
    gc.collect()

    # Full validation is required for a final artifact; limited runs are smoke tests only.
    validation = {}
    if args.limit is None:
        validation = {
            str(year): validate_pipeline(pipeline, path, columns.all, args.batch_size)
            for year, path in data_paths.items()
        }
    feature_names = pipeline.named_steps["preprocess"].get_feature_names_out().tolist()
    if validation and any(item["columns"] != len(feature_names) for item in validation.values()):
        raise ValueError("spline transformed feature count changed during validation")

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "development_limit": args.limit,
        "feature_set": "prenatal_baseline",
        "fitted_on_year": 2022,
        "validation_year": 2023 if args.limit is None else None,
        "locked_test_year_loaded": False,
        "spline_columns": ["maternal_age", "prepregnancy_bmi"],
        "linear_numeric_columns": ["interpregnancy_interval_months"],
        "n_knots": args.n_knots,
        "degree": args.degree,
        "knot_strategy": "quantile",
        "extrapolation": "linear",
        "output_feature_count": len(feature_names),
        "output_feature_names": feature_names,
        "validation": validation,
        "config_sha256": sha256(config_path),
        "input_sha256": {str(year): sha256(path) for year, path in data_paths.items()},
    }
    if args.limit is None:
        temporary = artifact_dir / "preprocessor.joblib.tmp"
        output = artifact_dir / "preprocessor.joblib"
        joblib.dump(pipeline, temporary, compress=3)
        temporary.replace(output)
        metadata["artifact"] = str(output.relative_to(PROJECT_ROOT))
        metadata["artifact_sha256"] = sha256(output)

    output_report = report_dir / (
        "preprocessor_summary.json" if args.limit is None else "preprocessor_smoke_test.json"
    )
    output_report.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(output_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
