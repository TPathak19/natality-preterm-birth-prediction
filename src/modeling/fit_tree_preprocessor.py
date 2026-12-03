#!/usr/bin/env python3
"""Fit and validate the 2022-only prenatal tree preprocessor."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.modeling.fit_preprocessors import load_fit_frame
from src.modeling.preprocessing import build_prenatal_tree_preprocessor, configured_columns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "model_feature_sets.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "interim" / "natality_harmonised"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "preprocessing" / "prenatal_tree"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "modeling" / "gradient_boosting"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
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


def iter_frames(path: Path, features: tuple[str, ...], batch_size: int) -> Iterator[pd.DataFrame]:
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=[*features, "ptb"]):
        frame = batch.to_pandas()
        frame = frame.loc[frame["ptb"].notna(), list(features)]
        if not frame.empty:
            yield frame


def validate_dense(pipeline: Any, path: Path, features: tuple[str, ...], batch_size: int) -> dict[str, Any]:
    rows = 0
    width = None
    minima = None
    maxima = None
    for frame in iter_frames(path, features, batch_size):
        transformed = pipeline.transform(frame)
        if not isinstance(transformed, np.ndarray) or transformed.dtype != np.float32:
            raise ValueError("tree preprocessor must return a dense float32 array")
        if not np.isfinite(transformed).all():
            raise ValueError(f"non-finite tree-preprocessed value in {path}")
        if width is None:
            width = transformed.shape[1]
            minima = transformed.min(axis=0)
            maxima = transformed.max(axis=0)
        elif transformed.shape[1] != width:
            raise ValueError("tree transformed feature count changed between batches")
        else:
            minima = np.minimum(minima, transformed.min(axis=0))
            maxima = np.maximum(maxima, transformed.max(axis=0))
        rows += transformed.shape[0]
    if not rows or width is None:
        raise ValueError(f"no eligible rows found in {path}")
    return {
        "rows": rows,
        "columns": width,
        "minimum_by_column": minima.tolist(),
        "maximum_by_column": maxima.tolist(),
    }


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
    paths = {year: data_dir / f"natality_{year}_harmonised.parquet" for year in (2022, 2023)}
    frame = load_fit_frame(paths[2022], columns.all)
    if args.limit is not None:
        frame = frame.head(args.limit)
    pipeline = build_prenatal_tree_preprocessor(config)
    print(f"fitting tree preprocessor on {len(frame):,} 2022 rows", flush=True)
    pipeline.fit(frame)
    del frame
    gc.collect()

    feature_names = pipeline.named_steps["preprocess"].get_feature_names_out().tolist()
    categorical_mask = [name.startswith("categorical__") for name in feature_names]
    validation = {}
    if args.limit is None:
        validation = {
            str(year): validate_dense(pipeline, path, columns.all, args.batch_size)
            for year, path in paths.items()
        }
        if any(item["columns"] != len(feature_names) for item in validation.values()):
            raise ValueError("tree transformed feature count mismatch")

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "development_limit": args.limit,
        "feature_set": "prenatal_baseline",
        "fitted_on_year": 2022,
        "validation_year": 2023 if args.limit is None else None,
        "locked_test_year_loaded": False,
        "numeric_scaling": "none",
        "categorical_encoding": "ordinal codes for native categorical splits",
        "output_feature_count": len(feature_names),
        "output_feature_names": feature_names,
        "categorical_feature_mask": categorical_mask,
        "validation": validation,
        "config_sha256": sha256(config_path),
        "input_sha256": {str(year): sha256(path) for year, path in paths.items()},
    }
    if args.limit is None:
        temporary = artifact_dir / "preprocessor.joblib.tmp"
        output = artifact_dir / "preprocessor.joblib"
        joblib.dump(pipeline, temporary, compress=3)
        temporary.replace(output)
        metadata["artifact"] = str(output.relative_to(PROJECT_ROOT))
        metadata["artifact_sha256"] = sha256(output)
    report_path = report_dir / ("preprocessor_summary.json" if args.limit is None else "preprocessor_smoke_test.json")
    report_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
