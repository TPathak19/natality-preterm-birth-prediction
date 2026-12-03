#!/usr/bin/env python3
"""Fit 2022-only preprocessing pipelines and validate them on 2022 and 2023."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
import scipy.sparse as sp
import sklearn

from src.modeling.preprocessing import PUBLIC_SET_NAMES, build_preprocessor, configured_columns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "model_feature_sets.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "interim" / "natality_harmonised"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "preprocessing"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "modeling" / "preprocessing"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--feature-set", action="append", choices=PUBLIC_SET_NAMES)
    parser.add_argument("--batch-size", type=int, default=250_000)
    return parser.parse_args()


def absolute(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_fit_frame(path: Path, features: tuple[str, ...]) -> pd.DataFrame:
    frame = (
        pl.scan_parquet(path)
        .filter(pl.col("ptb").is_not_null())
        .select(list(features))
        .collect()
    )
    pandas_frame = frame.to_pandas()
    del frame
    gc.collect()
    return pandas_frame


def iter_validation_frames(
    path: Path,
    features: tuple[str, ...],
    batch_size: int,
) -> Iterator[pd.DataFrame]:
    columns = [*features, "ptb"]
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        frame = batch.to_pandas()
        frame = frame.loc[frame["ptb"].notna(), list(features)]
        if not frame.empty:
            yield frame


def validate_pipeline(
    pipeline: Any,
    path: Path,
    features: tuple[str, ...],
    batch_size: int,
) -> dict[str, Any]:
    rows = 0
    columns = None
    nonzero = 0
    for frame in iter_validation_frames(path, features, batch_size):
        transformed = pipeline.transform(frame)
        if not sp.issparse(transformed):
            raise ValueError("preprocessor must return a sparse matrix")
        if not np.isfinite(transformed.data).all():
            raise ValueError(f"non-finite transformed value found in {path}")
        rows += transformed.shape[0]
        columns = transformed.shape[1] if columns is None else columns
        if transformed.shape[1] != columns:
            raise ValueError("transformed feature count changed between batches")
        nonzero += transformed.nnz
    if columns is None or rows == 0:
        raise ValueError(f"no eligible rows found in {path}")
    return {
        "rows": rows,
        "columns": columns,
        "nonzero_values": nonzero,
        "density": nonzero / (rows * columns),
    }


def fitted_details(pipeline: Any) -> dict[str, Any]:
    feature_engineering = pipeline.named_steps["feature_engineering"]
    transformer = pipeline.named_steps["preprocess"]
    numeric_pipeline = transformer.named_transformers_["numeric"]
    categorical_pipeline = transformer.named_transformers_["categorical"]
    imputer = numeric_pipeline.named_steps["impute"]
    encoder = categorical_pipeline.named_steps["encode"]
    feature_names = transformer.get_feature_names_out().tolist()
    return {
        "output_feature_count": len(feature_names),
        "output_feature_names": feature_names,
        "numeric_medians": imputer.statistics_.tolist(),
        "numeric_missing_indicator_input_indices": imputer.indicator_.features_.tolist(),
        "interpregnancy_previous_median": feature_engineering.interpregnancy_previous_median_,
        "categorical_levels": [values.tolist() for values in encoder.categories_],
    }


def main() -> int:
    args = parse_args()
    config_path = absolute(args.config)
    data_dir = absolute(args.data_dir)
    artifact_dir = absolute(args.artifact_dir)
    report_dir = absolute(args.report_dir)
    feature_sets = args.feature_set or list(PUBLIC_SET_NAMES)
    if (data_dir / "natality_2024_harmonised.parquet").exists():
        raise SystemExit("ERROR: locked 2024 dataset must not be present during preprocessing fit")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data_paths = {
        year: data_dir / f"natality_{year}_harmonised.parquet"
        for year in (2022, 2023)
    }

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_version": config["version"],
        "fitted_on_year": 2022,
        "validation_year": 2023,
        "locked_test_year_loaded": False,
        "software": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "config_sha256": sha256(config_path),
        "input_sha256": {str(year): sha256(path) for year, path in data_paths.items()},
        "feature_sets": {},
    }

    for feature_set in feature_sets:
        columns = configured_columns(config, feature_set)
        print(f"loading 2022 {feature_set} features", flush=True)
        frame = load_fit_frame(data_paths[2022], columns.all)
        pipeline = build_preprocessor(config, feature_set, scale_numeric=True)
        print(f"fitting {feature_set} preprocessor on {len(frame):,} rows", flush=True)
        pipeline.fit(frame)
        del frame
        gc.collect()

        set_dir = artifact_dir / feature_set
        set_dir.mkdir(parents=True, exist_ok=True)
        temporary = set_dir / "preprocessor.joblib.tmp"
        output = set_dir / "preprocessor.joblib"
        joblib.dump(pipeline, temporary, compress=3)

        validation = {
            str(year): validate_pipeline(
                pipeline,
                data_paths[year],
                columns.all,
                args.batch_size,
            )
            for year in (2022, 2023)
        }
        details = fitted_details(pipeline)
        if any(result["columns"] != details["output_feature_count"] for result in validation.values()):
            temporary.unlink(missing_ok=True)
            raise ValueError(f"feature-count mismatch for {feature_set}")
        temporary.replace(output)
        summary["feature_sets"][feature_set] = {
            "input_columns": {
                "numeric": list(columns.numeric),
                "categorical": list(columns.categorical),
                "binary": list(columns.binary),
            },
            "artifact": str(output.relative_to(PROJECT_ROOT)),
            "artifact_sha256": sha256(output),
            "validation": validation,
            **details,
        }
        (report_dir / f"{feature_set}.json").write_text(
            json.dumps(summary["feature_sets"][feature_set], indent=2) + "\n",
            encoding="utf-8",
        )
        del pipeline
        gc.collect()

    summary_path = report_dir / "preprocessing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

