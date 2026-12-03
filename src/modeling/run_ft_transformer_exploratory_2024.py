#!/usr/bin/env python3
"""Execute the frozen post-hoc FT-Transformer evaluation on 2024 once."""

from __future__ import annotations

import gc
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.modeling.ft_transformer import FTTransformer
from src.modeling.metrics import (
    apply_logistic_recalibration,
    brier_score_interval,
    calibration_bins,
    delong_auroc_interval,
    paired_brier_difference_interval,
    paired_delong_auroc_difference_interval,
    prediction_metrics,
    threshold_metrics,
)
from src.modeling.preprocessing import configured_columns
from src.modeling.run_ft_transformer_gate2 import PROJECT_ROOT, load_json, predict


FREEZE_PATH = PROJECT_ROOT / "config" / "ft_transformer_extension_freeze.json"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "deep_learning_extension" / "exploratory_2024"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def absolute(path: str) -> Path:
    return PROJECT_ROOT / path


def verify_freeze(freeze: dict[str, Any]) -> None:
    if freeze["status"] != "EXTENSION_FROZEN_AWAITING_EXPLORATORY_2024":
        raise RuntimeError("extension is not frozen for 2024 evaluation")
    if freeze["evaluation"]["reporting_status"] != "post_hoc_exploratory":
        raise RuntimeError("extension reporting status is not exploratory")
    for item in freeze["frozen_files"]:
        path = absolute(item["path"])
        if not path.exists() or sha256(path) != item["sha256"]:
            raise RuntimeError(f"frozen file hash mismatch: {item['path']}")
    current_command_hash = sha256(Path(__file__))
    if current_command_hash != freeze["evaluation"]["command_sha256"]:
        raise RuntimeError("evaluation-command hash mismatch")


def load_2024(features: tuple[str, ...], expected: dict[str, Any]):
    path = absolute(expected["path"])
    actual_hash = sha256(path)
    if actual_hash != expected["sha256"]:
        raise RuntimeError("2024 harmonised-data hash mismatch")
    frame = (
        pl.scan_parquet(path)
        .filter(pl.col("ptb").is_not_null())
        .select(["source_row_number", *features, "ptb"])
        .sort("source_row_number")
        .collect()
    )
    rows = frame["source_row_number"].to_numpy().astype(np.int64, copy=False)
    y = frame["ptb"].to_numpy().astype(np.int8, copy=False)
    X = frame.select(list(features)).to_pandas()
    if y.size != int(expected["ptb_eligible_records"]) or int(y.sum()) != int(
        expected["ptb_events"]
    ):
        raise RuntimeError("2024 PTB cohort does not match frozen expected counts")
    return X, y, rows, actual_hash


def make_ft_probabilities(
    freeze: dict[str, Any],
    X,
    y: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, Any]]:
    preprocessor = joblib.load(absolute(freeze["model"]["preprocessor_path"]))
    encoded = preprocessor.transform(X)
    checkpoint = torch.load(absolute(freeze["model"]["checkpoint_path"]), map_location="cpu")
    candidate = checkpoint["candidate"]
    model = FTTransformer(
        n_numeric=encoded.numeric.shape[1],
        categorical_cardinalities=preprocessor.categorical_cardinalities,
        d_token=int(candidate["d_token"]),
        n_blocks=int(candidate["n_blocks"]),
        n_heads=int(candidate["n_heads"]),
        dropout=float(candidate["dropout"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(encoded.numeric),
            torch.from_numpy(encoded.categorical),
            torch.from_numpy(y.astype(np.float32, copy=False)),
        ),
        batch_size=int(freeze["model"]["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    raw, _, inference_seconds = predict(model, loader, device)
    calibration = freeze["model"]["calibration"]
    if calibration["retained"]:
        final = apply_logistic_recalibration(
            raw,
            float(calibration["intercept"]),
            float(calibration["slope"]),
        )
    else:
        final = raw.astype(np.float64)
    return final, {
        "raw_mean_probability": float(raw.mean()),
        "inference_seconds": inference_seconds,
        "device": str(device),
    }


def make_hgb_probabilities(freeze: dict[str, Any], X) -> np.ndarray:
    bundle = joblib.load(absolute(freeze["comparator"]["artifact_path"]))
    matrix = bundle["preprocessor"].transform(X)
    raw = bundle["estimator"].predict_proba(matrix)[:, 1]
    calibration = bundle["calibration"]
    if calibration["applied"]:
        return apply_logistic_recalibration(
            raw,
            float(calibration["final_intercept"]),
            float(calibration["final_slope"]),
        )
    return raw


def main() -> None:
    if OUTPUT_DIR.exists():
        raise RuntimeError("exploratory 2024 output directory already exists; refusing a second run")
    freeze = load_json(FREEZE_PATH)
    verify_freeze(freeze)
    started = time.perf_counter()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    feature_config = load_json(absolute(freeze["model"]["feature_config_path"]))
    columns = configured_columns(feature_config, "prenatal_baseline")
    X, y, rows, data_hash = load_2024(columns.all, freeze["expected_2024"])

    ft_probability, runtime = make_ft_probabilities(freeze, X, y, device)
    hgb_probability = make_hgb_probabilities(freeze, X)
    del X
    gc.collect()

    ft_metrics = prediction_metrics(y, ft_probability)
    hgb_metrics = prediction_metrics(y, hgb_probability)
    paired_auroc = paired_delong_auroc_difference_interval(y, ft_probability, hgb_probability)
    paired_brier = paired_brier_difference_interval(y, ft_probability, hgb_probability)
    ap_difference = float(ft_metrics["average_precision"] - hgb_metrics["average_precision"])
    criteria = freeze["evaluation"]["practical_added_value"]
    practical_added_value = bool(
        paired_auroc["estimate"] >= float(criteria["minimum_auroc_improvement_over_hgb"])
        and ap_difference >= float(criteria["minimum_average_precision_improvement_over_hgb"])
        and paired_brier["estimate"] <= float(criteria["maximum_brier_deterioration"])
    )
    result = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "EXPLORATORY_2024_EVALUATION_COMPLETE",
        "reporting_status": "post_hoc_exploratory",
        "post_test_refitting_performed": False,
        "data_year": 2024,
        "data_sha256": data_hash,
        "n": int(y.size),
        "events": int(y.sum()),
        "minimum_source_row_number": int(rows.min()),
        "maximum_source_row_number": int(rows.max()),
        "ft_transformer": {
            "metrics": ft_metrics,
            "auroc_interval": delong_auroc_interval(y, ft_probability),
            "brier_interval": brier_score_interval(y, ft_probability),
            "threshold_metrics": threshold_metrics(
                y, ft_probability, float(freeze["model"]["threshold"])
            ),
            "calibration_bins": calibration_bins(y, ft_probability),
            "runtime": runtime,
        },
        "frozen_hgb_comparator": {
            "metrics": hgb_metrics,
            "auroc_interval": delong_auroc_interval(y, hgb_probability),
            "brier_interval": brier_score_interval(y, hgb_probability),
        },
        "paired_ft_minus_hgb": {
            "auroc": paired_auroc,
            "average_precision": ap_difference,
            "brier_score": paired_brier,
        },
        "practical_added_value_criteria": criteria,
        "practical_added_value_met": practical_added_value,
        "freeze_sha256": sha256(FREEZE_PATH),
        "evaluation_command_sha256": sha256(Path(__file__)),
        "total_runtime_seconds": time.perf_counter() - started,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    result_path = OUTPUT_DIR / "exploratory_2024_results.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "result": str(result_path.relative_to(PROJECT_ROOT)),
        "result_sha256": sha256(result_path),
        "freeze": str(FREEZE_PATH.relative_to(PROJECT_ROOT)),
        "freeze_sha256": sha256(FREEZE_PATH),
        "single_run_complete": True,
        "models_unchanged": True,
        "calibration_unchanged": True,
        "threshold_unchanged": True,
    }
    (OUTPUT_DIR / "completion_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {result_path.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
