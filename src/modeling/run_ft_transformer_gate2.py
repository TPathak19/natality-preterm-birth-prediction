#!/usr/bin/env python3
"""Run bounded 2022/2023 FT-Transformer candidate screening and selection."""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.modeling.ft_transformer import EncodedTabularData, FTTabularPreprocessor, FTTransformer
from src.modeling.metrics import apply_logistic_recalibration, calibration_parameters
from src.modeling.preprocessing import configured_columns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = PROJECT_ROOT / "config" / "deep_learning_extension_protocol.json"
FEATURE_CONFIG_PATH = PROJECT_ROOT / "config" / "model_feature_sets.json"
DATA_DIR = PROJECT_ROOT / "data" / "interim" / "natality_harmonised"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "deep_learning_extension" / "gate2"
REPORT_DIR = PROJECT_ROOT / "reports" / "deep_learning_extension" / "gate2"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_year(year: int, features: tuple[str, ...]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if year not in (2022, 2023):
        raise RuntimeError("Gate 2 may read only 2022 and 2023")
    path = DATA_DIR / f"natality_{year}_harmonised.parquet"
    selected = ["source_row_number", *features, "ptb"]
    frame = (
        pl.scan_parquet(path)
        .filter(pl.col("ptb").is_not_null())
        .select(selected)
        .sort("source_row_number")
        .collect()
    )
    rows = frame["source_row_number"].to_numpy().astype(np.int64, copy=False)
    y = frame["ptb"].to_numpy().astype(np.float32, copy=False)
    X = frame.select(list(features)).to_pandas()
    del frame
    gc.collect()
    if y.size == 0 or np.unique(y).size != 2:
        raise RuntimeError(f"{year} outcome is empty or constant")
    return X, y, rows


def split_2022(y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(y.size, dtype=np.int64)
    train, validation = train_test_split(
        indices,
        test_size=0.05,
        random_state=seed,
        stratify=y,
    )
    return np.sort(train), np.sort(validation)


def tensor_dataset(encoded: EncodedTabularData, y: np.ndarray, indices: np.ndarray) -> TensorDataset:
    return TensorDataset(
        torch.from_numpy(encoded.numeric[indices]),
        torch.from_numpy(encoded.categorical[indices]),
        torch.from_numpy(y[indices]),
    )


def make_loader(
    dataset: TensorDataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        drop_last=False,
    )


@torch.inference_mode()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, float, float]:
    model.eval()
    probabilities: list[np.ndarray] = []
    total_loss = 0.0
    count = 0
    started = time.perf_counter()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    for numeric, categorical, target in loader:
        numeric = numeric.to(device)
        categorical = categorical.to(device)
        target = target.to(device)
        logits = model(numeric, categorical)
        total_loss += float(criterion(logits, target).cpu())
        count += target.numel()
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
    elapsed = time.perf_counter() - started
    return np.concatenate(probabilities), total_loss / count, elapsed


def compact_metrics(y: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int]:
    return {
        "n": int(y.size),
        "events": int(y.sum()),
        "prevalence": float(y.mean()),
        "mean_predicted_risk": float(probabilities.mean()),
        "auroc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "brier_score": float(brier_score_loss(y, probabilities)),
        "log_loss": float(log_loss(y, probabilities)),
    }


def higher_quantile(values: np.ndarray, quantile: float) -> float:
    try:
        return float(np.quantile(values, quantile, method="higher"))
    except TypeError:  # pragma: no cover - compatibility for older NumPy
        return float(np.quantile(values, quantile, interpolation="higher"))


def build_model(
    candidate: dict[str, Any],
    encoded: EncodedTabularData,
    preprocessor: FTTabularPreprocessor,
) -> FTTransformer:
    return FTTransformer(
        n_numeric=encoded.numeric.shape[1],
        categorical_cardinalities=preprocessor.categorical_cardinalities,
        d_token=int(candidate["d_token"]),
        n_blocks=int(candidate["n_blocks"]),
        n_heads=int(candidate["n_heads"]),
        dropout=float(candidate["dropout"]),
    )


def main() -> None:
    protocol = load_json(PROTOCOL_PATH)
    if protocol["status"] != "development_protocol_frozen":
        raise RuntimeError("deep-learning development protocol is not frozen")
    seed = int(protocol["common_training"]["screening_seed"])
    batch_size = int(protocol["common_training"]["batch_size"])
    maximum_epochs = int(protocol["common_training"]["maximum_epochs"])
    patience = int(protocol["common_training"]["early_stopping_patience"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    feature_config = load_json(FEATURE_CONFIG_PATH)
    columns = configured_columns(feature_config, "prenatal_baseline")
    run_started = time.perf_counter()

    print("loading full 2022 PTB cohort", flush=True)
    X_2022, y_2022, rows_2022 = load_year(2022, columns.all)
    train_indices, validation_indices = split_2022(y_2022, seed)
    preprocessor = FTTabularPreprocessor(columns)
    print("fitting FT preprocessor on the internal 2022 training partition", flush=True)
    preprocessor.fit(X_2022.iloc[train_indices])
    encoded_2022 = preprocessor.transform(X_2022)
    del X_2022
    gc.collect()

    train_dataset = tensor_dataset(encoded_2022, y_2022, train_indices)
    validation_dataset = tensor_dataset(encoded_2022, y_2022, validation_indices)
    del encoded_2022
    gc.collect()
    preprocessor_path = ARTIFACT_DIR / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)

    candidate_records: list[dict[str, Any]] = []
    checkpoint_paths: dict[str, Path] = {}
    for candidate_id, candidate in protocol["candidates"].items():
        print(f"starting candidate {candidate_id}", flush=True)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = FTTransformer(
            n_numeric=len(preprocessor.numeric_feature_names_),
            categorical_cardinalities=preprocessor.categorical_cardinalities,
            d_token=int(candidate["d_token"]),
            n_blocks=int(candidate["n_blocks"]),
            n_heads=int(candidate["n_heads"]),
            dropout=float(candidate["dropout"]),
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(candidate["learning_rate"]),
            weight_decay=1e-5,
        )
        criterion = nn.BCEWithLogitsLoss()
        train_loader = make_loader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            seed=seed,
        )
        validation_loader = make_loader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            seed=seed,
        )
        best_validation_loss = float("inf")
        best_epoch = 0
        epochs_without_improvement = 0
        history: list[dict[str, Any]] = []
        candidate_started = time.perf_counter()
        best_state: dict[str, torch.Tensor] | None = None

        for epoch in range(1, maximum_epochs + 1):
            epoch_started = time.perf_counter()
            model.train()
            training_loss_sum = 0.0
            seen = 0
            for numeric, categorical, target in train_loader:
                numeric = numeric.to(device)
                categorical = categorical.to(device)
                target = target.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(numeric, categorical)
                loss = criterion(logits, target)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"candidate {candidate_id} produced non-finite loss")
                loss.backward()
                optimizer.step()
                batch_n = target.numel()
                training_loss_sum += float(loss.detach().cpu()) * batch_n
                seen += batch_n
            validation_probabilities, validation_loss, validation_seconds = predict(
                model,
                validation_loader,
                device,
            )
            validation_metrics = compact_metrics(
                y_2022[validation_indices],
                validation_probabilities,
            )
            epoch_record = {
                "candidate": candidate_id,
                "epoch": epoch,
                "training_loss": training_loss_sum / seen,
                "validation_loss": validation_loss,
                "validation_auroc": validation_metrics["auroc"],
                "validation_average_precision": validation_metrics["average_precision"],
                "validation_brier_score": validation_metrics["brier_score"],
                "epoch_seconds": time.perf_counter() - epoch_started,
                "validation_seconds": validation_seconds,
            }
            history.append(epoch_record)
            print(json.dumps(epoch_record, sort_keys=True), flush=True)

            if validation_loss < best_validation_loss - 1e-6:
                best_validation_loss = validation_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(
                    f"candidate {candidate_id} early stopped after epoch {epoch}; best epoch {best_epoch}",
                    flush=True,
                )
                break

        if best_state is None:
            raise RuntimeError(f"candidate {candidate_id} did not produce a checkpoint")
        model.load_state_dict(best_state)
        checkpoint_path = ARTIFACT_DIR / f"candidate_{candidate_id}.pt"
        torch.save(
            {
                "candidate_id": candidate_id,
                "candidate": candidate,
                "state_dict": best_state,
                "model_specification": model.specification(),
                "best_epoch": best_epoch,
                "seed": seed,
            },
            checkpoint_path,
        )
        checkpoint_paths[candidate_id] = checkpoint_path
        candidate_records.append(
            {
                "candidate_id": candidate_id,
                "candidate": candidate,
                "best_epoch": best_epoch,
                "best_internal_validation_loss": best_validation_loss,
                "training_seconds": time.perf_counter() - candidate_started,
                "model_specification": model.specification(),
                "history": history,
                "checkpoint": str(checkpoint_path.relative_to(PROJECT_ROOT)),
                "checkpoint_sha256": sha256(checkpoint_path),
            }
        )
        del model, optimizer, best_state, train_loader, validation_loader
        gc.collect()

    print("loading 2023 selection cohort", flush=True)
    X_2023, y_2023, rows_2023 = load_year(2023, columns.all)
    encoded_2023 = preprocessor.transform(X_2023)
    del X_2023
    gc.collect()
    selection_dataset = TensorDataset(
        torch.from_numpy(encoded_2023.numeric),
        torch.from_numpy(encoded_2023.categorical),
        torch.from_numpy(y_2023),
    )
    del encoded_2023
    gc.collect()
    selection_loader = make_loader(
        selection_dataset,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
    )

    selection_predictions: dict[str, np.ndarray] = {}
    for record in candidate_records:
        candidate_id = record["candidate_id"]
        checkpoint = torch.load(checkpoint_paths[candidate_id], map_location="cpu")
        candidate = record["candidate"]
        model = FTTransformer(
            n_numeric=len(preprocessor.numeric_feature_names_),
            categorical_cardinalities=preprocessor.categorical_cardinalities,
            d_token=int(candidate["d_token"]),
            n_blocks=int(candidate["n_blocks"]),
            n_heads=int(candidate["n_heads"]),
            dropout=float(candidate["dropout"]),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        probabilities, selection_loss, inference_seconds = predict(model, selection_loader, device)
        metrics = compact_metrics(y_2023, probabilities)
        metrics["binary_cross_entropy"] = selection_loss
        record["selection_2023"] = metrics
        record["selection_inference_seconds"] = inference_seconds
        selection_predictions[candidate_id] = probabilities
        print(
            json.dumps({"candidate": candidate_id, "selection_2023": metrics}, sort_keys=True),
            flush=True,
        )
        del model, checkpoint
        gc.collect()

    selected = min(
        candidate_records,
        key=lambda record: (
            record["selection_2023"]["brier_score"],
            record["candidate_id"],
        ),
    )
    selected_id = selected["candidate_id"]
    raw_probabilities = selection_predictions[selected_id]
    calibration = calibration_parameters(y_2023, raw_probabilities)
    if calibration["slope"] is None:
        recalibrated = raw_probabilities
        retain_recalibration = False
    else:
        recalibrated = apply_logistic_recalibration(
            raw_probabilities,
            float(calibration["intercept"]),
            float(calibration["slope"]),
        )
        raw_brier = brier_score_loss(y_2023, raw_probabilities)
        raw_log_loss = log_loss(y_2023, raw_probabilities)
        calibrated_brier = brier_score_loss(y_2023, recalibrated)
        calibrated_log_loss = log_loss(y_2023, recalibrated)
        retain_recalibration = bool(
            calibrated_brier < raw_brier and calibrated_log_loss <= raw_log_loss + 1e-12
        )
    final_probabilities = recalibrated if retain_recalibration else raw_probabilities
    threshold = higher_quantile(final_probabilities, 0.90)

    selected_record = {
        "candidate_id": selected_id,
        "selection_rule": "lowest 2023 Brier score; candidate ID breaks an exact tie",
        "raw_2023_metrics": compact_metrics(y_2023, raw_probabilities),
        "calibration_fit": calibration,
        "recalibration_retained": retain_recalibration,
        "final_2023_metrics": compact_metrics(y_2023, final_probabilities),
        "threshold_rule": protocol["threshold_rule"],
        "threshold": threshold,
        "selection_rate_2023": float((final_probabilities >= threshold).mean()),
        "checkpoint": str(checkpoint_paths[selected_id].relative_to(PROJECT_ROOT)),
        "checkpoint_sha256": sha256(checkpoint_paths[selected_id]),
    }
    selection_path = ARTIFACT_DIR / "selected_model_decision.json"
    selection_path.write_text(
        json.dumps(selected_record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "gate": "bounded_candidate_screening",
        "status": "pass",
        "reporting_status": protocol["reporting_status"],
        "data_years_read": [2022, 2023],
        "read_2024": False,
        "device": str(device),
        "torch_version": torch.__version__,
        "seed": seed,
        "batch_size": batch_size,
        "maximum_epochs": maximum_epochs,
        "early_stopping_patience": patience,
        "development_2022": {
            "n": int(y_2022.size),
            "events": int(y_2022.sum()),
            "train_n": int(train_indices.size),
            "validation_n": int(validation_indices.size),
            "minimum_source_row_number": int(rows_2022.min()),
            "maximum_source_row_number": int(rows_2022.max()),
        },
        "selection_2023": {
            "n": int(y_2023.size),
            "events": int(y_2023.sum()),
            "minimum_source_row_number": int(rows_2023.min()),
            "maximum_source_row_number": int(rows_2023.max()),
        },
        "candidates": candidate_records,
        "selected": selected_record,
        "preprocessor": {
            "path": str(preprocessor_path.relative_to(PROJECT_ROOT)),
            "sha256": sha256(preprocessor_path),
            "manifest": preprocessor.manifest(),
        },
        "hashes": {
            "protocol": sha256(PROTOCOL_PATH),
            "feature_config": sha256(FEATURE_CONFIG_PATH),
            "data_2022": sha256(DATA_DIR / "natality_2022_harmonised.parquet"),
            "data_2023": sha256(DATA_DIR / "natality_2023_harmonised.parquet"),
            "source_code": sha256(Path(__file__)),
        },
        "runtime_seconds": time.perf_counter() - run_started,
    }
    report_path = REPORT_DIR / "gate2_candidate_screening.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"selected candidate {selected_id}", flush=True)
    print(f"wrote {report_path.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
