#!/usr/bin/env python3
"""Run the 2022-only FT-Transformer engineering-feasibility gate."""

from __future__ import annotations

import argparse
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

from src.modeling.ft_transformer import FTTabularPreprocessor, FTTransformer
from src.modeling.preprocessing import configured_columns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = PROJECT_ROOT / "config" / "deep_learning_extension_protocol.json"
FEATURE_CONFIG_PATH = PROJECT_ROOT / "config" / "model_feature_sets.json"
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "natality_harmonised"
    / "natality_2022_harmonised.parquet"
)
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "deep_learning_extension" / "gate1"
REPORT_DIR = PROJECT_ROOT / "reports" / "deep_learning_extension" / "gate1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def choose_device(requested: str) -> torch.device:
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        return torch.device("mps")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_gate_data(features: tuple[str, ...]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if "2024" in DATA_PATH.name:
        raise RuntimeError("Gate 1 is prohibited from reading 2024")
    selected = ["source_row_number", *features, "ptb"]
    frame = (
        pl.scan_parquet(DATA_PATH)
        .filter(pl.col("ptb").is_not_null())
        .filter((pl.col("source_row_number") % 14) == 0)
        .select(selected)
        .sort("source_row_number")
        .collect()
    )
    rows = frame["source_row_number"].to_numpy().astype(np.int64, copy=False)
    y = frame["ptb"].to_numpy().astype(np.float32, copy=False)
    X = frame.select(list(features)).to_pandas()
    if y.size < 200_000 or np.unique(y).size != 2:
        raise RuntimeError("Gate 1 sample is unexpectedly small or has a constant outcome")
    return X, y, rows


def make_loader(
    numeric: np.ndarray,
    categorical: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(numeric[indices]),
        torch.from_numpy(categorical[indices]),
        torch.from_numpy(y[indices]),
    )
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
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, float]:
    model.eval()
    probabilities: list[np.ndarray] = []
    total_loss = 0.0
    count = 0
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    for numeric, categorical, target in loader:
        numeric = numeric.to(device)
        categorical = categorical.to(device)
        target = target.to(device)
        logits = model(numeric, categorical)
        total_loss += float(criterion(logits, target).cpu())
        count += target.numel()
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities), total_loss / count


def main() -> None:
    args = parse_args()
    protocol = load_json(PROTOCOL_PATH)
    if protocol["status"] != "development_protocol_frozen":
        raise RuntimeError("deep-learning development protocol is not frozen")
    maximum_epochs = int(protocol["gate_1"]["maximum_epochs"])
    if args.epochs < 1 or args.epochs > maximum_epochs:
        raise ValueError(f"Gate 1 epochs must be between 1 and {maximum_epochs}")
    if args.batch_size < 128 or args.batch_size > 8192:
        raise ValueError("Gate 1 batch size is outside the bounded range")

    seed = int(protocol["common_training"]["screening_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = choose_device(args.device)
    feature_config = load_json(FEATURE_CONFIG_PATH)
    columns = configured_columns(feature_config, "prenatal_baseline")

    started = time.perf_counter()
    X, y, row_numbers = load_gate_data(columns.all)
    all_indices = np.arange(y.size)
    train_indices, validation_indices = train_test_split(
        all_indices,
        test_size=0.10,
        random_state=seed,
        stratify=y,
    )
    preprocessor = FTTabularPreprocessor(columns)
    preprocessor.fit(X.iloc[train_indices])
    encoded = preprocessor.transform(X)

    train_loader = make_loader(
        encoded.numeric,
        encoded.categorical,
        y,
        train_indices,
        batch_size=args.batch_size,
        shuffle=True,
        seed=seed,
    )
    validation_loader = make_loader(
        encoded.numeric,
        encoded.categorical,
        y,
        validation_indices,
        batch_size=args.batch_size,
        shuffle=False,
        seed=seed,
    )

    candidate = protocol["candidates"][protocol["gate_1"]["candidate"]]
    model = FTTransformer(
        n_numeric=encoded.numeric.shape[1],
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
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        seen = 0
        for numeric, categorical, target in train_loader:
            numeric = numeric.to(device)
            categorical = categorical.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(numeric, categorical)
            loss = criterion(logits, target)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss")
            loss.backward()
            optimizer.step()
            batch_n = target.numel()
            epoch_loss += float(loss.detach().cpu()) * batch_n
            seen += batch_n
        probabilities, validation_loss = predict(model, validation_loader, device)
        row = {
            "epoch": epoch,
            "training_loss": epoch_loss / seen,
            "validation_loss": validation_loss,
            "validation_auroc": float(roc_auc_score(y[validation_indices], probabilities)),
            "validation_average_precision": float(
                average_precision_score(y[validation_indices], probabilities)
            ),
            "validation_brier": float(
                brier_score_loss(y[validation_indices], probabilities)
            ),
        }
        history.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    final_probabilities, final_validation_loss = predict(model, validation_loader, device)
    final_y = y[validation_indices]
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACT_DIR / "ft_transformer_gate1.pt"
    preprocessor_path = ARTIFACT_DIR / "preprocessor_gate1.joblib"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_specification": model.specification(),
            "candidate": protocol["gate_1"]["candidate"],
            "seed": seed,
        },
        model_path,
    )
    joblib.dump(preprocessor, preprocessor_path)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "gate": "engineering_feasibility",
        "status": "pass",
        "reporting_status": protocol["reporting_status"],
        "data_years_read": [2022],
        "read_2023": False,
        "read_2024": False,
        "sample_rule": protocol["gate_1"]["sample_rule"],
        "n": int(y.size),
        "events": int(y.sum()),
        "prevalence": float(y.mean()),
        "minimum_source_row_number": int(row_numbers.min()),
        "maximum_source_row_number": int(row_numbers.max()),
        "train_n": int(train_indices.size),
        "validation_n": int(validation_indices.size),
        "device": str(device),
        "torch_version": torch.__version__,
        "mps_built": bool(torch.backends.mps.is_built()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "seed": seed,
        "model_specification": model.specification(),
        "preprocessor_manifest": preprocessor.manifest(),
        "history": history,
        "final_validation": {
            "loss": final_validation_loss,
            "auroc": float(roc_auc_score(final_y, final_probabilities)),
            "average_precision": float(average_precision_score(final_y, final_probabilities)),
            "brier_score": float(brier_score_loss(final_y, final_probabilities)),
            "log_loss": float(log_loss(final_y, final_probabilities)),
            "mean_predicted_risk": float(final_probabilities.mean()),
            "minimum_probability": float(final_probabilities.min()),
            "maximum_probability": float(final_probabilities.max()),
        },
        "runtime_seconds": time.perf_counter() - started,
        "artifacts": {
            "model": str(model_path.relative_to(PROJECT_ROOT)),
            "model_sha256": sha256(model_path),
            "preprocessor": str(preprocessor_path.relative_to(PROJECT_ROOT)),
            "preprocessor_sha256": sha256(preprocessor_path),
            "protocol_sha256": sha256(PROTOCOL_PATH),
            "feature_config_sha256": sha256(FEATURE_CONFIG_PATH),
            "source_code_sha256": sha256(Path(__file__)),
        },
    }
    report_path = REPORT_DIR / "gate1_feasibility.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {report_path.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
