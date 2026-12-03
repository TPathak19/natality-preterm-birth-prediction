#!/usr/bin/env python3
"""Run two fixed-epoch seed checks for the selected FT-Transformer."""

from __future__ import annotations

import gc
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

from src.modeling.ft_transformer import FTTransformer
from src.modeling.preprocessing import configured_columns
from src.modeling.run_ft_transformer_gate2 import (
    DATA_DIR,
    FEATURE_CONFIG_PATH,
    PROJECT_ROOT,
    compact_metrics,
    load_json,
    load_year,
    make_loader,
    predict,
    split_2022,
    tensor_dataset,
)


STABILITY_CONFIG = PROJECT_ROOT / "config" / "deep_learning_seed_stability.json"
GATE2_ARTIFACTS = PROJECT_ROOT / "artifacts" / "deep_learning_extension" / "gate2"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "deep_learning_extension" / "seed_stability"
REPORT_DIR = PROJECT_ROOT / "reports" / "deep_learning_extension" / "seed_stability"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    stability = load_json(STABILITY_CONFIG)
    selected = load_json(GATE2_ARTIFACTS / "selected_model_decision.json")
    if selected["candidate_id"] != stability["candidate_id"]:
        raise RuntimeError("seed-check candidate does not match the Gate 2 selection")
    if stability["reads_2024"]:
        raise RuntimeError("seed stability must not read 2024")
    checkpoint = torch.load(GATE2_ARTIFACTS / "candidate_C.pt", map_location="cpu")
    candidate = checkpoint["candidate"]
    if int(checkpoint["best_epoch"]) != int(stability["fixed_epochs"]):
        raise RuntimeError("fixed seed-check epochs do not match the selected best epoch")

    feature_config = load_json(FEATURE_CONFIG_PATH)
    columns = configured_columns(feature_config, "prenatal_baseline")
    preprocessor = joblib.load(GATE2_ARTIFACTS / "preprocessor.joblib")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    batch_size = 4096
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    print("loading and encoding 2022", flush=True)
    X_2022, y_2022, _ = load_year(2022, columns.all)
    train_indices, _ = split_2022(y_2022, 20261125)
    encoded_2022 = preprocessor.transform(X_2022)
    del X_2022
    gc.collect()
    train_dataset = tensor_dataset(encoded_2022, y_2022, train_indices)
    del encoded_2022
    gc.collect()

    print("loading and encoding 2023", flush=True)
    X_2023, y_2023, _ = load_year(2023, columns.all)
    encoded_2023 = preprocessor.transform(X_2023)
    del X_2023
    gc.collect()
    selection_dataset = torch.utils.data.TensorDataset(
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
        seed=20261125,
    )

    records = []
    for seed in stability["seeds"]:
        seed = int(seed)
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
        history = []
        seed_started = time.perf_counter()
        for epoch in range(1, int(stability["fixed_epochs"]) + 1):
            epoch_started = time.perf_counter()
            model.train()
            loss_sum = 0.0
            seen = 0
            for numeric, categorical, target in train_loader:
                numeric = numeric.to(device)
                categorical = categorical.to(device)
                target = target.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(numeric, categorical)
                loss = criterion(logits, target)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"seed {seed} produced non-finite loss")
                loss.backward()
                optimizer.step()
                n = target.numel()
                loss_sum += float(loss.detach().cpu()) * n
                seen += n
            row = {
                "seed": seed,
                "epoch": epoch,
                "training_loss": loss_sum / seen,
                "epoch_seconds": time.perf_counter() - epoch_started,
            }
            history.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)

        probabilities, inference_loss, inference_seconds = predict(
            model,
            selection_loader,
            device,
        )
        metrics = compact_metrics(y_2023, probabilities)
        metrics["binary_cross_entropy"] = inference_loss
        artifact = ARTIFACT_DIR / f"candidate_C_seed_{seed}.pt"
        torch.save(
            {
                "candidate_id": "C",
                "candidate": candidate,
                "seed": seed,
                "epochs": int(stability["fixed_epochs"]),
                "state_dict": model.state_dict(),
                "model_specification": model.specification(),
            },
            artifact,
        )
        record = {
            "seed": seed,
            "epochs": int(stability["fixed_epochs"]),
            "history": history,
            "selection_2023": metrics,
            "inference_seconds": inference_seconds,
            "training_seconds": time.perf_counter() - seed_started,
            "artifact": str(artifact.relative_to(PROJECT_ROOT)),
            "artifact_sha256": sha256(artifact),
        }
        records.append(record)
        print(json.dumps({"seed": seed, "selection_2023": metrics}, sort_keys=True), flush=True)
        del model, optimizer, train_loader, probabilities
        gc.collect()

    primary = selected["raw_2023_metrics"]
    for record in records:
        metrics = record["selection_2023"]
        record["difference_from_primary"] = {
            "auroc": float(metrics["auroc"] - primary["auroc"]),
            "brier_score": float(metrics["brier_score"] - primary["brier_score"]),
            "average_precision": float(
                metrics["average_precision"] - primary["average_precision"]
            ),
        }
    passed = all(
        abs(record["difference_from_primary"]["auroc"])
        <= float(stability["maximum_absolute_auroc_difference_from_primary"])
        and abs(record["difference_from_primary"]["brier_score"])
        <= float(stability["maximum_absolute_brier_difference_from_primary"])
        for record in records
    )
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass" if passed else "review_required",
        "data_years_read": [2022, 2023],
        "read_2024": False,
        "device": str(device),
        "candidate_id": "C",
        "fixed_epochs": int(stability["fixed_epochs"]),
        "primary_seed": 20261125,
        "primary_raw_2023_metrics": primary,
        "stability_criteria": {
            "maximum_absolute_auroc_difference_from_primary": stability[
                "maximum_absolute_auroc_difference_from_primary"
            ],
            "maximum_absolute_brier_difference_from_primary": stability[
                "maximum_absolute_brier_difference_from_primary"
            ],
        },
        "seed_checks": records,
        "runtime_seconds": time.perf_counter() - started,
        "hashes": {
            "stability_config": sha256(STABILITY_CONFIG),
            "selected_model_decision": sha256(
                GATE2_ARTIFACTS / "selected_model_decision.json"
            ),
            "preprocessor": sha256(GATE2_ARTIFACTS / "preprocessor.joblib"),
            "source_code": sha256(Path(__file__)),
            "data_2022": sha256(DATA_DIR / "natality_2022_harmonised.parquet"),
            "data_2023": sha256(DATA_DIR / "natality_2023_harmonised.parquet"),
        },
    }
    report_path = REPORT_DIR / "seed_stability.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"seed stability status: {report['status']}", flush=True)
    print(f"wrote {report_path.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
