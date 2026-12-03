#!/usr/bin/env python3
"""Compute prespecified 2023-only interpretation outputs for frozen prenatal models."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.modeling.metrics import apply_logistic_recalibration
from src.modeling.preprocessing import configured_columns


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "reports" / "interpretability"
DATA = ROOT / "data" / "interim" / "natality_harmonised" / "natality_2023_harmonised.parquet"
CONFIG_PATH = ROOT / "config" / "model_feature_sets.json"
PROTOCOL_PATH = ROOT / "config" / "locked_confirmatory_evaluation_protocol.json"
SAMPLE_MODULUS = 35
SAMPLE_REMAINDER = 7
PERMUTATION_REPEATS = 5
ALE_BINS = 20
RANDOM_SEED = 20241118


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def final_probability(bundle: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    transformed = bundle["preprocessor"].transform(frame)
    base = bundle["estimator"].predict_proba(transformed)[:, 1]
    calibration = bundle["calibration"]
    return apply_logistic_recalibration(
        base,
        float(calibration["final_intercept"]),
        float(calibration["final_slope"]),
    )


def load_sample(outcome: str, features: list[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    selected = list(dict.fromkeys(["source_row_number", *features, outcome]))
    sampled = (
        pl.scan_parquet(DATA)
        .filter(pl.col(outcome).is_not_null())
        .filter((pl.col("source_row_number") % SAMPLE_MODULUS) == SAMPLE_REMAINDER)
        .select(selected)
        .collect()
        .sort("source_row_number")
    )
    frame = sampled.select(features).to_pandas()
    y = sampled[outcome].to_numpy().astype(np.int8, copy=False)
    row_numbers = sampled["source_row_number"].to_numpy()
    if frame.empty or np.unique(y).size != 2:
        raise ValueError(f"invalid deterministic sample for {outcome}")
    return frame, y, row_numbers


def model_paths(protocol: dict[str, Any], analysis_id: str) -> dict[str, Path]:
    analysis = next(item for item in protocol["analyses"] if item["analysis_id"] == analysis_id)
    return {
        item["model_family"]: ROOT / item["artifact"]
        for item in analysis["models"]
        if item["model_family"] in {"histogram_gradient_boosting", "explainable_boosting_machine"}
    }


def ebm_rows(analysis_id: str, outcome: str, bundle: dict[str, Any], frame: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    estimator = bundle["estimator"]
    importances = estimator.term_importances()
    importance_rows = [
        {
            "analysis_id": analysis_id,
            "outcome": outcome.upper(),
            "term": term,
            "importance_mean_absolute_log_odds": float(value),
        }
        for term, value in zip(estimator.term_names_, importances, strict=True)
    ]

    explanation = estimator.explain_global()
    function_rows: list[dict[str, Any]] = []
    for feature in ("maternal_age", "prepregnancy_bmi"):
        index = estimator.term_names_.index(feature)
        data = explanation.data(index)
        edges = np.asarray(data["names"], dtype=float)
        scores = np.asarray(data["scores"], dtype=float)
        lower = np.asarray(data["lower_bounds"], dtype=float)
        upper = np.asarray(data["upper_bounds"], dtype=float)
        if edges.size != scores.size + 1:
            raise ValueError(f"unexpected EBM continuous term shape for {analysis_id}/{feature}")
        observed = pd.to_numeric(frame[feature], errors="coerce").to_numpy(dtype=float)
        observed = observed[np.isfinite(observed)]
        counts, _ = np.histogram(observed, bins=edges)
        for bin_index, (left, right, score, lo, hi, count) in enumerate(
            zip(edges[:-1], edges[1:], scores, lower, upper, counts, strict=True), start=1
        ):
            function_rows.append(
                {
                    "analysis_id": analysis_id,
                    "outcome": outcome.upper(),
                    "feature": feature,
                    "bin": bin_index,
                    "lower_edge": float(left),
                    "upper_edge": float(right),
                    "midpoint": float((left + right) / 2),
                    "log_odds_contribution": float(score),
                    "internal_lower_bound": float(lo),
                    "internal_upper_bound": float(hi),
                    "sample_n": int(count),
                }
            )
    return importance_rows, function_rows


def permutation_rows(
    analysis_id: str,
    outcome: str,
    bundle: dict[str, Any],
    frame: pd.DataFrame,
    y: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    baseline = final_probability(bundle, frame)
    baseline_auc = float(roc_auc_score(y, baseline))
    baseline_brier = float(brier_score_loss(y, baseline))
    rows: list[dict[str, Any]] = []
    for feature_index, feature in enumerate(frame.columns):
        original = frame[feature].to_numpy(copy=True)
        for repeat in range(1, PERMUTATION_REPEATS + 1):
            rng = np.random.default_rng(RANDOM_SEED + feature_index * 100 + repeat)
            permuted = frame.copy()
            permuted[feature] = original[rng.permutation(original.size)]
            probability = final_probability(bundle, permuted)
            permuted_auc = float(roc_auc_score(y, probability))
            permuted_brier = float(brier_score_loss(y, probability))
            rows.append(
                {
                    "analysis_id": analysis_id,
                    "outcome": outcome.upper(),
                    "feature": feature,
                    "repeat": repeat,
                    "baseline_auroc": baseline_auc,
                    "permuted_auroc": permuted_auc,
                    "auroc_decrease": baseline_auc - permuted_auc,
                    "baseline_brier_score": baseline_brier,
                    "permuted_brier_score": permuted_brier,
                    "brier_increase": permuted_brier - baseline_brier,
                }
            )
    return rows, {"baseline_auroc": baseline_auc, "baseline_brier_score": baseline_brier}


def ale_rows(
    analysis_id: str,
    outcome: str,
    bundle: dict[str, Any],
    frame: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for feature in ("maternal_age", "prepregnancy_bmi"):
        numeric = pd.to_numeric(frame[feature], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(numeric)
        quantiles = np.linspace(0, 1, ALE_BINS + 1)
        edges = np.unique(np.quantile(numeric[valid], quantiles))
        if edges.size < 5:
            raise ValueError(f"insufficient unique ALE edges for {feature}")
        local_effects: list[float] = []
        counts: list[int] = []
        bounds: list[tuple[float, float]] = []
        for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            if index == edges.size - 2:
                mask = valid & (numeric >= lower) & (numeric <= upper)
            else:
                mask = valid & (numeric >= lower) & (numeric < upper)
            positions = np.flatnonzero(mask)
            if positions.size == 0:
                continue
            subset = frame.iloc[positions].copy()
            low = subset.copy()
            high = subset.copy()
            low[feature] = lower
            high[feature] = upper
            effect = final_probability(bundle, high) - final_probability(bundle, low)
            local_effects.append(float(np.mean(effect)))
            counts.append(int(positions.size))
            bounds.append((float(lower), float(upper)))
        local = np.asarray(local_effects)
        count_array = np.asarray(counts, dtype=float)
        accumulated_midpoint = np.cumsum(local) - 0.5 * local
        centered = accumulated_midpoint - np.average(accumulated_midpoint, weights=count_array)
        for bin_index, ((lower, upper), count, local_value, raw_value, centered_value) in enumerate(
            zip(bounds, counts, local, accumulated_midpoint, centered, strict=True), start=1
        ):
            rows.append(
                {
                    "analysis_id": analysis_id,
                    "outcome": outcome.upper(),
                    "feature": feature,
                    "bin": bin_index,
                    "lower_edge": lower,
                    "upper_edge": upper,
                    "midpoint": (lower + upper) / 2,
                    "sample_n": count,
                    "mean_local_probability_change": float(local_value),
                    "accumulated_probability_change": float(raw_value),
                    "centered_ale_probability_change": float(centered_value),
                }
            )
    return rows


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite interpretation release: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    pd.options.mode.copy_on_write = True

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    analyses = [("ptb_prenatal", "ptb"), ("lbw_prenatal", "lbw")]
    importance_all: list[dict[str, Any]] = []
    functions_all: list[dict[str, Any]] = []
    permutation_all: list[dict[str, Any]] = []
    ale_all: list[dict[str, Any]] = []
    sample_summary: list[dict[str, Any]] = []
    source_paths = [CONFIG_PATH, PROTOCOL_PATH, DATA]

    for analysis_id, outcome in analyses:
        print(f"loading deterministic 2023 sample for {analysis_id}", flush=True)
        paths = model_paths(protocol, analysis_id)
        source_paths.extend(paths.values())
        hgb_bundle = joblib.load(paths["histogram_gradient_boosting"])
        ebm_bundle = joblib.load(paths["explainable_boosting_machine"])
        features = list(configured_columns(config, "prenatal_baseline").all)
        frame, y, row_numbers = load_sample(outcome, features)
        if hgb_bundle["fitted_on_year"] != 2022 or hgb_bundle["selected_on_year"] != 2023:
            raise ValueError(f"unexpected HGB temporal provenance for {analysis_id}")
        if ebm_bundle["fitted_on_year"] != 2022 or ebm_bundle["selected_on_year"] != 2023:
            raise ValueError(f"unexpected EBM temporal provenance for {analysis_id}")

        importance, functions = ebm_rows(analysis_id, outcome, ebm_bundle, frame)
        importance_all.extend(importance)
        functions_all.extend(functions)
        print(f"computing permutation importance for {analysis_id} ({len(frame):,} rows)", flush=True)
        permutation, baseline = permutation_rows(analysis_id, outcome, hgb_bundle, frame, y)
        permutation_all.extend(permutation)
        print(f"computing ALE for {analysis_id}", flush=True)
        ale_all.extend(ale_rows(analysis_id, outcome, hgb_bundle, frame))
        sample_summary.append(
            {
                "analysis_id": analysis_id,
                "outcome": outcome.upper(),
                "sample_method": f"source_row_number modulo {SAMPLE_MODULUS} equals {SAMPLE_REMAINDER}",
                "sample_n": int(len(frame)),
                "events": int(y.sum()),
                "prevalence": float(y.mean()),
                "minimum_source_row_number": int(row_numbers.min()),
                "maximum_source_row_number": int(row_numbers.max()),
                **baseline,
            }
        )

    outputs = {
        "ebm_term_importance.csv": importance_all,
        "ebm_feature_functions.csv": functions_all,
        "hgb_permutation_importance_2023.csv": permutation_all,
        "hgb_ale_2023.csv": ale_all,
        "interpretability_sample_summary.csv": sample_summary,
    }
    for name, rows in outputs.items():
        write_csv(OUTPUT / name, rows)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "scope": "Post-freeze interpretation using 2023 only",
        "locked_2024_outcomes_used": False,
        "model_calibration_or_threshold_change_performed": False,
        "sampling": {
            "method": "deterministic systematic sample by source row number",
            "modulus": SAMPLE_MODULUS,
            "remainder": SAMPLE_REMAINDER,
            "random_seed_for_permutations": RANDOM_SEED,
            "permutation_repeats": PERMUTATION_REPEATS,
            "ale_requested_bins": ALE_BINS,
        },
        "interpretation_boundaries": [
            "Importance and ALE describe the fitted model, not causal effects or modifiable risk factors.",
            "Permutation importance was calculated on a deterministic 2023 sample, not on locked 2024 outcomes.",
            "Correlated predictors can share or mask permutation importance.",
            "ALE is reported on the final calibrated probability scale and is centered at zero.",
            "EBM feature functions are additive log-odds contributions; internal bounds are not inferential confidence intervals.",
        ],
        "source_hashes": {str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
        "output_hashes": {str((OUTPUT / name).relative_to(ROOT)): sha256(OUTPUT / name) for name in outputs},
    }
    (OUTPUT / "interpretability_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: wrote {len(outputs)} interpretation outputs")
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
