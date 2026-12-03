#!/usr/bin/env python3
"""Build ROC, precision-recall and confusion-matrix figures from frozen 2024 models.

The script is reporting-only. It verifies the locked data and model hashes, applies the
already-frozen preprocessing, calibration maps and thresholds, and refuses to continue
if recomputed aggregate metrics or confusion counts differ from the audited outputs.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl
from reportlab.pdfgen import canvas
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.modeling.locked_confirmatory_evaluation import final_probabilities
from src.modeling.metrics import threshold_metrics
from src.modeling.preprocessing import configured_columns


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "config" / "locked_confirmatory_evaluation_protocol.json"
FEATURES = ROOT / "config" / "model_feature_sets.json"
DATA = ROOT / "data" / "interim" / "natality_harmonised" / "natality_2024_harmonised.parquet"
LOCKED = ROOT / "reports" / "modeling" / "locked_2024_confirmatory"
OUTPUT = ROOT / "reports" / "figures" / "principal_prediction"

NAVY = "#17365D"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREY = "#666666"
LIGHT_GREY = "#E6E6E6"
PALE_BLUE = "#E7F1F8"
PALE_GREEN = "#DDEFE8"
PALE_ORANGE = "#F9E8BF"
BLACK = "#1F1F1F"
WHITE = "#FFFFFF"

STYLE = {
    "logistic_l2": (GREY, "Regularised logistic regression"),
    "histogram_gradient_boosting": (BLUE, "Histogram gradient boosting"),
    "explainable_boosting_machine": (ORANGE, "Explainable Boosting Machine"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sampled(x: np.ndarray, y: np.ndarray, maximum: int = 1400) -> tuple[np.ndarray, np.ndarray]:
    if x.size <= maximum:
        return x, y
    index = np.unique(np.linspace(0, x.size - 1, maximum, dtype=int))
    return x[index], y[index]


def verify_inputs(protocol: dict[str, Any]) -> dict[str, str]:
    completion = read_json(LOCKED / "completion_audit.json")
    if completion.get("status") != "LOCKED_2024_EVALUATION_COMPLETE":
        raise ValueError("locked completion audit is not complete")
    expected_data = completion["harmonised_data"]["sha256"]
    actual_data = sha256(DATA)
    if actual_data != expected_data:
        raise ValueError("2024 harmonised data hash differs from the completion audit")
    hashes = {"data": actual_data, "protocol": sha256(PROTOCOL), "features": sha256(FEATURES)}
    for analysis in protocol["analyses"]:
        if analysis["analysis_id"] not in {"ptb_prenatal", "lbw_prenatal"}:
            continue
        for model in analysis["models"]:
            if model["model_family"] not in STYLE:
                continue
            path = ROOT / model["artifact"]
            actual = sha256(path)
            if actual != model["sha256"]:
                raise ValueError(f"frozen artifact hash mismatch: {model['model_id']}")
            hashes[model["model_id"]] = actual
    return hashes


def compute_curves() -> tuple[dict[str, Any], dict[str, dict[str, float | int]], dict[str, str]]:
    protocol = read_json(PROTOCOL)
    feature_config = read_json(FEATURES)
    hashes = verify_inputs(protocol)
    overall = read_csv(LOCKED / "overall_metrics.csv")
    threshold_rows = read_csv(LOCKED / "threshold_metrics.csv")
    curves: dict[str, Any] = {}
    confusion: dict[str, dict[str, float | int]] = {}

    for analysis in protocol["analyses"]:
        analysis_id = analysis["analysis_id"]
        if analysis_id not in {"ptb_prenatal", "lbw_prenatal"}:
            continue
        outcome = analysis["outcome"]
        features = list(configured_columns(feature_config, analysis["feature_set"]).all)
        frame = (
            pl.scan_parquet(DATA)
            .filter(pl.col(outcome).is_not_null())
            .select([*features, outcome])
            .collect()
            .to_pandas()
        )
        y = frame[outcome].to_numpy(dtype=np.int8)
        X = frame.loc[:, features]
        curves[analysis_id] = {"prevalence": float(y.mean()), "models": {}}

        for model in analysis["models"]:
            family = model["model_family"]
            if family not in STYLE:
                continue
            bundle = joblib.load(ROOT / model["artifact"])
            probability = final_probabilities(bundle, X)
            auc_value = float(roc_auc_score(y, probability))
            ap_value = float(average_precision_score(y, probability))
            frozen = next(row for row in overall if row["model_id"] == model["model_id"])
            if abs(auc_value - float(frozen["auroc"])) > 1e-10:
                raise ValueError(f"AUROC mismatch for {model['model_id']}")
            if abs(ap_value - float(frozen["average_precision"])) > 1e-10:
                raise ValueError(f"average-precision mismatch for {model['model_id']}")
            fpr, tpr, _ = roc_curve(y, probability, drop_intermediate=True)
            precision, recall, _ = precision_recall_curve(y, probability, drop_intermediate=True)
            fpr, tpr = sampled(fpr, tpr)
            recall, precision = sampled(recall, precision)
            curves[analysis_id]["models"][family] = {
                "fpr": fpr,
                "tpr": tpr,
                "recall": recall,
                "precision": precision,
                "auroc": auc_value,
                "average_precision": ap_value,
            }

            if model["model_id"] == analysis["primary_model_id"]:
                threshold = float(analysis["threshold"]["fixed_probability"])
                observed = threshold_metrics(y, probability, threshold)
                frozen_threshold = next(row for row in threshold_rows if row["model_id"] == model["model_id"])
                for key in ("true_positive", "false_positive", "true_negative", "false_negative"):
                    if int(observed[key]) != int(frozen_threshold[key]):
                        raise ValueError(f"confusion-count mismatch for {analysis_id}: {key}")
                confusion[analysis_id] = observed
            del bundle, probability
            gc.collect()
        del frame, X, y
        gc.collect()
    return curves, confusion, hashes


def colour(hex_value: str):
    from reportlab.lib.colors import HexColor

    return HexColor(hex_value)


def draw_text(c: canvas.Canvas, text: str, x: float, y: float, size: float = 9, bold: bool = False, align: str = "left") -> None:
    c.setFillColor(colour(BLACK))
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    if align == "center":
        c.drawCentredString(x, y, text)
    elif align == "right":
        c.drawRightString(x, y, text)
    else:
        c.drawString(x, y, text)


def draw_curve_panel(
    c: canvas.Canvas,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    data: dict[str, Any],
    kind: str,
) -> None:
    left, bottom, right, top = 42, 34, 12, 30
    px, py = x + left, y + bottom
    pw, ph = width - left - right, height - bottom - top
    c.setStrokeColor(colour(GREY)); c.setLineWidth(0.7)
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx, gy = px + value * pw, py + value * ph
        c.setStrokeColor(colour(LIGHT_GREY)); c.line(gx, py, gx, py + ph); c.line(px, gy, px + pw, gy)
        draw_text(c, f"{value:.2f}", gx, py - 13, 7.5, align="center")
        draw_text(c, f"{value:.2f}", px - 7, gy - 2.5, 7.5, align="right")
    c.setStrokeColor(colour(GREY)); c.rect(px, py, pw, ph, fill=0, stroke=1)
    draw_text(c, title, x + width / 2, y + height - 14, 10.5, bold=True, align="center")
    draw_text(c, "False-positive rate" if kind == "roc" else "Recall", px + pw / 2, y + 5, 8.5, align="center")
    c.saveState(); c.translate(x + 10, py + ph / 2); c.rotate(90)
    draw_text(c, "True-positive rate" if kind == "roc" else "Precision", 0, 0, 8.5, align="center")
    c.restoreState()
    if kind == "roc":
        c.setStrokeColor(colour(GREY)); c.setDash(3, 3); c.line(px, py, px + pw, py + ph); c.setDash()
    else:
        baseline = data["prevalence"]
        c.setStrokeColor(colour(GREY)); c.setDash(3, 3); c.line(px, py + baseline * ph, px + pw, py + baseline * ph); c.setDash()

    legend_y = py + ph - 12
    for family in ("logistic_l2", "explainable_boosting_machine", "histogram_gradient_boosting"):
        model = data["models"][family]
        line_colour, label = STYLE[family]
        xx = model["fpr"] if kind == "roc" else model["recall"]
        yy = model["tpr"] if kind == "roc" else model["precision"]
        path = c.beginPath(); path.moveTo(px + float(xx[0]) * pw, py + float(yy[0]) * ph)
        for xv, yv in zip(xx[1:], yy[1:]):
            path.lineTo(px + float(xv) * pw, py + float(yv) * ph)
        c.setStrokeColor(colour(line_colour)); c.setLineWidth(1.7); c.drawPath(path, fill=0, stroke=1)
        c.setStrokeColor(colour(line_colour)); c.setLineWidth(2); c.line(px + 8, legend_y, px + 25, legend_y)
        metric = model["auroc"] if kind == "roc" else model["average_precision"]
        draw_text(c, f"{label} ({metric:.3f})", px + 30, legend_y - 3, 7.3)
        legend_y -= 12


def render_curves(curves: dict[str, Any]) -> Path:
    path = OUTPUT / "F14_principal_roc_precision_recall.pdf"
    width, height = 780, 620
    c = canvas.Canvas(str(path), pagesize=(width, height), pageCompression=1)
    c.setTitle("Principal prenatal ROC and precision-recall curves")
    c.setFillColor(colour(NAVY)); c.setFont("Helvetica-Bold", 16)
    c.drawString(44, height - 34, "Principal prenatal discrimination curves - locked 2024")
    draw_text(c, "All curves were recomputed from frozen models on identical outcome-specific records; legend values are AUROC or average precision.", 44, height - 51, 8)
    panel_w, panel_h = 350, 245
    draw_curve_panel(c, 40, 315, panel_w, panel_h, "A  PTB: ROC", curves["ptb_prenatal"], "roc")
    draw_curve_panel(c, 405, 315, panel_w, panel_h, "B  LBW: ROC", curves["lbw_prenatal"], "roc")
    draw_curve_panel(c, 40, 48, panel_w, panel_h, "C  PTB: precision-recall", curves["ptb_prenatal"], "pr")
    draw_curve_panel(c, 405, 48, panel_w, panel_h, "D  LBW: precision-recall", curves["lbw_prenatal"], "pr")
    draw_text(c, "Dashed lines show chance ROC or outcome prevalence for precision-recall.", 44, 18, 7.5)
    draw_text(c, "Generated from frozen audited outputs", width - 44, 18, 7.5, align="right")
    c.showPage(); c.save()
    return path


def draw_confusion_panel(c: canvas.Canvas, x: float, y: float, title: str, values: dict[str, float | int]) -> None:
    cell_w, cell_h = 128, 72
    grid_x, grid_y = x + 90, y + 42
    draw_text(c, title, x + 218, y + 236, 11, bold=True, align="center")
    draw_text(c, f"Frozen threshold = {float(values['threshold']):.4f}", x + 218, y + 220, 8, align="center")
    draw_text(c, "Predicted non-event", grid_x + cell_w / 2, grid_y + 2 * cell_h + 12, 8, bold=True, align="center")
    draw_text(c, "Predicted event", grid_x + 1.5 * cell_w, grid_y + 2 * cell_h + 12, 8, bold=True, align="center")
    rows = [
        ("Actual event", int(values["false_negative"]), int(values["true_positive"]), PALE_ORANGE, PALE_GREEN),
        ("Actual non-event", int(values["true_negative"]), int(values["false_positive"]), PALE_GREEN, PALE_ORANGE),
    ]
    for row_index, (label, left_count, right_count, left_colour, right_colour) in enumerate(rows):
        yy = grid_y + (1 - row_index) * cell_h
        total = left_count + right_count
        draw_text(c, label, grid_x - 12, yy + cell_h / 2 - 3, 8, bold=True, align="right")
        for col_index, (count, fill) in enumerate(((left_count, left_colour), (right_count, right_colour))):
            xx = grid_x + col_index * cell_w
            c.setFillColor(colour(fill)); c.setStrokeColor(colour(GREY)); c.rect(xx, yy, cell_w, cell_h, fill=1, stroke=1)
            draw_text(c, f"{count:,}", xx + cell_w / 2, yy + 41, 12, bold=True, align="center")
            draw_text(c, f"{100 * count / total:.1f}% of actual class", xx + cell_w / 2, yy + 23, 7.5, align="center")


def render_confusion(confusion: dict[str, dict[str, float | int]]) -> Path:
    path = OUTPUT / "F15_principal_confusion_matrices.pdf"
    width, height = 780, 360
    c = canvas.Canvas(str(path), pagesize=(width, height), pageCompression=1)
    c.setTitle("Primary prenatal HGB confusion matrices")
    c.setFillColor(colour(NAVY)); c.setFont("Helvetica-Bold", 16)
    c.drawString(44, height - 34, "Primary prenatal HGB confusion matrices - locked 2024")
    draw_text(c, "Counts use the thresholds selected in 2023 and applied unchanged in 2024; percentages are calculated within actual-outcome rows.", 44, height - 51, 8)
    draw_confusion_panel(c, 20, 50, "A  Preterm birth", confusion["ptb_prenatal"])
    draw_confusion_panel(c, 400, 50, "B  Low birthweight", confusion["lbw_prenatal"])
    draw_text(c, "Green cells are correct classifications; orange cells are errors.", 44, 18, 7.5)
    draw_text(c, "Generated from frozen audited outputs", width - 44, 18, 7.5, align="right")
    c.showPage(); c.save()
    return path


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    curves, confusion, hashes = compute_curves()
    curve_path = render_curves(curves)
    confusion_path = render_confusion(confusion)
    audit = {
        "status": "PASS",
        "reporting_only": True,
        "post_test_refitting_performed": False,
        "model_calibration_or_threshold_changed": False,
        "input_hashes": hashes,
        "outputs": {
            curve_path.name: sha256(curve_path),
            confusion_path.name: sha256(confusion_path),
        },
        "confusion_counts": confusion,
        "curve_metrics": {
            analysis_id: {
                family: {
                    "auroc": values["auroc"],
                    "average_precision": values["average_precision"],
                }
                for family, values in analysis["models"].items()
            }
            for analysis_id, analysis in curves.items()
        },
    }
    (OUTPUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "outputs": list(audit["outputs"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
