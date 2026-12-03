#!/usr/bin/env python3
"""Build the two thesis figures for the bounded FT-Transformer extension."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "reports" / "figures" / "deep_learning_extension"
RESULT = ROOT / "reports" / "deep_learning_extension" / "exploratory_2024" / "exploratory_2024_results.json"
COMPLETION = ROOT / "reports" / "deep_learning_extension" / "exploratory_2024" / "completion_manifest.json"
AUDIT = ROOT / "reports" / "deep_learning_extension" / "exploratory_2024" / "audit.json"
FREEZE = ROOT / "config" / "ft_transformer_extension_freeze.json"
PROTOCOL = ROOT / "config" / "deep_learning_extension_protocol.json"
HGB_BINS = ROOT / "reports" / "modeling" / "locked_2024_confirmatory" / "calibration_bins.csv"

NAVY = "#17365D"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#B7472A"
GREY = "#666666"
LIGHT_GREY = "#E6E6E6"
PALE_BLUE = "#D9EAF7"
PALE_GREEN = "#DDEFE8"
PALE_ORANGE = "#F9E8BF"
PALE_RED = "#F5DDD5"
WHITE = "#FFFFFF"
BLACK = "#1F1F1F"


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


def set_fill(c: canvas.Canvas, colour: str) -> None:
    c.setFillColor(colour)


def set_stroke(c: canvas.Canvas, colour: str) -> None:
    c.setStrokeColor(colour)


def wrap(text: str, max_width: float, font: str = "Helvetica", size: float = 10) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and stringWidth(candidate, font, size) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines or [""]


def text_box(
    c: canvas.Canvas,
    text: str,
    x: float,
    y: float,
    width: float,
    *,
    font: str = "Helvetica",
    size: float = 10,
    colour: str = BLACK,
    leading: float | None = None,
    align: str = "left",
) -> float:
    leading = leading or size * 1.25
    lines = wrap(text, width, font, size)
    set_fill(c, colour)
    c.setFont(font, size)
    for index, line in enumerate(lines):
        yy = y - index * leading
        if align == "center":
            c.drawCentredString(x + width / 2, yy, line)
        elif align == "right":
            c.drawRightString(x + width, yy, line)
        else:
            c.drawString(x, yy, line)
    return y - len(lines) * leading


def rounded_box(c: canvas.Canvas, x: float, y: float, width: float, height: float, fill: str, stroke: str = NAVY) -> None:
    set_fill(c, fill)
    set_stroke(c, stroke)
    c.setLineWidth(1.2)
    c.roundRect(x, y, width, height, 8, fill=1, stroke=1)


def arrow(c: canvas.Canvas, x1: float, y1: float, x2: float, y2: float, colour: str = NAVY, width: float = 2.2) -> None:
    set_stroke(c, colour)
    set_fill(c, colour)
    c.setLineWidth(width)
    c.line(x1, y1, x2, y2)
    angle = math.atan2(y2 - y1, x2 - x1)
    length = 9
    for delta in (2.55, -2.55):
        c.line(x2, y2, x2 + length * math.cos(angle + delta), y2 + length * math.sin(angle + delta))


def panel_label(c: canvas.Canvas, label: str, heading: str, x: float, y: float) -> None:
    set_fill(c, NAVY)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(x, y, label)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(x + 28, y, heading)


def footer(c: canvas.Canvas, text: str, width: float) -> None:
    set_fill(c, GREY)
    c.setFont("Helvetica", 7.5)
    c.drawString(36, 18, text)
    c.drawRightString(width - 36, 18, "Generated from frozen, audited outputs")


def render_pdf(name: str, size: tuple[float, float], draw: Callable[[canvas.Canvas, float, float], None]) -> Path:
    path = OUTPUT / f"{name}.pdf"
    c = canvas.Canvas(str(path), pagesize=size, pageCompression=1)
    c.setTitle(name)
    draw(c, *size)
    c.showPage()
    c.save()
    return path


@lru_cache(maxsize=1)
def find_pdftocairo() -> str:
    if executable := shutil.which("pdftocairo"):
        return executable
    candidates = list((Path.home() / ".cache/codex-runtimes").glob("**/native/poppler/**/pdftocairo"))
    if not candidates:
        raise FileNotFoundError("pdftocairo was not found")
    return str(candidates[0])


def rasterise(pdf: Path) -> Path:
    stem = pdf.with_suffix("")
    subprocess.run(
        [find_pdftocairo(), "-png", "-singlefile", "-r", "220", str(pdf), str(stem)],
        check=True,
        capture_output=True,
    )
    return stem.with_suffix(".png")


def draw_architecture(c: canvas.Canvas, width: float, height: float) -> None:
    rounded_box(c, 36, 440, width - 72, 36, PALE_RED, RED)
    set_fill(c, RED)
    c.setFont("Helvetica-Bold", 11)
    c.drawCentredString(width / 2, 454, "POST-HOC EXPLORATORY EXTENSION - PRIMARY CONFIRMATORY RESULTS REMAIN UNCHANGED")

    boxes = [
        (35, 236, 205, 158, PALE_BLUE, "Leakage-safe prenatal inputs"),
        (292, 236, 220, 158, PALE_ORANGE, "Feature tokeniser"),
        (565, 236, 220, 158, PALE_GREEN, "FT-Transformer"),
        (838, 236, 225, 158, "#EFE7F2", "Prediction output"),
    ]
    for x, y, w, h, fill, heading in boxes:
        rounded_box(c, x, y, w, h, fill)
        set_fill(c, NAVY)
        c.setFont("Helvetica-Bold", 12)
        c.drawCentredString(x + w / 2, y + h - 25, heading)

    text_box(c, "Maternal age and BMI", 52, 340, 170, size=10, align="center")
    text_box(c, "Pregnancy history and interval", 52, 310, 170, size=10, align="center")
    text_box(c, "Education and chronic conditions", 52, 280, 170, size=10, align="center")

    rounded_box(c, 310, 300, 184, 42, WHITE, ORANGE)
    text_box(c, "Numeric projections", 320, 326, 164, font="Helvetica-Bold", size=9.5, align="center")
    text_box(c, "2022 standardisation", 320, 312, 164, size=8.5, colour=GREY, align="center")
    rounded_box(c, 310, 247, 184, 42, WHITE, ORANGE)
    text_box(c, "Categorical embeddings", 320, 273, 164, font="Helvetica-Bold", size=9.5, align="center")
    text_box(c, "Missing and unknown tokens", 320, 259, 164, size=8.5, colour=GREY, align="center")

    text_box(c, "64-dimensional feature tokens", 588, 345, 174, font="Helvetica-Bold", size=10, align="center")
    text_box(c, "2 attention blocks", 588, 313, 174, size=10, align="center")
    text_box(c, "4 heads | dropout 0.10", 588, 286, 174, size=10, align="center")
    text_box(c, "103,105 parameters", 588, 259, 174, size=9, colour=GREY, align="center")

    text_box(c, "Classification token", 861, 345, 179, font="Helvetica-Bold", size=10, align="center")
    text_box(c, "PTB probability", 861, 313, 179, size=11, align="center")
    text_box(c, "2023 calibration", 861, 280, 179, size=9.5, align="center")
    text_box(c, "Frozen threshold: 0.138007", 861, 255, 179, size=9, colour=GREY, align="center")

    arrow(c, 240, 315, 292, 315)
    arrow(c, 512, 315, 565, 315)
    arrow(c, 785, 315, 838, 315)

    panel_label(c, "A", "Model flow", 36, 416)
    panel_label(c, "B", "Separate temporal controls", 36, 198)

    timeline = [
        (45, 73, 200, 82, PALE_BLUE, "2022", "Train candidates and preprocessing"),
        (300, 73, 200, 82, PALE_ORANGE, "2023", "Select, calibrate and set threshold"),
        (555, 73, 200, 82, PALE_RED, "Extension freeze", "Hash model, code and comparator"),
        (810, 73, 245, 82, PALE_GREEN, "2024", "One exploratory evaluation; no retuning"),
    ]
    for x, y, w, h, fill, heading, body in timeline:
        rounded_box(c, x, y, w, h, fill, RED if heading == "Extension freeze" else NAVY)
        set_fill(c, NAVY if heading != "Extension freeze" else RED)
        c.setFont("Helvetica-Bold", 11)
        c.drawCentredString(x + w / 2, y + h - 25, heading)
        text_box(c, body, x + 12, y + h - 48, w - 24, size=9, align="center")
    arrow(c, 245, 114, 300, 114)
    arrow(c, 500, 114, 555, 114)
    arrow(c, 755, 114, 810, 114, RED, 2.8)
    footer(c, "Bounded prenatal PTB extension; candidate C selected by the frozen 2023 Brier rule", width)


def map_x(value: float, xmin: float, xmax: float, x: float, w: float) -> float:
    return x + (value - xmin) / (xmax - xmin) * w


def difference_axis(
    c: canvas.Canvas,
    *,
    label: str,
    estimate: float,
    lower: float | None,
    upper: float | None,
    xmin: float,
    xmax: float,
    ticks: list[float],
    threshold: float,
    x: float,
    y: float,
    w: float,
    fmt: str,
    threshold_label: str,
) -> None:
    set_fill(c, BLACK)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(x - 126, y + 4, label)
    set_stroke(c, GREY)
    c.setLineWidth(0.8)
    c.line(x, y, x + w, y)
    for tick in ticks:
        px = map_x(tick, xmin, xmax, x, w)
        set_stroke(c, LIGHT_GREY)
        c.line(px, y - 18, px, y + 18)
        set_fill(c, GREY)
        c.setFont("Helvetica", 9)
        c.drawCentredString(px, y - 31, format(tick, fmt))
    zero = map_x(0.0, xmin, xmax, x, w)
    set_stroke(c, GREY)
    c.setLineWidth(1.4)
    c.line(zero, y - 22, zero, y + 22)
    threshold_x = map_x(threshold, xmin, xmax, x, w)
    set_stroke(c, RED)
    c.setDash(4, 3)
    c.setLineWidth(1.1)
    c.line(threshold_x, y - 22, threshold_x, y + 22)
    c.setDash()
    set_fill(c, RED)
    c.setFont("Helvetica", 9)
    c.drawCentredString(threshold_x, y + 29, threshold_label)
    if lower is not None and upper is not None:
        lo = map_x(lower, xmin, xmax, x, w)
        hi = map_x(upper, xmin, xmax, x, w)
        set_stroke(c, BLUE)
        c.setLineWidth(2.4)
        c.line(lo, y, hi, y)
        c.line(lo, y - 5, lo, y + 5)
        c.line(hi, y - 5, hi, y + 5)
    point = map_x(estimate, xmin, xmax, x, w)
    set_fill(c, BLUE)
    set_stroke(c, BLUE)
    c.circle(point, y, 5, fill=1, stroke=1)
    set_fill(c, BLACK)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(x + w + 9, y - 3, format(estimate, fmt))


def draw_comparison(c: canvas.Canvas, width: float, height: float, result: dict[str, Any], hgb_bins: list[dict[str, str]]) -> None:
    panel_label(c, "A", "Paired 2024 differences (FT-Transformer minus HGB)", 35, 870)
    difference_axis(
        c,
        label="AUROC",
        estimate=result["paired_ft_minus_hgb"]["auroc"]["estimate"],
        lower=result["paired_ft_minus_hgb"]["auroc"]["lower"],
        upper=result["paired_ft_minus_hgb"]["auroc"]["upper"],
        xmin=-0.0016,
        xmax=0.0060,
        ticks=[-0.0015, 0.0, 0.0025, 0.0050],
        threshold=0.005,
        x=165,
        y=790,
        w=600,
        fmt="+.4f",
        threshold_label="required +0.005",
    )
    difference_axis(
        c,
        label="Average precision",
        estimate=result["paired_ft_minus_hgb"]["average_precision"],
        lower=None,
        upper=None,
        xmin=-0.003,
        xmax=0.006,
        ticks=[-0.003, 0.0, 0.0025, 0.0050],
        threshold=0.005,
        x=165,
        y=670,
        w=600,
        fmt="+.4f",
        threshold_label="required +0.005",
    )
    difference_axis(
        c,
        label="Brier score",
        estimate=result["paired_ft_minus_hgb"]["brier_score"]["estimate"],
        lower=result["paired_ft_minus_hgb"]["brier_score"]["lower"],
        upper=result["paired_ft_minus_hgb"]["brier_score"]["upper"],
        xmin=-0.00025,
        xmax=0.00025,
        ticks=[-0.0002, 0.0, 0.0002],
        threshold=0.0002,
        x=165,
        y=550,
        w=600,
        fmt="+.5f",
        threshold_label="maximum +0.0002",
    )
    set_fill(c, GREY)
    c.setFont("Helvetica", 10)
    c.drawString(165, 730, "Higher values favour FT-Transformer")
    c.drawString(165, 610, "Higher values favour FT-Transformer; interval not estimated")
    c.drawString(165, 490, "Lower values favour FT-Transformer")
    rounded_box(c, 42, 425, 816, 55, PALE_RED, RED)
    set_fill(c, RED)
    c.setFont("Helvetica-Bold", 12)
    c.drawCentredString(450, 455, "PRACTICAL ADDED-VALUE RULE: NOT MET")
    c.setFont("Helvetica", 10)
    c.drawCentredString(450, 438, "Both discrimination differences favoured HGB; Brier deterioration remained within tolerance")

    panel_label(c, "B", "Calibration on identical 2024 records", 35, 390)
    plot_x, plot_y, plot_w, plot_h = 300, 45, 300, 300
    xmin, xmax = 0.0, 0.24
    for tick in [0.0, 0.05, 0.10, 0.15, 0.20]:
        px = map_x(tick, xmin, xmax, plot_x, plot_w)
        py = map_x(tick, xmin, xmax, plot_y, plot_h)
        set_stroke(c, LIGHT_GREY)
        c.setLineWidth(0.7)
        c.line(px, plot_y, px, plot_y + plot_h)
        c.line(plot_x, py, plot_x + plot_w, py)
        set_fill(c, GREY)
        c.setFont("Helvetica", 9)
        c.drawCentredString(px, plot_y - 15, f"{tick:.2f}")
        c.drawRightString(plot_x - 8, py - 3, f"{tick:.2f}")
    set_stroke(c, GREY)
    c.setDash(5, 4)
    c.setLineWidth(1.2)
    c.line(plot_x, plot_y, plot_x + plot_w, plot_y + plot_h)
    c.setDash()
    c.setFont("Helvetica", 9)
    set_fill(c, GREY)
    c.drawString(plot_x + 205, plot_y + 270, "Ideal calibration")

    ft_bins = result["ft_transformer"]["calibration_bins"]
    series = [
        (hgb_bins, BLUE, "circle"),
        (ft_bins, ORANGE, "square"),
    ]
    for rows, colour, shape in series:
        points: list[tuple[float, float]] = []
        for row in rows:
            predicted = float(row["mean_predicted_risk"])
            observed = float(row["observed_risk"])
            points.append((map_x(predicted, xmin, xmax, plot_x, plot_w), map_x(observed, xmin, xmax, plot_y, plot_h)))
        set_stroke(c, colour)
        c.setLineWidth(1.8)
        for (x1, y1), (x2, y2) in zip(points[:-1], points[1:], strict=True):
            c.line(x1, y1, x2, y2)
        for px, py in points:
            set_fill(c, colour)
            if shape == "square":
                c.rect(px - 3.8, py - 3.8, 7.6, 7.6, fill=1, stroke=0)
            else:
                c.circle(px, py, 4, fill=1, stroke=0)
    set_stroke(c, GREY)
    c.setLineWidth(0.9)
    c.rect(plot_x, plot_y, plot_w, plot_h, fill=0, stroke=1)
    set_fill(c, BLACK)
    c.setFont("Helvetica", 11)
    c.drawCentredString(plot_x + plot_w / 2, 20, "Mean predicted PTB risk")
    c.saveState()
    c.translate(250, plot_y + plot_h / 2)
    c.rotate(90)
    c.drawCentredString(0, 0, "Observed PTB risk")
    c.restoreState()

    set_fill(c, BLUE)
    c.circle(285, 365, 5, fill=1, stroke=0)
    set_fill(c, BLACK)
    c.setFont("Helvetica", 10)
    c.drawString(298, 362, "Frozen HGB (slope 0.9953)")
    set_fill(c, ORANGE)
    c.rect(505, 360, 10, 10, fill=1, stroke=0)
    set_fill(c, BLACK)
    c.drawString(522, 362, "FT-Transformer (slope 0.9938)")
    set_fill(c, GREY)
    c.setFont("Helvetica", 8.5)
    c.drawRightString(width - 24, 14, "Post-hoc exploratory comparison; n = 3,512,780; PTB events = 307,612")


CAPTIONS = {
    "F12_ft_transformer_extension_design": (
        "Figure 12. Bounded FT-Transformer extension design. The same leakage-safe prenatal PTB source fields were converted to numeric and categorical feature tokens, processed by the selected two-block FT-Transformer and mapped to a calibrated probability. Development used 2022, selection, calibration and threshold setting used 2023, and the extension was frozen before one exploratory 2024 evaluation. The primary confirmatory models and findings were not modified."
    ),
    "F13_ft_transformer_comparison": (
        "Figure 13. Post-hoc exploratory comparison of the FT-Transformer with frozen prenatal PTB HGB on identical 2024 records. Panel A reports FT-Transformer-minus-HGB differences against the predeclared practical thresholds; error bars are 95% paired intervals where available. Panel B overlays equal-count calibration bins and the ideal diagonal. The FT-Transformer did not meet the added-value rule and the result does not alter the confirmatory findings."
    ),
}


def main() -> int:
    if OUTPUT.exists() and os.environ.get("REFRESH_FIGURES") != "1":
        raise FileExistsError(f"refusing to overwrite figure release: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    result = read_json(RESULT)
    completion = read_json(COMPLETION)
    audit = read_json(AUDIT)
    if result["status"] != "EXPLORATORY_2024_EVALUATION_COMPLETE":
        raise RuntimeError("exploratory result is incomplete")
    if result["reporting_status"] != "post_hoc_exploratory" or result["post_test_refitting_performed"]:
        raise RuntimeError("extension reporting boundary was not preserved")
    if audit["status"] != "PASS" or not completion["single_run_complete"]:
        raise RuntimeError("extension completion audit has not passed")

    hgb_bins = [
        row for row in read_csv(HGB_BINS)
        if row["analysis_id"] == "ptb_prenatal"
        and row["model_id"] == "ptb_prenatal__histogram_gradient_boosting"
    ]
    if len(hgb_bins) != 10 or len(result["ft_transformer"]["calibration_bins"]) != 10:
        raise RuntimeError("expected ten equal-count calibration bins per model")

    figures = [
        ("F12_ft_transformer_extension_design", (1100, 500), draw_architecture),
        (
            "F13_ft_transformer_comparison",
            (900, 900),
            lambda c, w, h: draw_comparison(c, w, h, result, hgb_bins),
        ),
    ]
    output_paths: list[Path] = []
    for name, size, draw in figures:
        pdf = render_pdf(name, size, draw)
        png = rasterise(pdf)
        output_paths.extend([pdf, png])

    captions_path = OUTPUT / "captions.md"
    captions_path.write_text(
        "# Deep-learning extension figure captions\n\n"
        + "\n\n".join(CAPTIONS[name] for name, _, _ in figures)
        + "\n",
        encoding="utf-8",
    )
    output_paths.append(captions_path)

    figure_data = {
        "F12_ft_transformer_extension_design": {
            "reporting_status": result["reporting_status"],
            "model": read_json(FREEZE)["model"],
            "development_protocol": read_json(PROTOCOL),
        },
        "F13_ft_transformer_comparison": {
            "n": result["n"],
            "events": result["events"],
            "ft_transformer": result["ft_transformer"],
            "frozen_hgb_comparator": result["frozen_hgb_comparator"],
            "paired_ft_minus_hgb": result["paired_ft_minus_hgb"],
            "practical_added_value_criteria": result["practical_added_value_criteria"],
            "practical_added_value_met": result["practical_added_value_met"],
            "hgb_calibration_bins": hgb_bins,
        },
    }
    data_path = OUTPUT / "figure_data.json"
    data_path.write_text(json.dumps(figure_data, indent=2) + "\n", encoding="utf-8")
    output_paths.append(data_path)

    sources = [RESULT, COMPLETION, AUDIT, FREEZE, PROTOCOL, HGB_BINS]
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "reporting_only": True,
        "reporting_status": result["reporting_status"],
        "model_calibration_or_threshold_change_performed": False,
        "source_hashes": {str(path.relative_to(ROOT)): sha256(path) for path in sources},
        "figure_outputs": {str(path.relative_to(ROOT)): sha256(path) for path in output_paths},
        "figure_count": 2,
        "formats_per_figure": ["vector PDF", "220 dpi PNG"],
    }
    manifest_path = OUTPUT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: generated {len(figures)} deep-learning extension figures")
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
