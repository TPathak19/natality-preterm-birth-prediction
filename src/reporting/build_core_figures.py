#!/usr/bin/env python3
"""Generate the eight essential Phase B thesis figures from frozen evidence."""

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
LOCKED = ROOT / "reports" / "modeling" / "locked_2024_confirmatory"
OUTPUT = ROOT / "reports" / "figures" / "core"
PROTOCOL = ROOT / "config" / "locked_confirmatory_evaluation_protocol.json"
FEATURES = ROOT / "config" / "model_feature_sets.json"
MATRIX = ROOT / "config" / "confirmatory_analysis_matrix.json"
COHORT = ROOT / "reports" / "tables" / "cohort_flow_2022_2024.csv"
SELECTION = ROOT / "reports" / "modeling" / "confirmatory" / "model_family_comparison_2023.csv"
THESIS_TABLES = ROOT / "reports" / "thesis_tables"

NAVY = "#17365D"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
RED = "#B7472A"
GREY = "#666666"
LIGHT_GREY = "#E6E6E6"
PALE_BLUE = "#D9EAF7"
PALE_GREEN = "#DDEFE8"
PALE_ORANGE = "#F9E8BF"
WHITE = "#FFFFFF"
BLACK = "#1F1F1F"

MODEL_STYLE = {
    "logistic_l2": (GREY, "circle", "Regularised logistic regression"),
    "histogram_gradient_boosting": (BLUE, "circle", "Histogram gradient boosting"),
    "explainable_boosting_machine": (ORANGE, "circle", "Explainable Boosting Machine"),
    "spline_logistic_sensitivity": (PURPLE, "diamond", "Spline-logistic sensitivity"),
}

ANALYSIS_LABEL = {
    "ptb_prenatal": "PTB - prenatal",
    "ptb_extended": "PTB - extended pregnancy",
    "ptb_retrospective": "PTB - retrospective benchmark",
    "lbw_prenatal": "LBW - prenatal",
    "lbw_extended": "LBW - extended pregnancy",
    "lbw_retrospective": "LBW - retrospective benchmark",
    "lbw_term_prenatal_sensitivity": "Term-birth LBW sensitivity",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def set_fill(c: canvas.Canvas, colour: str) -> None:
    c.setFillColor(colour)


def set_stroke(c: canvas.Canvas, colour: str) -> None:
    c.setStrokeColor(colour)


def wrap(text: str, max_width: float, font: str = "Helvetica", size: float = 9) -> list[str]:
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
    size: float = 9,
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


def title(c: canvas.Canvas, heading: str, subtitle: str, width: float) -> None:
    set_fill(c, NAVY)
    c.setFont("Helvetica-Bold", 17)
    c.drawString(42, c._pagesize[1] - 38, heading)
    text_box(c, subtitle, 42, c._pagesize[1] - 56, width - 84, size=9, colour=GREY)
    set_stroke(c, NAVY)
    c.setLineWidth(1)
    c.line(42, c._pagesize[1] - 72, width - 42, c._pagesize[1] - 72)


def footer(c: canvas.Canvas, text: str, width: float) -> None:
    set_fill(c, GREY)
    c.setFont("Helvetica", 7.5)
    c.drawString(42, 22, text)
    c.drawRightString(width - 42, 22, "Generated from frozen project outputs")


def panel_label(c: canvas.Canvas, label: str, x: float, y: float) -> None:
    set_fill(c, NAVY)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(x, y, label)


def arrow(c: canvas.Canvas, x1: float, y1: float, x2: float, y2: float, colour: str = NAVY, width: float = 2) -> None:
    set_stroke(c, colour)
    set_fill(c, colour)
    c.setLineWidth(width)
    c.line(x1, y1, x2, y2)
    angle = math.atan2(y2 - y1, x2 - x1)
    length = 9
    for delta in (2.55, -2.55):
        c.line(x2, y2, x2 + length * math.cos(angle + delta), y2 + length * math.sin(angle + delta))


def rounded_box(c: canvas.Canvas, x: float, y: float, w: float, h: float, fill: str, stroke: str = NAVY) -> None:
    set_fill(c, fill)
    set_stroke(c, stroke)
    c.setLineWidth(1.1)
    c.roundRect(x, y, w, h, 7, fill=1, stroke=1)


def marker(c: canvas.Canvas, x: float, y: float, colour: str, shape: str = "circle", radius: float = 4.5, hollow: bool = False) -> None:
    set_stroke(c, colour)
    set_fill(c, WHITE if hollow else colour)
    c.setLineWidth(1.3)
    if shape == "diamond":
        path = c.beginPath()
        path.moveTo(x, y + radius)
        path.lineTo(x + radius, y)
        path.lineTo(x, y - radius)
        path.lineTo(x - radius, y)
        path.close()
        c.drawPath(path, fill=1, stroke=1)
    elif shape == "square":
        c.rect(x - radius, y - radius, radius * 2, radius * 2, fill=1, stroke=1)
    else:
        c.circle(x, y, radius, fill=1, stroke=1)


def axis(c: canvas.Canvas, x: float, y: float, w: float, h: float, xmin: float, xmax: float, ticks: list[float], label: str, fmt: str = ".2f") -> Callable[[float], float]:
    set_stroke(c, GREY)
    c.setLineWidth(0.7)
    c.line(x, y, x + w, y)
    for value in ticks:
        px = x + (value - xmin) / (xmax - xmin) * w
        set_stroke(c, LIGHT_GREY)
        c.line(px, y, px, y + h)
        set_stroke(c, GREY)
        c.line(px, y - 3, px, y)
        set_fill(c, GREY)
        c.setFont("Helvetica", 8.5)
        c.drawCentredString(px, y - 13, format(value, fmt))
    set_fill(c, BLACK)
    c.setFont("Helvetica", 9.5)
    c.drawCentredString(x + w / 2, y - 28, label)
    return lambda value: x + (value - xmin) / (xmax - xmin) * w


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
    if configured := os.environ.get("PDFTOCAIRO"):
        return configured
    if executable := shutil.which("pdftocairo"):
        return executable
    candidates = list((Path.home() / ".cache/codex-runtimes").glob("**/native/poppler/**/pdftocairo"))
    if not candidates:
        raise FileNotFoundError("pdftocairo was not found; set PDFTOCAIRO")
    return str(candidates[0])


def rasterise(pdf: Path) -> Path:
    output_stem = pdf.with_suffix("")
    command = [find_pdftocairo(), "-png", "-singlefile", "-r", "220", str(pdf), str(output_stem)]
    subprocess.run(command, check=True, capture_output=True)
    return output_stem.with_suffix(".png")


def draw_f1(c: canvas.Canvas, width: float, height: float) -> None:
    # Thesis-ready diagram: the document caption supplies the figure number and
    # explanatory title, so the graphic contains only analytical content.
    boxes = [
        (30, 105, 180, 130, PALE_BLUE, "2022 - Development", "Fit preprocessing and candidate models", "No later-year data used"),
        (300, 105, 180, 130, PALE_ORANGE, "2023 - Selection", "Select model family, calibration and thresholds", "Not an untouched test set"),
        (570, 105, 180, 130, PALE_GREEN, "2024 - Locked test", "Evaluate once: CIs, calibration, thresholds and subgroups", "No post-test refitting"),
    ]
    for x, y, w, h, fill, heading, body, note in boxes:
        rounded_box(c, x, y, w, h, fill)
        set_fill(c, NAVY)
        c.setFont("Helvetica-Bold", 13)
        c.drawCentredString(x + w / 2, y + h - 25, heading)
        text_box(c, body, x + 14, y + h - 55, w - 28, size=10.2, leading=12.5, align="center")
        text_box(c, note, x + 14, y + 30, w - 28, font="Helvetica-Oblique", size=9, colour="#4F4F4F", align="center")
    arrow(c, 210, 170, 300, 170)
    set_stroke(c, RED)
    c.setLineWidth(2)
    c.line(525, 88, 525, 244)
    arrow(c, 480, 170, 570, 170, RED, 3)
    set_fill(c, RED)
    c.setFont("Helvetica-Bold", 8.5)
    c.drawCentredString(525, 266, "ANALYSIS FROZEN")
    c.setFont("Helvetica-Bold", 7)
    c.drawCentredString(525, 254, "NO POST-TEST CHANGES")
    rounded_box(c, 150, 25, 480, 45, "#F3F3F3", GREY)
    text_box(c, "US-resident singleton births | Outcomes: PTB (primary) and LBW (secondary)", 165, 52, 450, size=9.2, align="center")


def draw_f2(c: canvas.Canvas, width: float, height: float, rows: list[dict[str, str]]) -> None:
    # The thesis caption supplies the figure number and explanatory title.  Keep
    # the graphic itself focused on the cohort counts so its text remains
    # legible when it is placed at text width on a portrait A4 page.
    years = [2022, 2023, 2024]
    y_positions = [332, 202, 72]
    for year, y in zip(years, y_positions, strict=True):
        year_rows = [row for row in rows if int(row["year"]) == year]
        lookup = {(row["outcome"], int(row["stage_order"])): row for row in year_rows}
        all_n = int(lookup[("PTB", 1)]["included_n"])
        resident = int(lookup[("PTB", 2)]["included_n"])
        singleton = int(lookup[("PTB", 3)]["included_n"])
        ptb = int(lookup[("PTB", 4)]["included_n"])
        lbw = int(lookup[("LBW", 4)]["included_n"])
        set_fill(c, NAVY)
        c.setFont("Helvetica-Bold", 15)
        c.drawString(18, y + 25, str(year))
        stages = [
            (78, all_n, "Archive births"),
            (298, resident, "US residents"),
            (518, singleton, "Singleton residents"),
        ]
        for x, count, label in stages:
            rounded_box(c, x, y, 142, 62, PALE_BLUE)
            set_fill(c, NAVY)
            c.setFont("Helvetica-Bold", 14)
            c.drawCentredString(x + 71, y + 36, f"{count:,}")
            c.setFont("Helvetica", 11)
            c.drawCentredString(x + 71, y + 17, label)
        arrow(c, 220, y + 31, 298, y + 31, GREY, 1.7)
        arrow(c, 440, y + 31, 518, y + 31, GREY, 1.7)
        excluded_res = all_n - resident
        excluded_mult = resident - singleton
        set_fill(c, GREY)
        c.setFont("Helvetica-Bold", 9.5)
        c.drawCentredString(259, y + 52, f"{excluded_res:,} excluded")
        c.setFont("Helvetica", 8.5)
        c.drawCentredString(259, y + 41, "Non-US residence")
        c.setFont("Helvetica-Bold", 9.5)
        c.drawCentredString(479, y + 52, f"{excluded_mult:,} excluded")
        c.setFont("Helvetica", 8.5)
        c.drawCentredString(479, y + 41, "Multiple birth")
        arrow(c, 660, y + 40, 695, y + 58, BLUE, 1.7)
        arrow(c, 660, y + 22, 695, y + 4, GREEN, 1.7)
        rounded_box(c, 695, y + 36, 225, 50, "#E5F1F8", BLUE)
        rounded_box(c, 695, y - 24, 225, 50, "#E3F2EC", GREEN)
        set_fill(c, BLUE)
        c.setFont("Helvetica-Bold", 12.5)
        c.drawCentredString(807.5, y + 65, f"PTB eligible: {ptb:,}")
        c.setFont("Helvetica", 10)
        c.drawCentredString(807.5, y + 49, f"Missing PTB outcome: {singleton - ptb:,}")
        set_fill(c, GREEN)
        c.setFont("Helvetica-Bold", 12.5)
        c.drawCentredString(807.5, y + 5, f"LBW eligible: {lbw:,}")
        c.setFont("Helvetica", 10)
        c.drawCentredString(807.5, y - 11, f"Missing LBW outcome: {singleton - lbw:,}")


def pretty_feature(name: str) -> str:
    labels = {
        "maternal_age": "Maternal age",
        "prepregnancy_bmi": "Pre-pregnancy BMI",
        "interpregnancy_interval_months": "Interpregnancy interval (months)",
        "maternal_education": "Maternal education",
        "live_birth_order": "Live-birth order",
        "interpregnancy_interval_status": "Interpregnancy interval status",
        "prepregnancy_diabetes": "Pre-pregnancy diabetes",
        "prepregnancy_hypertension": "Pre-pregnancy hypertension",
        "previous_preterm_birth": "Previous preterm birth",
        "prenatal_care_start_month": "Prenatal-care start month",
        "smoked_during_pregnancy": "Smoking during pregnancy",
        "gestational_diabetes": "Gestational diabetes",
        "gestational_hypertension": "Gestational hypertension",
        "prenatal_visits": "Prenatal visits",
        "gestational_weight_gain_lb": "Gestational weight gain (lb)",
        "fetal_presentation": "Fetal presentation",
        "delivery_method": "Delivery method",
        "weight_gain_capped": "Weight-gain censoring indicator",
        "induction_of_labor": "Induction of labour",
    }
    return labels.get(name, name.replace("_", " ").replace("bmi", "BMI").replace("wic", "WIC"))


def draw_f3(c: canvas.Canvas, width: float, height: float, config: dict[str, Any]) -> None:
    # The thesis caption supplies the title and explanation, leaving the graphic
    # itself to show the frozen predictors and their timing boundaries clearly.
    feature_sets = config["feature_sets"]
    groups = [
        ("Prenatal baseline", feature_sets["prenatal_baseline"], PALE_BLUE, BLUE, "Available before or early in pregnancy", "9 baseline predictors"),
        ("Extended pregnancy", feature_sets["extended_pregnancy_additions"], PALE_GREEN, GREEN, "Later-pregnancy complications and care", "4 additional predictors"),
        ("Retrospective benchmark", feature_sets["retrospective_additions"], PALE_ORANGE, ORANGE, "Delivery or end-of-pregnancy information", "6 additional predictors"),
    ]
    x_positions = [18, 320, 622]
    for index, ((heading, group, fill, stroke, timing, count_label), x) in enumerate(zip(groups, x_positions, strict=True), start=1):
        rounded_box(c, x, 128, 260, 322, fill, stroke)
        set_fill(c, stroke)
        c.setFont("Helvetica-Bold", 13.5)
        c.drawString(x + 15, 422, f"{index}. {heading}")
        text_box(c, timing, x + 15, 402, 230, font="Helvetica-Oblique", size=9.2, colour=GREY, leading=11)
        features: list[tuple[str, str]] = []
        for kind in ("numeric", "categorical", "binary"):
            features.extend((kind, item) for item in group[kind])
        yy = 354
        for kind, item in features:
            set_fill(c, stroke)
            c.circle(x + 17, yy + 2, 2.7, fill=1, stroke=0)
            set_fill(c, BLACK)
            c.setFont("Helvetica", 10.6)
            c.drawString(x + 27, yy, pretty_feature(item))
            set_fill(c, GREY)
            c.setFont("Helvetica-Oblique", 8.2)
            c.drawRightString(x + 245, yy, kind)
            yy -= 24
        set_fill(c, stroke)
        c.setFont("Helvetica-Bold", 10.5)
        c.drawString(x + 15, 143, count_label)
        if index < 3:
            arrow(c, x + 260, 287, x + 302, 287, GREY, 1.7)
            set_fill(c, GREY)
            c.setFont("Helvetica-Bold", 8.5)
            c.drawCentredString(x + 281, 301, "ADD 4" if index == 1 else "ADD 6")
    rounded_box(c, 18, 18, 864, 86, "#F7E8E3", RED)
    set_fill(c, RED)
    c.setFont("Helvetica-Bold", 11.5)
    c.drawString(33, 82, "Excluded from all predictor sets (leakage controls)")
    set_fill(c, BLACK)
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(33, 58, "Identifiers and cohort fields:")
    c.setFont("Helvetica", 9.5)
    c.drawString(164, 58, "source row number, birth year and residence status")
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(33, 38, "Outcome or timing information:")
    c.setFont("Helvetica", 9.5)
    c.drawString(178, 38, "birth month, gestational age, PTB, birthweight and LBW")


def draw_f4(c: canvas.Canvas, width: float, height: float, overall: list[dict[str, str]], intervals: list[dict[str, str]]) -> None:
    c.translate(0, -40)
    ci = {(r["analysis_id"], r["model_id"]): r for r in intervals if r["metric"] == "auroc"}
    analyses = ["ptb_prenatal", "ptb_extended", "ptb_retrospective", "lbw_prenatal", "lbw_extended", "lbw_retrospective"]
    fitted = [r for r in overall if r["model_family"] != "prevalence_only" and r["analysis_id"] in analyses]
    panels = [("PTB", analyses[:3], 45), ("LBW", analyses[3:], 570)]
    for outcome, ids, x0 in panels:
        panel_label(c, outcome, x0, 560)
        mapper = axis(c, x0 + 150, 115, 330, 420, 0.5, 0.85, [0.5, 0.6, 0.7, 0.8], "AUROC (95% CI)")
        y = 490
        for analysis_id in ids:
            label = ANALYSIS_LABEL[analysis_id].split(" - ", 1)[1].replace(" benchmark", "")
            set_fill(c, BLACK)
            c.setFont("Helvetica-Bold", 10)
            c.drawRightString(x0 + 137, y + 3, label)
            rows = [r for r in fitted if r["analysis_id"] == analysis_id]
            order = ["logistic_l2", "histogram_gradient_boosting", "explainable_boosting_machine", "spline_logistic_sensitivity"]
            for j, family in enumerate(order):
                matches = [r for r in rows if r["model_family"] == family]
                if not matches:
                    continue
                row = matches[0]
                yy = y - j * 17
                bounds = ci[(analysis_id, row["model_id"])]
                low, high, estimate = f(bounds, "lower"), f(bounds, "upper"), f(row, "auroc")
                colour, shape, _ = MODEL_STYLE[family]
                set_stroke(c, colour)
                c.setLineWidth(1.6)
                c.line(mapper(low), yy, mapper(high), yy)
                c.line(mapper(low), yy - 3, mapper(low), yy + 3)
                c.line(mapper(high), yy - 3, mapper(high), yy + 3)
                marker(c, mapper(estimate), yy, colour, shape, 4, family == "spline_logistic_sensitivity")
            y -= 125
    legend_x = 325
    for family in ["logistic_l2", "histogram_gradient_boosting", "explainable_boosting_machine", "spline_logistic_sensitivity"]:
        colour, shape, label = MODEL_STYLE[family]
        marker(c, legend_x, 75, colour, shape, 4, family == "spline_logistic_sensitivity")
        set_fill(c, BLACK)
        c.setFont("Helvetica", 8.7)
        c.drawString(legend_x + 9, 72.5, label)
        legend_x += 185


def join_difference_rows(rows: list[dict[str, str]], comparison: str) -> list[dict[str, Any]]:
    selected = [r for r in rows if r["comparison"] == comparison]
    keys: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in selected:
        key = (row["analysis_id"], row["model_a"], row["model_b"])
        keys.setdefault(key, {"analysis_id": row["analysis_id"], "model_a": row["model_a"], "model_b": row["model_b"]})
        prefix = "auroc" if row["metric"].startswith("auroc") else "brier"
        keys[key].update({prefix: f(row, "estimate"), f"{prefix}_lower": f(row, "lower"), f"{prefix}_upper": f(row, "upper")})
    return list(keys.values())


def availability_label(row: dict[str, Any]) -> str:
    a, b = row["model_a"], row["model_b"]
    outcome = "PTB" if row["analysis_id"].startswith("ptb") else "LBW"
    if "retrospective" in a and "prenatal" in b:
        comparison = "Retrospective vs prenatal"
    elif "retrospective" in a:
        comparison = "Retrospective vs extended"
    else:
        comparison = "Extended vs prenatal"
    return f"{outcome}: {comparison}"


def draw_f5(c: canvas.Canvas, width: float, height: float, differences: list[dict[str, str]]) -> None:
    c.translate(0, -35)
    rows = join_difference_rows(differences, "availability_set_primary_models")
    rows.sort(key=lambda r: (r["analysis_id"], availability_label(r)))
    for panel_x, metric, xmin, xmax, ticks, label in [
        (55, "auroc", -0.01, 0.18, [0.0, 0.05, 0.10, 0.15], "AUROC difference"),
        (565, "brier", -0.012, 0.002, [-0.010, -0.005, 0.000], "Brier-score difference"),
    ]:
        panel_label(c, "A" if metric == "auroc" else "B", panel_x, 472)
        mapper = axis(c, panel_x + 190, 100, 280, 365, xmin, xmax, ticks, label, ".3f")
        set_stroke(c, GREY)
        c.setDash(3, 3)
        c.line(mapper(0), 100, mapper(0), 465)
        c.setDash()
        y = 420
        for row in rows:
            text_box(c, availability_label(row), panel_x, y + 3, 178, size=9.5, align="right")
            colour = BLUE if row["analysis_id"].startswith("ptb") else GREEN
            set_stroke(c, colour)
            c.setLineWidth(1.7)
            c.line(mapper(row[f"{metric}_lower"]), y, mapper(row[f"{metric}_upper"]), y)
            marker(c, mapper(row[metric]), y, colour, radius=4)
            set_fill(c, BLACK)
            c.setFont("Helvetica", 8.5)
            c.drawString(mapper(row[f"{metric}_upper"]) + 5, y - 2.5, f"{row[metric]:+.4f}")
            y -= 52
        set_fill(c, GREY)
        c.setFont("Helvetica-Oblique", 8.5)
        direction = "Later information improves discrimination ->" if metric == "auroc" else "<- Later information improves Brier score"
        c.drawCentredString(panel_x + 330, 50, direction)


def draw_f6(c: canvas.Canvas, width: float, height: float, temporal: list[dict[str, str]]) -> None:
    c.translate(0, -25)
    metrics = [
        ("auroc_2023", "auroc_2024", "AUROC", 0.5, 0.85, [0.5, 0.6, 0.7, 0.8]),
        ("average_precision_2023", "average_precision_2024", "Average precision", 0.0, 0.42, [0.0, 0.1, 0.2, 0.3, 0.4]),
        ("brier_score_2023", "brier_score_2024", "Brier score", 0.0, 0.09, [0.0, 0.03, 0.06, 0.09]),
    ]
    rows = [r for r in temporal if "term" not in r["analysis_id"]]
    rows.sort(key=lambda r: r["analysis_id"])
    for panel_index, (m23, m24, label, ymin, ymax, ticks) in enumerate(metrics):
        x0 = 50 + panel_index * 355
        panel_label(c, chr(65 + panel_index), x0, 470)
        set_fill(c, BLACK)
        c.setFont("Helvetica-Bold", 10.5)
        c.drawCentredString(x0 + 185, 470, label)
        plot_x, plot_y, plot_w, plot_h = x0 + 75, 100, 220, 350
        set_stroke(c, GREY)
        c.line(plot_x, plot_y, plot_x, plot_y + plot_h)
        for tick in ticks:
            yy = plot_y + (tick - ymin) / (ymax - ymin) * plot_h
            set_stroke(c, LIGHT_GREY)
            c.line(plot_x, yy, plot_x + plot_w, yy)
            set_fill(c, GREY)
            c.setFont("Helvetica", 8)
            c.drawRightString(plot_x - 6, yy - 2, f"{tick:.2f}")
        x23, x24 = plot_x + 50, plot_x + 170
        set_fill(c, BLACK)
        c.setFont("Helvetica-Bold", 9)
        c.drawCentredString(x23, 82, "2023")
        c.drawCentredString(x24, 82, "2024")
        for row in rows:
            v23, v24 = f(row, m23), f(row, m24)
            y23 = plot_y + (v23 - ymin) / (ymax - ymin) * plot_h
            y24 = plot_y + (v24 - ymin) / (ymax - ymin) * plot_h
            colour = BLUE if row["analysis_id"].startswith("ptb") else GREEN
            if "retrospective" in row["analysis_id"]:
                line_dash, point_shape = [2, 2], "diamond"
            elif "extended" in row["analysis_id"]:
                line_dash, point_shape = [6, 2], "square"
            else:
                line_dash, point_shape = [], "circle"
            set_stroke(c, colour)
            c.setLineWidth(1.2)
            c.setDash(line_dash, 0) if line_dash else c.setDash()
            c.line(x23, y23, x24, y24)
            c.setDash()
            marker(c, x23, y23, colour, point_shape, radius=3.6, hollow=True)
            marker(c, x24, y24, colour, point_shape, radius=3.6)
    marker(c, 245, 50, BLUE, radius=4)
    set_fill(c, BLACK); c.setFont("Helvetica", 8.5); c.drawString(254, 47, "PTB")
    marker(c, 305, 50, GREEN, radius=4)
    set_fill(c, BLACK); c.drawString(314, 47, "LBW")
    marker(c, 380, 50, GREY, "circle", 3.8)
    c.drawString(389, 47, "Prenatal")
    marker(c, 470, 50, GREY, "square", 3.8)
    c.drawString(479, 47, "Extended")
    marker(c, 565, 50, GREY, "diamond", 3.8)
    c.drawString(574, 47, "Retrospective")
    marker(c, 690, 50, GREY, "circle", 3.8, hollow=True)
    set_fill(c, BLACK)
    c.drawString(699, 47, "2023")
    marker(c, 755, 50, GREY, "circle", 3.8)
    c.drawString(764, 47, "locked 2024")


def draw_f7(c: canvas.Canvas, width: float, height: float, bins: list[dict[str, str]], primary_ids: set[str]) -> None:
    c.translate(0, -55)
    analysis_ids = ["ptb_prenatal", "ptb_extended", "ptb_retrospective", "lbw_prenatal", "lbw_extended", "lbw_retrospective"]
    selected = [r for r in bins if r["analysis_id"] in analysis_ids and r["model_id"] in primary_ids]
    for idx, analysis_id in enumerate(analysis_ids):
        col, row = idx % 3, idx // 3
        x0, y0 = 55 + col * 350, 390 - row * 285
        panel_rows = sorted([r for r in selected if r["analysis_id"] == analysis_id], key=lambda r: int(r["bin"]))
        max_value = max(max(f(r, "mean_predicted_risk"), f(r, "observed_risk")) for r in panel_rows) * 1.08
        max_value = math.ceil(max_value * 20) / 20
        plot_x, plot_y, plot_w, plot_h = x0 + 55, y0, 235, 190
        set_fill(c, NAVY)
        c.setFont("Helvetica-Bold", 10)
        c.drawCentredString(plot_x + plot_w / 2, y0 + plot_h + 18, ANALYSIS_LABEL[analysis_id])
        set_stroke(c, GREY)
        c.line(plot_x, plot_y, plot_x, plot_y + plot_h)
        c.line(plot_x, plot_y, plot_x + plot_w, plot_y)
        set_stroke(c, LIGHT_GREY)
        c.setDash(3, 3)
        c.line(plot_x, plot_y, plot_x + plot_w, plot_y + plot_h)
        c.setDash()
        for fraction in (0.0, 0.5, 1.0):
            value = max_value * fraction
            px, py = plot_x + plot_w * fraction, plot_y + plot_h * fraction
            set_fill(c, GREY); c.setFont("Helvetica", 7.8)
            c.drawCentredString(px, plot_y - 11, f"{value:.2f}")
            c.drawRightString(plot_x - 5, py - 2, f"{value:.2f}")
        colour = BLUE if analysis_id.startswith("ptb") else GREEN
        previous: tuple[float, float] | None = None
        for bin_row in panel_rows:
            px = plot_x + f(bin_row, "mean_predicted_risk") / max_value * plot_w
            py = plot_y + f(bin_row, "observed_risk") / max_value * plot_h
            if previous:
                set_stroke(c, colour); c.setLineWidth(1.2); c.line(previous[0], previous[1], px, py)
            size = 2.8 + math.sqrt(int(bin_row["n"]) / max(int(r["n"]) for r in panel_rows)) * 2.2
            marker(c, px, py, colour, radius=size, hollow=True)
            previous = (px, py)
        set_fill(c, GREY); c.setFont("Helvetica", 8)
        c.drawCentredString(plot_x + plot_w / 2, plot_y - 25, "Mean predicted risk")
        c.saveState(); c.translate(plot_x - 36, plot_y + plot_h / 2); c.rotate(90); c.drawCentredString(0, 0, "Observed risk"); c.restoreState()


def draw_f8(c: canvas.Canvas, width: float, height: float, thresholds: list[dict[str, str]]) -> None:
    c.translate(0, -35)
    rows = sorted(thresholds, key=lambda r: r["analysis_id"])
    plot_x, plot_y, plot_w, plot_h = 275, 105, 690, 380
    set_stroke(c, GREY); c.line(plot_x, plot_y, plot_x + plot_w, plot_y)
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        px = plot_x + tick * plot_w
        set_stroke(c, LIGHT_GREY); c.line(px, plot_y, px, plot_y + plot_h)
        set_fill(c, GREY); c.setFont("Helvetica", 8.5); c.drawCentredString(px, plot_y - 13, f"{tick:.0%}")
    y = 450
    legend = [(BLUE, "Sensitivity"), (RED, "False-negative rate"), (ORANGE, "Positive predictive value")]
    for row in rows:
        text_box(c, ANALYSIS_LABEL[row["analysis_id"]], 45, y + 5, 215, size=10, align="right")
        metrics = [("sensitivity", BLUE), ("false_negative_rate", RED), ("positive_predictive_value", ORANGE)]
        for offset, (metric_name, colour) in zip([10, 0, -10], metrics, strict=True):
            value = f(row, metric_name)
            set_stroke(c, colour); c.setLineWidth(4)
            c.line(plot_x, y + offset, plot_x + value * plot_w, y + offset)
            marker(c, plot_x + value * plot_w, y + offset, colour, radius=3.4)
        set_fill(c, GREY); c.setFont("Helvetica", 8.5)
        c.drawString(plot_x + plot_w + 8, y - 2, f"threshold {f(row, 'threshold'):.3f}")
        y -= 52
    lx = 330
    for colour, label in legend:
        set_stroke(c, colour); c.setLineWidth(4); c.line(lx, 65, lx + 20, 65); marker(c, lx + 20, 65, colour, radius=3.4)
        set_fill(c, BLACK); c.setFont("Helvetica", 9); c.drawString(lx + 29, 62, label)
        lx += 190


CAPTIONS = {
    "F1_study_design": "Figure 1. Locked temporal study design. Preprocessing and candidate models were fitted using 2022 records; model selection, calibration decisions and threshold selection used 2023; the analysis was then frozen before a single evaluation on 2024 outcomes. The vertical freeze boundary indicates that no model, calibration map or threshold could be changed after viewing the final year.",
    "F2_cohort_flow": "Figure 2. Cohort flow for 2022-2024 CDC/NCHS natality records. The shared cohort was restricted to US-resident singleton births before branching into outcome-specific PTB and LBW eligibility because gestational age and birthweight can be missing for different records. Values are record counts and exclusions are sequential within year.",
    "F3_predictor_availability": "Figure 3. Predictor-availability ladder. The prenatal baseline contains information suitable for the early-prediction question; the extended set adds information recorded later in pregnancy; and the retrospective benchmark adds end-of-pregnancy or delivery information. Each set is cumulative. Outcomes and leakage-prone identifiers were prohibited as predictors.",
    "F4_overall_discrimination": "Figure 4. Locked 2024 AUROC and 95% DeLong confidence intervals for logistic regression, histogram gradient boosting (HGB), and Explainable Boosting Machine models across the six main PTB and LBW analyses. The prespecified spline-logistic functional-form sensitivity is shown separately for prenatal PTB. The axis includes chance discrimination at 0.50. Retrospective models are benchmarks and cannot be interpreted as antenatal prediction systems.",
    "F5_availability_gains": "Figure 5. Paired differences in locked 2024 performance between primary HGB predictor-availability sets. Positive AUROC differences and negative Brier-score differences favour the model with later information. Error bars are 95% paired DeLong intervals for AUROC and paired large-sample normal intervals for Brier score. Retrospective comparisons quantify an upper-bound benchmark rather than an antenatal gain.",
    "F6_temporal_stability": "Figure 6. Descriptive comparison of primary HGB discrimination and overall error in 2023 and locked 2024 data. The 2023 cohort was used for model selection and calibration and is therefore not an untouched external test set. Small connected-year changes support stability across adjacent US birth cohorts but do not establish transportability to other health systems or periods.",
    "F7_calibration": "Figure 7. Calibration of the six main primary HGB models in locked 2024 data. Each point represents one equal-count predicted-risk bin; point area reflects the number of records and the diagonal denotes perfect calibration. Panels use equal x and y scales within each analysis. Calibration intercepts and slopes are reported in the accompanying primary-performance table. Retrospective panels are benchmarks.",
    "F8_threshold_performance": "Figure 8. Sensitivity, false-negative rate and positive predictive value at operating thresholds selected in 2023 and applied unchanged to locked 2024 data. Accuracy is omitted because both outcomes are imbalanced. Positive predictive value must be interpreted alongside prevalence, and the observed false-negative rates preclude claims of clinical readiness.",
}


def main() -> int:
    if OUTPUT.exists() and os.environ.get("REFRESH_FIGURES") != "1":
        raise FileExistsError(f"refusing to overwrite figure release: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    protocol = read_json(PROTOCOL)
    feature_config = read_json(FEATURES)
    matrix = read_json(MATRIX)
    manifest = read_json(LOCKED / "run_manifest.json")
    if not (manifest["locked_result"] and not manifest["post_test_refitting_performed"] and matrix["frozen_before_2024"]):
        raise ValueError("frozen/locked reporting boundary was not satisfied")

    overall = read_csv(LOCKED / "overall_metrics.csv")
    intervals = read_csv(LOCKED / "confidence_intervals.csv")
    differences = read_csv(LOCKED / "paired_model_differences.csv")
    bins = read_csv(LOCKED / "calibration_bins.csv")
    thresholds = read_csv(LOCKED / "threshold_metrics.csv")
    cohort = read_csv(COHORT)
    temporal = read_csv(THESIS_TABLES / "temporal_stability_2023_2024.csv")
    primary_ids = {item["primary_model_id"] for item in protocol["analyses"]}

    figures = [
        ("F1_study_design", (780, 300), lambda c, w, h: draw_f1(c, w, h)),
        ("F2_cohort_flow", (940, 430), lambda c, w, h: draw_f2(c, w, h, cohort)),
        ("F3_predictor_availability", (900, 470), lambda c, w, h: draw_f3(c, w, h, feature_config)),
        ("F4_overall_discrimination", (1100, 540), lambda c, w, h: draw_f4(c, w, h, overall, intervals)),
        ("F5_availability_gains", (1050, 470), lambda c, w, h: draw_f5(c, w, h, differences)),
        ("F6_temporal_stability", (1100, 465), lambda c, w, h: draw_f6(c, w, h, temporal)),
        ("F7_calibration", (1100, 570), lambda c, w, h: draw_f7(c, w, h, bins, primary_ids)),
        ("F8_threshold_performance", (1060, 480), lambda c, w, h: draw_f8(c, w, h, thresholds)),
    ]
    output_paths: list[Path] = []
    for name, size, draw in figures:
        pdf = render_pdf(name, size, draw)
        png = rasterise(pdf)
        output_paths.extend([pdf, png])

    captions_path = OUTPUT / "captions.md"
    captions_path.write_text("# Core figure captions\n\n" + "\n\n".join(CAPTIONS[name] for name, _, _ in figures) + "\n", encoding="utf-8")
    output_paths.append(captions_path)

    main_analyses = {"ptb_prenatal", "ptb_extended", "ptb_retrospective", "lbw_prenatal", "lbw_extended", "lbw_retrospective"}
    figure_data = {
        "F1_study_design": {
            "development_year": feature_config["development_year"],
            "selection_and_calibration_year": feature_config["selection_and_calibration_year"],
            "locked_test_year": feature_config["locked_test_year"],
            "locked_result": manifest["locked_result"],
            "post_test_refitting_performed": manifest["post_test_refitting_performed"],
        },
        "F2_cohort_flow": cohort,
        "F3_predictor_availability": {
            "feature_sets": feature_config["feature_sets"],
            "never_predictors": feature_config["never_predictors"],
        },
        "F4_overall_discrimination": {
            "metrics": [r for r in overall if r["analysis_id"] in main_analyses and r["model_family"] != "prevalence_only"],
            "auroc_intervals": [r for r in intervals if r["analysis_id"] in main_analyses and r["metric"] == "auroc"],
        },
        "F5_availability_gains": [r for r in differences if r["comparison"] == "availability_set_primary_models"],
        "F6_temporal_stability": [r for r in temporal if r["analysis_id"] in main_analyses],
        "F7_calibration": [r for r in bins if r["analysis_id"] in main_analyses and r["model_id"] in primary_ids],
        "F8_threshold_performance": thresholds,
    }
    data_path = OUTPUT / "core_figure_data.json"
    data_path.write_text(json.dumps(figure_data, indent=2) + "\n", encoding="utf-8")
    output_paths.append(data_path)

    sources = [PROTOCOL, FEATURES, MATRIX, COHORT, SELECTION, LOCKED / "run_manifest.json", LOCKED / "overall_metrics.csv", LOCKED / "confidence_intervals.csv", LOCKED / "paired_model_differences.csv", LOCKED / "calibration_bins.csv", LOCKED / "threshold_metrics.csv", THESIS_TABLES / "temporal_stability_2023_2024.csv"]
    release = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "phase": "B - core figures",
        "reporting_only": True,
        "model_calibration_or_threshold_change_performed": False,
        "locked_test_year": 2024,
        "source_hashes": {str(path.relative_to(ROOT)): sha256(path) for path in sources},
        "figure_outputs": {str(path.relative_to(ROOT)): sha256(path) for path in output_paths},
        "figure_count": len(figures),
        "formats_per_figure": ["vector PDF", "220 dpi PNG"],
    }
    (OUTPUT / "core_figures_manifest.json").write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: generated {len(figures)} core figures in PDF and PNG")
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
