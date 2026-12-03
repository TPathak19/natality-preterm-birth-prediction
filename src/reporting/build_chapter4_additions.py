#!/usr/bin/env python3
"""Build audited, reporting-only figures added to thesis Chapter 4.

Only aggregate descriptive outputs are read. No record-level outcomes, fitted
models, calibration maps or frozen thresholds are opened or changed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[2]
COHORT_SOURCE = ROOT / "reports/tables/cohort_summary_2022_2024.csv"
MISSING_SOURCE = ROOT / "reports/tables/harmonised_missingness_2022_2024.csv"
OUTPUT_DIR = ROOT / "reports/figures/chapter4_additions"

NAVY = "#17365D"
BLUE = "#0072B2"
TEAL = "#009E73"
GREY = "#666666"
LIGHT_GREY = "#E6E6E6"
PALE_BLUE = "#D9EAF7"
PALE_GREEN = "#DDEFE8"
WHITE = "#FFFFFF"
BLACK = "#1F1F1F"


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
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and stringWidth(candidate, font, size) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def centred_lines(c: canvas.Canvas, text: str, x: float, y: float, width: float, size: float = 9) -> None:
    lines = wrap(text, width - 16, "Helvetica", size)
    leading = size * 1.25
    first_y = y + (len(lines) - 1) * leading / 2
    c.setFont("Helvetica", size)
    set_fill(c, BLACK)
    for index, line in enumerate(lines):
        c.drawCentredString(x + width / 2, first_y - index * leading, line)


def arrow(c: canvas.Canvas, x1: float, y1: float, x2: float, y2: float) -> None:
    set_stroke(c, GREY)
    set_fill(c, GREY)
    c.setLineWidth(1.25)
    c.line(x1, y1, x2, y2)
    angle = math.atan2(y2 - y1, x2 - x1)
    for delta in (2.55, -2.55):
        c.line(x2, y2, x2 + 8 * math.cos(angle + delta), y2 + 8 * math.sin(angle + delta))


def title(c: canvas.Canvas, heading: str, subtitle: str, width: float, height: float) -> None:
    set_fill(c, NAVY)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(38, height - 34, heading)
    c.setFont("Helvetica", 8.5)
    set_fill(c, GREY)
    c.drawString(38, height - 50, subtitle)
    set_stroke(c, NAVY)
    c.setLineWidth(1)
    c.line(38, height - 62, width - 38, height - 62)


@lru_cache(maxsize=1)
def find_pdftoppm() -> str:
    if configured := os.environ.get("PDFTOPPM"):
        return configured
    if executable := shutil.which("pdftoppm"):
        return executable
    candidates = list((Path.home() / ".cache/codex-runtimes").glob("**/bin/override/pdftoppm"))
    if not candidates:
        raise FileNotFoundError("pdftoppm not found")
    return str(candidates[0])


def render(stem: str, size: tuple[float, float], draw) -> list[str]:
    pdf = OUTPUT_DIR / f"{stem}.pdf"
    c = canvas.Canvas(str(pdf), pagesize=size, pageCompression=1)
    c.setTitle(stem)
    draw(c, *size)
    c.showPage()
    c.save()
    subprocess.run(
        [find_pdftoppm(), "-png", "-singlefile", "-r", "220", str(pdf), str(pdf.with_suffix(""))],
        check=True,
        capture_output=True,
    )
    return [str(pdf.relative_to(ROOT)), str(pdf.with_suffix(".png").relative_to(ROOT))]


def draw_flow(c: canvas.Canvas, width: float, height: float) -> None:
    title(c, "Executed analysis and implementation workflow", "Audited progression from official archives to locked temporal reporting", width, height)
    labels = [
        "Official CDC/NCHS annual archives",
        "Archive validation, hashes and schemas",
        "Fixed-width parsing and harmonisation",
        "Annual analysis-ready columnar files",
        "Cohort and outcome construction",
        "2022 development: fit preprocessing and models",
        "2023 selection, calibration and threshold freeze",
        "One-use 2024 evaluation and aggregate reporting",
    ]
    box_w, box_h = 145, 62
    xs = [38, 205, 372, 539]
    ys = [218, 92]
    for index, label in enumerate(labels):
        row, col = divmod(index, 4)
        visual_col = col if row == 0 else 3 - col
        x, y = xs[visual_col], ys[row]
        fill, stroke = (PALE_BLUE, NAVY) if row == 0 else (PALE_GREEN, TEAL)
        set_fill(c, fill)
        set_stroke(c, stroke)
        c.setLineWidth(1.1)
        c.roundRect(x, y, box_w, box_h, 7, fill=1, stroke=1)
        centred_lines(c, label, x, y + box_h / 2, box_w, 8.4)
    for col in range(3):
        arrow(c, xs[col] + box_w + 4, ys[0] + box_h / 2, xs[col + 1] - 4, ys[0] + box_h / 2)
        arrow(c, xs[3 - col] - 4, ys[1] + box_h / 2, xs[2 - col] + box_w + 4, ys[1] + box_h / 2)
    arrow(c, xs[3] + box_w / 2, ys[0] - 4, xs[3] + box_w / 2, ys[1] + box_h + 4)
    c.setFont("Helvetica", 8)
    set_fill(c, GREY)
    c.drawCentredString(width / 2, 38, "Calendar roles were fixed: 2022 development, 2023 selection and freeze, 2024 locked temporal test.")


def read_cohort() -> list[dict[str, str]]:
    with COHORT_SOURCE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["year"]) for row in rows] != [2022, 2023, 2024]:
        raise ValueError("unexpected cohort years")
    for row in rows:
        for prefix in ("ptb", "lbw"):
            observed = float(row[f"{prefix}_prevalence"])
            expected = int(row[f"{prefix}_cases"]) / int(row[f"{prefix}_eligible_records"])
            if abs(observed - expected) > 1e-14:
                raise ValueError(f"{prefix} prevalence mismatch in {row['year']}")
    return rows


def draw_prevalence(rows: list[dict[str, str]]):
    def draw(c: canvas.Canvas, width: float, height: float) -> None:
        title(c, "Outcome prevalence across annual analytical cohorts", "Outcome-specific eligible records from the completed cohort pipeline", width, height)
        x0, y0, plot_w, plot_h = 78, 78, width - 130, height - 165
        ymin, ymax = 0.0, 10.0
        years = [int(row["year"]) for row in rows]
        series = [
            ("PTB", BLUE, "circle", [100 * float(row["ptb_prevalence"]) for row in rows]),
            ("LBW", TEAL, "square", [100 * float(row["lbw_prevalence"]) for row in rows]),
        ]
        for tick in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
            py = y0 + (tick - ymin) / (ymax - ymin) * plot_h
            set_stroke(c, LIGHT_GREY)
            c.line(x0, py, x0 + plot_w, py)
            c.setFont("Helvetica", 8)
            set_fill(c, GREY)
            c.drawRightString(x0 - 8, py - 3, f"{tick:.1f}")
        set_stroke(c, GREY)
        c.line(x0, y0, x0, y0 + plot_h)
        c.line(x0, y0, x0 + plot_w, y0)
        xs = [x0 + index * plot_w / 2 for index in range(3)]
        for x, year in zip(xs, years, strict=True):
            c.setFont("Helvetica", 8.5)
            set_fill(c, BLACK)
            c.drawCentredString(x, y0 - 18, str(year))
        c.saveState()
        c.translate(24, y0 + plot_h / 2)
        c.rotate(90)
        c.setFont("Helvetica", 9)
        c.drawCentredString(0, 0, "Eligible births with outcome (%)")
        c.restoreState()
        for label, colour, shape, values in series:
            points = [(x, y0 + (value - ymin) / (ymax - ymin) * plot_h) for x, value in zip(xs, values, strict=True)]
            set_stroke(c, colour)
            c.setLineWidth(2.2)
            for first, second in zip(points[:-1], points[1:], strict=True):
                c.line(*first, *second)
            for (x, y), value in zip(points, values, strict=True):
                set_fill(c, colour)
                if shape == "circle":
                    c.circle(x, y, 4.2, fill=1, stroke=0)
                else:
                    c.rect(x - 4, y - 4, 8, 8, fill=1, stroke=0)
                c.setFont("Helvetica-Bold", 8.2)
                c.drawCentredString(x, y + (10 if label == "PTB" else -17), f"{value:.2f}%")
        legend_y = height - 80
        for index, (label, colour, _, _) in enumerate(series):
            x = width - 180 + index * 75
            set_fill(c, colour)
            c.circle(x, legend_y, 3.5, fill=1, stroke=0)
            c.setFont("Helvetica", 8.5)
            set_fill(c, BLACK)
            c.drawString(x + 8, legend_y - 3, label)
    return draw


def read_missingness() -> dict[str, dict[int, float]]:
    wanted = {
        "maternal_race_ethnicity": "Race/ethnicity",
        "maternal_education": "Education",
        "live_birth_order": "Live-birth order",
        "prenatal_care_start_month": "Prenatal-care start",
        "prenatal_visits": "Prenatal visits",
        "smoked_during_pregnancy": "Smoking",
        "prepregnancy_bmi": "Pre-pregnancy BMI",
        "gestational_weight_gain_lb": "Gestational weight gain",
        "previous_preterm_birth": "Previous PTB",
        "delivery_method": "Delivery method",
        "interpregnancy_interval_months": "Interpregnancy interval",
    }
    values = {label: {} for label in wanted.values()}
    with MISSING_SOURCE.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["variable"] in wanted:
                values[wanted[row["variable"]]][int(row["year"])] = float(row["missing_percent"])
    for label, year_values in values.items():
        if sorted(year_values) != [2022, 2023, 2024]:
            raise ValueError(f"missing annual values for {label}")
    return values


def mix_colour(low: tuple[int, int, int], high: tuple[int, int, int], ratio: float) -> str:
    ratio = max(0.0, min(1.0, ratio))
    rgb = tuple(round(a + (b - a) * ratio) for a, b in zip(low, high, strict=True))
    return "#" + "".join(f"{value:02X}" for value in rgb)


def draw_missingness(values: dict[str, dict[int, float]]):
    def draw(c: canvas.Canvas, width: float, height: float) -> None:
        title(c, "Selected predictor missingness across harmonised cohorts", "Percent missing in each annual US-resident singleton cohort", width, height)
        years = [2022, 2023, 2024]
        labels = [label for label in values if label != "Interpregnancy interval"]
        labels.sort(key=lambda item: values[item][2024], reverse=True)
        left, top = 190, height - 95
        cell_w, cell_h = 74, 27
        c.setFont("Helvetica-Bold", 8.5)
        set_fill(c, NAVY)
        for j, year in enumerate(years):
            c.drawCentredString(left + j * cell_w + cell_w / 2, top + 10, str(year))
        for i, label in enumerate(labels):
            y = top - (i + 1) * cell_h
            c.setFont("Helvetica", 8.2)
            set_fill(c, BLACK)
            c.drawRightString(left - 10, y + 9, label)
            for j, year in enumerate(years):
                value = values[label][year]
                colour = mix_colour((245, 249, 252), (0, 114, 178), value / 3.2)
                set_fill(c, colour)
                set_stroke(c, WHITE)
                c.rect(left + j * cell_w, y, cell_w, cell_h - 1, fill=1, stroke=1)
                c.setFont("Helvetica-Bold", 8)
                set_fill(c, WHITE if value > 2.0 else BLACK)
                c.drawCentredString(left + j * cell_w + cell_w / 2, y + 8.5, f"{value:.2f}")
        panel_x = 470
        c.setFont("Helvetica-Bold", 9.5)
        set_fill(c, NAVY)
        c.drawString(panel_x, top + 10, "Structurally inapplicable field")
        c.setFont("Helvetica", 8.2)
        set_fill(c, BLACK)
        c.drawString(panel_x, top - 18, "Interpregnancy interval")
        for j, year in enumerate(years):
            y = top - 52 - j * 43
            value = values["Interpregnancy interval"][year]
            c.setFont("Helvetica", 8)
            set_fill(c, GREY)
            c.drawString(panel_x, y + 8, str(year))
            set_fill(c, mix_colour((253, 245, 230), (230, 159, 0), (value - 40) / 5))
            c.roundRect(panel_x + 38, y, 110, 25, 5, fill=1, stroke=0)
            c.setFont("Helvetica-Bold", 8.3)
            set_fill(c, BLACK)
            c.drawCentredString(panel_x + 93, y + 8, f"{value:.2f}%")
        c.setFont("Helvetica", 7.8)
        set_fill(c, GREY)
        note = "Includes births with no previous pregnancy; these were encoded separately from genuinely unknown intervals."
        for index, line in enumerate(wrap(note, 180, "Helvetica", 7.8)):
            c.drawString(panel_x, top - 190 - index * 10, line)
        c.setFont("Helvetica", 7.5)
        c.drawString(left, 26, "Cell values are percentages. Separate scales preserve detail among routinely applicable predictors.")
    return draw


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cohort = read_cohort()
    missingness = read_missingness()
    outputs: list[str] = []
    outputs.extend(render("F_ch4_implementation_workflow", (720, 360), draw_flow))
    outputs.extend(render("F_ch4_outcome_prevalence", (720, 360), draw_prevalence(cohort)))
    outputs.extend(render("F_ch4_predictor_missingness", (720, 430), draw_missingness(missingness)))
    audit = {
        "status": "PASS",
        "reporting_only": True,
        "record_level_data_loaded": False,
        "model_fit_performed": False,
        "calibration_or_threshold_change_performed": False,
        "sources": {
            str(COHORT_SOURCE.relative_to(ROOT)): sha256(COHORT_SOURCE),
            str(MISSING_SOURCE.relative_to(ROOT)): sha256(MISSING_SOURCE),
        },
        "checks": [
            "Expected years 2022, 2023 and 2024 were present",
            "PTB and LBW prevalence reproduced from events divided by eligible records",
            "All selected missingness variables had one value in every year",
        ],
        "outputs": outputs,
    }
    (OUTPUT_DIR / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
