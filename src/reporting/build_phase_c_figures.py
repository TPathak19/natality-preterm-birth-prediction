#!/usr/bin/env python3
"""Build Phase C interpretability and complete subgroup reporting figures."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

from src.reporting.build_core_figures import (
    BLACK,
    BLUE,
    GREEN,
    GREY,
    LIGHT_GREY,
    NAVY,
    ORANGE,
    PALE_BLUE,
    PALE_GREEN,
    PURPLE,
    RED,
    WHITE,
    footer,
    marker,
    panel_label,
    rasterise,
    set_fill,
    set_stroke,
    text_box,
    title,
)


ROOT = Path(__file__).resolve().parents[2]
INTERPRET = ROOT / "reports" / "interpretability"
SUBGROUP_SOURCE = ROOT / "reports" / "modeling" / "locked_2024_confirmatory" / "subgroup_metrics.csv"
OUTPUT = ROOT / "reports" / "figures" / "interpretability_subgroups"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def human(name: str) -> str:
    labels = {
        "maternal_age": "Maternal age",
        "prepregnancy_bmi": "Pre-pregnancy BMI",
        "interpregnancy_interval_months": "Interpregnancy interval",
        "interpregnancy_interval_status": "Previous-pregnancy status",
        "maternal_education": "Maternal education",
        "live_birth_order": "Live-birth order",
        "prepregnancy_diabetes": "Pre-pregnancy diabetes",
        "prepregnancy_hypertension": "Pre-pregnancy hypertension",
        "previous_preterm_birth": "Previous preterm birth",
        "prepregnancy_bmi_missing": "BMI missingness indicator",
        "maternal_age_group": "Maternal age",
        "maternal_race_ethnicity": "Race/ethnicity",
        "bmi_group": "Pre-pregnancy BMI",
        "smoked_during_pregnancy": "Smoking in pregnancy",
        "wic": "WIC",
        "payment_source": "Payment source",
    }
    return labels.get(name, name.replace("_", " ").title())


def fitted_font_size(text: str, maximum_width: float, preferred: float) -> float:
    """Return the largest Helvetica size up to preferred that fits the column."""
    unit_width = stringWidth(text, "Helvetica", 1)
    return preferred if unit_width <= 0 else min(preferred, maximum_width / unit_width)


def subgroup_level_label(value: str) -> str:
    return {
        "Non-Hispanic more than one race": "Non-Hispanic, >1 race",
        "Doctorate or professional degree": "Doctorate/professional degree",
        "9th-12th grade, no diploma": "Grades 9-12, no diploma",
    }.get(value, value)


def render(name: str, size: tuple[float, float], draw: Callable[[canvas.Canvas, float, float], None]) -> tuple[Path, Path]:
    pdf = OUTPUT / f"{name}.pdf"
    c = canvas.Canvas(str(pdf), pagesize=size, pageCompression=1)
    c.setTitle(name)
    draw(c, *size)
    c.showPage()
    c.save()
    return pdf, rasterise(pdf)


def horizontal_axis(c: canvas.Canvas, x: float, y: float, width: float, minimum: float, maximum: float, ticks: list[float], label: str, fmt: str = ".2f") -> Callable[[float], float]:
    set_stroke(c, GREY)
    c.setLineWidth(0.7)
    c.line(x, y, x + width, y)
    for tick in ticks:
        px = x + (tick - minimum) / (maximum - minimum) * width
        set_stroke(c, LIGHT_GREY)
        c.line(px, y, px, y + 360)
        set_fill(c, GREY)
        c.setFont("Helvetica", 8.2)
        c.drawCentredString(px, y - 12, format(tick, fmt))
    set_fill(c, BLACK)
    c.setFont("Helvetica", 9.5)
    c.drawCentredString(x + width / 2, y - 27, label)
    return lambda value: x + (value - minimum) / (maximum - minimum) * width


def draw_f9a(c: canvas.Canvas, width: float, height: float, rows: list[dict[str, str]]) -> None:
    c.translate(0, -35)
    maximum = max(f(row, "importance_mean_absolute_log_odds") for row in rows) * 1.12
    for index, outcome in enumerate(("PTB", "LBW")):
        x0 = 55 + index * 510
        panel_label(c, "A" if index == 0 else "B", x0, 505)
        set_fill(c, NAVY); c.setFont("Helvetica-Bold", 11.5); c.drawCentredString(x0 + 250, 505, outcome)
        selected = sorted([r for r in rows if r["outcome"] == outcome], key=lambda r: f(r, "importance_mean_absolute_log_odds"))
        mapper = horizontal_axis(c, x0 + 205, 100, 270, 0, maximum, [0, maximum / 2, maximum], "Mean absolute log-odds contribution", ".2f")
        y = 135
        colour = BLUE if outcome == "PTB" else GREEN
        for row in selected:
            value = f(row, "importance_mean_absolute_log_odds")
            text_box(c, human(row["term"]), x0, y + 3, 190, size=9.5, align="right")
            set_stroke(c, colour); c.setLineWidth(5); c.line(mapper(0), y, mapper(value), y)
            marker(c, mapper(value), y, colour, radius=3.5)
            y += 34


def plot_xy_panel(
    c: canvas.Canvas,
    rows: list[dict[str, str]],
    x0: float,
    y0: float,
    plot_w: float,
    plot_h: float,
    *,
    x_key: str,
    y_key: str,
    colour: str,
    heading: str,
    x_label: str,
    y_label: str,
    bounds: tuple[str, str] | None = None,
    symmetric_y: bool = False,
) -> None:
    values_x = [f(r, x_key) for r in rows]
    values_y = [f(r, y_key) for r in rows]
    xmin, xmax = min(values_x), max(values_x)
    if bounds:
        values_y.extend(f(r, bounds[0]) for r in rows)
        values_y.extend(f(r, bounds[1]) for r in rows)
    ymin, ymax = min(values_y), max(values_y)
    if symmetric_y:
        limit = max(abs(ymin), abs(ymax)) * 1.12
        ymin, ymax = -limit, limit
    else:
        padding = max((ymax - ymin) * 0.10, 0.01)
        ymin, ymax = min(ymin - padding, 0), max(ymax + padding, 0)
    set_fill(c, NAVY); c.setFont("Helvetica-Bold", 10.5); c.drawCentredString(x0 + plot_w / 2, y0 + plot_h + 18, heading)
    set_stroke(c, GREY); c.setLineWidth(0.7); c.line(x0, y0, x0, y0 + plot_h); c.line(x0, y0, x0 + plot_w, y0)
    map_x = lambda v: x0 + (v - xmin) / (xmax - xmin) * plot_w
    map_y = lambda v: y0 + (v - ymin) / (ymax - ymin) * plot_h
    if ymin <= 0 <= ymax:
        set_stroke(c, LIGHT_GREY); c.setDash(3, 3); c.line(x0, map_y(0), x0 + plot_w, map_y(0)); c.setDash()
    if bounds:
        path = c.beginPath()
        ordered = sorted(rows, key=lambda r: f(r, x_key))
        path.moveTo(map_x(f(ordered[0], x_key)), map_y(f(ordered[0], bounds[1])))
        for row in ordered[1:]: path.lineTo(map_x(f(row, x_key)), map_y(f(row, bounds[1])))
        for row in reversed(ordered): path.lineTo(map_x(f(row, x_key)), map_y(f(row, bounds[0])))
        path.close()
        set_fill(c, "#DDEAF2" if colour == BLUE else "#DDF0E9"); set_stroke(c, WHITE); c.drawPath(path, fill=1, stroke=0)
    ordered = sorted(rows, key=lambda r: f(r, x_key))
    set_stroke(c, colour); c.setLineWidth(1.5)
    for left, right in zip(ordered[:-1], ordered[1:], strict=True):
        c.line(map_x(f(left, x_key)), map_y(f(left, y_key)), map_x(f(right, x_key)), map_y(f(right, y_key)))
    for row in ordered:
        if int(row.get("sample_n", "1")) > 0:
            marker(c, map_x(f(row, x_key)), map_y(f(row, y_key)), colour, radius=1.8, hollow=True)
    for fraction in (0, 0.5, 1):
        xvalue = xmin + fraction * (xmax - xmin)
        yvalue = ymin + fraction * (ymax - ymin)
        set_fill(c, GREY); c.setFont("Helvetica", 7.8)
        c.drawCentredString(x0 + fraction * plot_w, y0 - 11, f"{xvalue:.1f}")
        c.drawRightString(x0 - 5, y0 + fraction * plot_h - 2, f"{yvalue:+.3f}")
    set_fill(c, GREY); c.setFont("Helvetica", 8.2)
    c.drawCentredString(x0 + plot_w / 2, y0 - 24, x_label)
    c.saveState(); c.translate(x0 - 38, y0 + plot_h / 2); c.rotate(90); c.drawCentredString(0, 0, y_label); c.restoreState()


def draw_f9b(c: canvas.Canvas, width: float, height: float, rows: list[dict[str, str]]) -> None:
    c.translate(0, -45)
    for index, (outcome, feature) in enumerate((("PTB", "maternal_age"), ("PTB", "prepregnancy_bmi"), ("LBW", "maternal_age"), ("LBW", "prepregnancy_bmi"))):
        col, row_index = index % 2, index // 2
        selected = [r for r in rows if r["outcome"] == outcome and r["feature"] == feature]
        colour = BLUE if outcome == "PTB" else GREEN
        plot_xy_panel(c, selected, 95 + col * 500, 355 - row_index * 265, 380, 190, x_key="midpoint", y_key="log_odds_contribution", colour=colour, heading=f"{outcome}: {human(feature)}", x_label=human(feature), y_label="EBM log-odds contribution", bounds=("internal_lower_bound", "internal_upper_bound"))


def aggregate_permutation(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(row["outcome"], row["feature"])].append(f(row, "auroc_decrease"))
    output = []
    for (outcome, feature), values in grouped.items():
        output.append({"outcome": outcome, "feature": feature, "mean": sum(values) / len(values), "minimum": min(values), "maximum": max(values), "repeats": len(values)})
    return output


def draw_f9c(c: canvas.Canvas, width: float, height: float, raw_rows: list[dict[str, str]]) -> None:
    c.translate(0, -35)
    rows = aggregate_permutation(raw_rows)
    maximum = max(float(row["maximum"]) for row in rows) * 1.12
    minimum = min(0.0, min(float(row["minimum"]) for row in rows))
    for index, outcome in enumerate(("PTB", "LBW")):
        x0 = 55 + index * 510
        selected = sorted([r for r in rows if r["outcome"] == outcome], key=lambda r: float(r["mean"]))
        panel_label(c, "A" if index == 0 else "B", x0, 500)
        set_fill(c, NAVY); c.setFont("Helvetica-Bold", 11.5); c.drawCentredString(x0 + 250, 500, outcome)
        mapper = horizontal_axis(c, x0 + 205, 105, 270, minimum, maximum, [0, maximum / 2, maximum], "AUROC decrease after permutation", ".3f")
        colour = BLUE if outcome == "PTB" else GREEN
        y = 145
        for row in selected:
            text_box(c, human(str(row["feature"])), x0, y + 3, 190, size=9.5, align="right")
            set_stroke(c, colour); c.setLineWidth(1.4)
            c.line(mapper(float(row["minimum"])), y, mapper(float(row["maximum"])), y)
            c.line(mapper(float(row["minimum"])), y - 3, mapper(float(row["minimum"])), y + 3)
            c.line(mapper(float(row["maximum"])), y - 3, mapper(float(row["maximum"])), y + 3)
            marker(c, mapper(float(row["mean"])), y, colour, radius=3.5)
            y += 38


def draw_f9d(c: canvas.Canvas, width: float, height: float, rows: list[dict[str, str]]) -> None:
    c.translate(0, -45)
    for index, (outcome, feature) in enumerate((("PTB", "maternal_age"), ("PTB", "prepregnancy_bmi"), ("LBW", "maternal_age"), ("LBW", "prepregnancy_bmi"))):
        col, row_index = index % 2, index // 2
        selected = [r for r in rows if r["outcome"] == outcome and r["feature"] == feature]
        colour = BLUE if outcome == "PTB" else GREEN
        plot_xy_panel(c, selected, 95 + col * 500, 355 - row_index * 265, 380, 190, x_key="midpoint", y_key="centered_ale_probability_change", colour=colour, heading=f"{outcome}: {human(feature)}", x_label=human(feature), y_label="Centered probability change", symmetric_y=True)


VARIABLE_ORDER = ["maternal_age_group", "maternal_race_ethnicity", "maternal_education", "bmi_group", "smoked_during_pregnancy", "wic", "payment_source"]


def focused_subgroup_rows(source: list[dict[str, str]]) -> list[dict[str, Any]]:
    ptb = [r for r in source if r["analysis_id"] == "ptb_prenatal"]
    lbw_lookup = {(r["subgroup_variable"], r["subgroup_level"]): r for r in source if r["analysis_id"] == "lbw_prenatal"}
    rows: list[dict[str, Any]] = []
    for row in ptb:
        key = (row["subgroup_variable"], row["subgroup_level"])
        other = lbw_lookup[key]
        output: dict[str, Any] = {"subgroup_variable": key[0], "subgroup_level": key[1]}
        for prefix, item in (("ptb", row), ("lbw", other)):
            output.update({
                f"{prefix}_n": item["n"], f"{prefix}_events": item["events"], f"{prefix}_prevalence": item["prevalence"],
                f"{prefix}_performance_reported": item["performance_reported"], f"{prefix}_suppression_reason": item["suppression_reason"],
                f"{prefix}_auroc": item["auroc"], f"{prefix}_auroc_ci_lower": item["auroc_ci_lower"], f"{prefix}_auroc_ci_upper": item["auroc_ci_upper"],
                f"{prefix}_brier_score": item["brier_score"], f"{prefix}_calibration_intercept": item["calibration_intercept"], f"{prefix}_calibration_slope": item["calibration_slope"],
                f"{prefix}_threshold": item["threshold"], f"{prefix}_sensitivity": item["sensitivity_at_threshold"],
                f"{prefix}_false_negative_rate": item["false_negative_rate_at_threshold"], f"{prefix}_positive_predictive_value": item["positive_predictive_value_at_threshold"],
            })
        rows.append(output)
    return rows


def latex_escape(text: object) -> str:
    value = str(text)
    for source, target in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        value = value.replace(source, target)
    return value


def write_subgroup_latex(path: Path, rows: list[dict[str, Any]]) -> None:
    header = "Subgroup & Level & PTB n/events & PTB AUROC (95\\% CI) & PTB FNR & LBW AUROC (95\\% CI) / FNR \\\\"
    lines = [
        "% Generated automatically; complete focused subgroup table.",
        "\\begin{longtable}{llrrrr}",
        "\\caption{Focused subgroup audit for the locked prenatal PTB and LBW models}\\label{tab:focused-subgroup-audit}\\\\",
        "\\toprule",
        header,
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        header,
        "\\midrule",
        "\\endhead",
    ]
    for row in rows:
        ptb_auc = f"{float(row['ptb_auroc']):.3f} ({float(row['ptb_auroc_ci_lower']):.3f}--{float(row['ptb_auroc_ci_upper']):.3f})"
        lbw = f"{float(row['lbw_auroc']):.3f} ({float(row['lbw_auroc_ci_lower']):.3f}--{float(row['lbw_auroc_ci_upper']):.3f}) / {float(row['lbw_false_negative_rate']):.3f}"
        lines.append(" & ".join([latex_escape(human(str(row["subgroup_variable"]))), latex_escape(row["subgroup_level"]), f"{int(row['ptb_n']):,}/{int(row['ptb_events']):,}", latex_escape(ptb_auc), f"{float(row['ptb_false_negative_rate']):.3f}", latex_escape(lbw)]) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\multicolumn{6}{p{0.96\\textwidth}}{\\footnotesize Note: FNR is the false-negative rate at the frozen outcome-specific threshold. Subgroup comparisons are descriptive; they do not establish causation or fairness. All prespecified subgroup levels are retained.}\\\\",
        "\\end{longtable}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def draw_subgroup(c: canvas.Canvas, width: float, height: float, rows: list[dict[str, str]], outcome: str) -> None:
    colour = BLUE if outcome == "PTB" else GREEN
    selected = [r for r in rows if r["analysis_id"] == f"{outcome.lower()}_prenatal"]
    selected.sort(key=lambda r: (VARIABLE_ORDER.index(r["subgroup_variable"]), next(i for i, x in enumerate(rows) if x is r)))
    top, bottom = 920, 55
    row_h = (top - bottom) / len(selected)
    auc_x, auc_w = 420, 205
    fnr_x, fnr_w = 685, 175
    auc_min, auc_max = 0.50, 0.72
    map_auc = lambda value: auc_x + (value - auc_min) / (auc_max - auc_min) * auc_w
    map_fnr = lambda value: fnr_x + value * fnr_w
    set_fill(c, NAVY); c.setFont("Helvetica-Bold", 11.5)
    c.drawString(20, 940, "Subgroup variable"); c.drawString(140, 940, "Level"); c.drawRightString(320, 940, "n"); c.drawRightString(385, 940, "Events")
    c.drawCentredString(auc_x + auc_w / 2, 940, "AUROC (95% CI)"); c.drawCentredString(fnr_x + fnr_w / 2, 940, "False-negative rate")
    for tick in [0.50, 0.55, 0.60, 0.65, 0.70]:
        px = map_auc(tick); set_stroke(c, LIGHT_GREY); c.line(px, bottom, px, top); set_fill(c, GREY); c.setFont("Helvetica", 9); c.drawCentredString(px, bottom - 12, f"{tick:.2f}")
    for tick in [0, 0.25, 0.50, 0.75, 1.0]:
        px = map_fnr(tick); set_stroke(c, LIGHT_GREY); c.line(px, bottom, px, top); set_fill(c, GREY); c.drawCentredString(px, bottom - 12, f"{tick:.0%}")
    previous_variable = None
    group_index = -1
    for index, row in enumerate(selected):
        variable = row["subgroup_variable"]
        if variable != previous_variable:
            group_index += 1
            previous_variable = variable
        y = top - (index + 0.5) * row_h
        if group_index % 2 == 1:
            set_fill(c, "#F4F7F8"); c.rect(18, y - row_h / 2, width - 36, row_h, fill=1, stroke=0)
        set_fill(c, GREY)
        if index == 0 or selected[index - 1]["subgroup_variable"] != variable:
            variable_label = human(variable)
            c.setFont("Helvetica", fitted_font_size(variable_label, 108, 10.2))
            c.drawString(20, y - 2, variable_label)
        level_label = subgroup_level_label(row["subgroup_level"][:32])
        set_fill(c, BLACK); c.setFont("Helvetica", fitted_font_size(level_label, 128, 9.7)); c.drawString(140, y - 2, level_label)
        c.setFont("Helvetica", 10.2)
        c.drawRightString(320, y - 2, f"{int(row['n']):,}"); c.drawRightString(385, y - 2, f"{int(row['events']):,}")
        if row["performance_reported"].lower() == "true":
            estimate, lower, upper = f(row, "auroc"), f(row, "auroc_ci_lower"), f(row, "auroc_ci_upper")
            set_stroke(c, colour); c.setLineWidth(1.5); c.line(map_auc(lower), y, map_auc(upper), y); marker(c, map_auc(estimate), y, colour, radius=3.2)
            marker(c, map_fnr(f(row, "false_negative_rate_at_threshold")), y, RED, radius=3.2)
        else:
            set_fill(c, RED); c.setFont("Helvetica-Oblique", 9.5); c.drawString(auc_x, y - 2, f"Suppressed: {row['suppression_reason']}")


CAPTIONS = {
    "F9a_ebm_term_importance": "Figure 9a. Global term importance in the frozen prenatal Explainable Boosting Machine models. Importance is the mean absolute additive contribution on the model log-odds scale. All main-effect terms are shown. Values describe reliance by the fitted model and must not be interpreted as causal effects, biological mechanisms or modifiable risk factors.",
    "F9b_ebm_feature_functions": "Figure 9b. EBM main-effect functions for maternal age and prepregnancy BMI in the prenatal PTB and LBW models. The y-axis is the centered additive contribution on the model log-odds scale. Pale bands are internal bagging bounds rather than inferential confidence intervals. Sparse outer ranges should be interpreted cautiously.",
    "F9c_hgb_permutation_importance": "Figure 9c. Raw-feature permutation importance for the frozen prenatal HGB models, calculated using deterministic 2023 samples of approximately 99,400 eligible records per outcome. Points show the mean AUROC reduction across five independent permutations and whiskers show the repeat range. Correlated predictors can share or mask importance; the results are non-causal.",
    "F9d_hgb_ale": "Figure 9d. First-order accumulated local effects for maternal age and prepregnancy BMI in the frozen prenatal HGB models. ALE was calculated in 2023 data on the final calibrated probability scale and centered at zero. The curves describe model behaviour within observed local predictor intervals and are not causal dose-response functions.",
    "F10_ptb_subgroup_audit": "Figure 10. Locked 2024 subgroup audit for the prenatal PTB HGB model. Every prespecified subgroup level is shown with its AUROC and 95% DeLong interval and false-negative rate at the unchanged PTB threshold. Differences are descriptive and can reflect prevalence, case mix and use of a common operating threshold; they do not establish causation or fairness.",
    "F11_lbw_subgroup_audit": "Figure 11. Locked 2024 subgroup audit for the prenatal LBW HGB model. Every prespecified subgroup level is shown with its AUROC and 95% DeLong interval and false-negative rate at the unchanged LBW threshold. Differences are descriptive and can reflect prevalence, case mix and use of a common operating threshold; they do not establish causation or fairness.",
}


def main() -> int:
    if OUTPUT.exists() and os.environ.get("REFRESH_FIGURES") != "1":
        raise FileExistsError(f"refusing to overwrite Phase C figure release: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    importance = read_csv(INTERPRET / "ebm_term_importance.csv")
    functions = read_csv(INTERPRET / "ebm_feature_functions.csv")
    permutation = read_csv(INTERPRET / "hgb_permutation_importance_2023.csv")
    ale = read_csv(INTERPRET / "hgb_ale_2023.csv")
    subgroup = read_csv(SUBGROUP_SOURCE)

    focused = focused_subgroup_rows(subgroup)
    focused_csv = INTERPRET / "focused_subgroup_summary.csv"
    focused_tex = INTERPRET / "focused_subgroup_summary.tex"
    write_csv(focused_csv, focused)
    write_subgroup_latex(focused_tex, focused)

    specifications = [
        ("F9a_ebm_term_importance", (1050, 500), lambda c, w, h: draw_f9a(c, w, h, importance)),
        ("F9b_ebm_feature_functions", (1050, 550), lambda c, w, h: draw_f9b(c, w, h, functions)),
        ("F9c_hgb_permutation_importance", (1050, 500), lambda c, w, h: draw_f9c(c, w, h, permutation)),
        ("F9d_hgb_ale", (1050, 550), lambda c, w, h: draw_f9d(c, w, h, ale)),
        ("F10_ptb_subgroup_audit", (900, 1000), lambda c, w, h: draw_subgroup(c, w, h, subgroup, "PTB")),
        ("F11_lbw_subgroup_audit", (900, 1000), lambda c, w, h: draw_subgroup(c, w, h, subgroup, "LBW")),
    ]
    outputs: list[Path] = [focused_csv, focused_tex]
    for name, size, draw in specifications:
        outputs.extend(render(name, size, draw))
    captions = OUTPUT / "captions.md"
    captions.write_text("# Phase C figure captions\n\n" + "\n\n".join(CAPTIONS[name] for name, _, _ in specifications) + "\n", encoding="utf-8")
    outputs.append(captions)

    plotted_data = {
        "F9a_ebm_term_importance": importance,
        "F9b_ebm_feature_functions": functions,
        "F9c_hgb_permutation_importance": permutation,
        "F9d_hgb_ale": ale,
        "F10_ptb_subgroup_audit": [r for r in subgroup if r["analysis_id"] == "ptb_prenatal"],
        "F11_lbw_subgroup_audit": [r for r in subgroup if r["analysis_id"] == "lbw_prenatal"],
    }
    data_path = OUTPUT / "phase_c_figure_data.json"
    data_path.write_text(json.dumps(plotted_data, indent=2) + "\n", encoding="utf-8")
    outputs.append(data_path)
    sources = [INTERPRET / "interpretability_manifest.json", INTERPRET / "ebm_term_importance.csv", INTERPRET / "ebm_feature_functions.csv", INTERPRET / "hgb_permutation_importance_2023.csv", INTERPRET / "hgb_ale_2023.csv", INTERPRET / "interpretability_sample_summary.csv", SUBGROUP_SOURCE]
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "phase": "C - interpretability and subgroup synthesis",
        "figure_count": len(specifications),
        "reporting_only": True,
        "locked_2024_used_for_interpretability": False,
        "locked_2024_used_for_prespecified_subgroup_audit": True,
        "model_calibration_or_threshold_change_performed": False,
        "all_prespecified_subgroup_levels_retained": True,
        "causal_interpretation_permitted": False,
        "source_hashes": {str(path.relative_to(ROOT)): sha256(path) for path in sources},
        "output_hashes": {str(path.relative_to(ROOT)): sha256(path) for path in outputs},
    }
    (OUTPUT / "phase_c_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: generated {len(specifications)} Phase C figures and focused subgroup table")
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
