"""Generate the proposal's programme-aligned research timeline as vector PDF."""

from datetime import datetime
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "docs" / "proposal" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT = OUTPUT_DIR / "research_timeline.pdf"


def date(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d")


tasks = [
    ("Proposal finalisation", "2026-08-11", "2026-08-19", "proposal"),
    ("Data ingestion and harmonisation", "2026-08-20", "2026-09-16", "data"),
    ("Leakage audit, preprocessing and EDA", "2026-09-03", "2026-09-30", "data"),
    ("Model development and 2023 validation", "2026-09-17", "2026-10-28", "analysis"),
    ("Locked 2024 temporal evaluation", "2026-10-29", "2026-11-11", "evaluation"),
    ("Equity audit and sensitivity analyses", "2026-11-05", "2026-11-18", "evaluation"),
    ("Dissertation writing and revision", "2026-09-10", "2026-12-01", "writing"),
    ("Video presentation and final QA", "2026-11-19", "2026-12-01", "writing"),
]

colours = {
    "proposal": "#334E68",
    "data": "#2A7F9E",
    "analysis": "#3E8E7E",
    "evaluation": "#B7791F",
    "writing": "#6B5B95",
}

legend_labels = {
    "proposal": "Proposal",
    "data": "Data preparation",
    "analysis": "Model development",
    "evaluation": "Evaluation",
    "writing": "Writing and submission",
}

milestones = [
    ("2026-08-19", "Proposal", "submission", "#9B2C2C"),
    ("2026-10-21", "Supervisor", "review gate", "#4A5568"),
    ("2026-11-11", "Evaluation", "review gate", "#4A5568"),
    ("2026-11-25", "Final draft", "review", "#4A5568"),
    ("2026-12-02", "Thesis + video", "submission", "#9B2C2C"),
]

WIDTH, HEIGHT = 778, 446
LEFT, RIGHT = 230, 18
BOTTOM, TOP = 78, 94
PLOT_W = WIDTH - LEFT - RIGHT
PLOT_H = HEIGHT - BOTTOM - TOP
START, END = date("2026-08-10"), date("2026-12-04")
TOTAL_DAYS = (END - START).days


def x_pos(value: datetime) -> float:
    return LEFT + ((value - START).days / TOTAL_DAYS) * PLOT_W


c = canvas.Canvas(str(OUTPUT), pagesize=(WIDTH, HEIGHT))
c.setTitle("Programme-aligned research timeline")

# Alternating lane shading and task labels.
lane_h = PLOT_H / len(tasks)
for i, (name, _, _, _) in enumerate(tasks):
    y = HEIGHT - TOP - (i + 1) * lane_h
    if i % 2 == 0:
        c.setFillColor(HexColor("#F5F7F9"))
        c.rect(LEFT, y, PLOT_W, lane_h, fill=1, stroke=0)
    c.setFillColor(HexColor("#243B53"))
    c.setFont("Helvetica", 8.5)
    c.drawRightString(LEFT - 10, y + lane_h / 2 - 3, name)

# Fortnightly grid and labels.
ticks = [
    "2026-08-10", "2026-08-24", "2026-09-07", "2026-09-21",
    "2026-10-05", "2026-10-19", "2026-11-02", "2026-11-16",
    "2026-11-30",
]
for tick in ticks:
    dt = date(tick)
    x = x_pos(dt)
    c.setStrokeColor(HexColor("#D7DEE5"))
    c.setLineWidth(0.55)
    c.line(x, BOTTOM, x, HEIGHT - TOP)
    c.setFillColor(HexColor("#52667A"))
    c.setFont("Helvetica", 7.6)
    c.drawCentredString(x, BOTTOM - 15, dt.strftime("%d %b"))

# Task bars.
for i, (_, start, end, category) in enumerate(tasks):
    y = HEIGHT - TOP - (i + 1) * lane_h + lane_h * 0.22
    x1, x2 = x_pos(date(start)), x_pos(date(end))
    c.setFillColor(HexColor(colours[category]))
    c.roundRect(x1, y, max(x2 - x1, 3), lane_h * 0.56, 2.5, fill=1, stroke=0)

# Milestone lines, diamonds and two-line labels.
label_y = HEIGHT - 42
for when, line1, line2, colour in milestones:
    x = x_pos(date(when))
    c.setStrokeColor(HexColor(colour))
    c.setLineWidth(0.7)
    c.setDash(2.5, 2.5)
    c.line(x, BOTTOM, x, HEIGHT - TOP + 7)
    c.setDash()
    c.setFillColor(HexColor(colour))
    size = 4.2
    cy = HEIGHT - TOP + 8
    path = c.beginPath()
    path.moveTo(x, cy + size)
    path.lineTo(x + size, cy)
    path.lineTo(x, cy - size)
    path.lineTo(x - size, cy)
    path.close()
    c.drawPath(path, fill=1, stroke=0)
    c.setFont("Helvetica-Bold", 6.8)
    # Keep edge labels inside the figure and separate the two late-November gates.
    if when == "2026-12-02":
        tx = WIDTH - RIGHT
        c.drawRightString(tx, label_y + 13, line1)
        c.setFont("Helvetica", 6.8)
        c.drawRightString(tx, label_y + 4, line2)
    else:
        tx = min(max(x, LEFT + 20), WIDTH - RIGHT - 26)
        if when == "2026-11-25":
            tx -= 25
        c.drawCentredString(tx, label_y, line1)
        c.setFont("Helvetica", 6.8)
        c.drawCentredString(tx, label_y - 9, line2)

# Axis title.
c.setFillColor(HexColor("#334E68"))
c.setFont("Helvetica", 8.2)
c.drawCentredString(LEFT + PLOT_W / 2, BOTTOM - 34, "2026 programme timeline")

# Compact legend.
legend_y = 17
keys = ["proposal", "data", "analysis", "evaluation", "writing"]
item_widths = [stringWidth(legend_labels[k], "Helvetica", 7.3) + 23 for k in keys]
legend_x = (WIDTH - sum(item_widths)) / 2
for key, item_w in zip(keys, item_widths):
    c.setFillColor(HexColor(colours[key]))
    c.rect(legend_x, legend_y, 11, 6.5, fill=1, stroke=0)
    c.setFillColor(HexColor("#334E68"))
    c.setFont("Helvetica", 7.3)
    c.drawString(legend_x + 15, legend_y - 0.2, legend_labels[key])
    legend_x += item_w

c.setStrokeColor(HexColor("#8091A5"))
c.setLineWidth(0.7)
c.line(LEFT, BOTTOM, LEFT + PLOT_W, BOTTOM)
c.showPage()
c.save()
