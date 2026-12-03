"""Generate the proposal's adapted CRISP-DM research workflow figure."""

from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "docs" / "proposal" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT = OUTPUT_DIR / "research_workflow.pdf"

WIDTH, HEIGHT = 760, 420
c = canvas.Canvas(str(OUTPUT), pagesize=(WIDTH, HEIGHT))
c.setTitle("Adapted CRISP-DM research workflow")

navy = HexColor("#334E68")
blue = HexColor("#2A7F9E")
green = HexColor("#3E8E7E")
amber = HexColor("#B7791F")
purple = HexColor("#6B5B95")
muted = HexColor("#52667A")
line = HexColor("#9FB3C8")


def box(x, y, w, h, number, title_lines, detail_lines, colour):
    c.setFillColor(HexColor("#F7F9FB"))
    c.setStrokeColor(colour)
    c.setLineWidth(1.2)
    c.roundRect(x, y, w, h, 7, fill=1, stroke=1)
    c.setFillColor(colour)
    c.circle(x + 20, y + h - 20, 10, fill=1, stroke=0)
    c.setFillColor(white)
    c.setFont("Helvetica-Bold", 8)
    c.drawCentredString(x + 20, y + h - 23, str(number))
    c.setFillColor(navy)
    c.setFont("Helvetica-Bold", 9.1)
    ty = y + h - 24
    for text in title_lines:
        c.drawString(x + 38, ty, text)
        ty -= 12
    c.setFillColor(muted)
    c.setFont("Helvetica", 7.8)
    ty -= 4
    for text in detail_lines:
        c.drawString(x + 14, ty, text)
        ty -= 10.5


def arrow(x1, y1, x2, y2, colour=line):
    c.setStrokeColor(colour)
    c.setFillColor(colour)
    c.setLineWidth(1.25)
    c.line(x1, y1, x2, y2)
    if abs(x2 - x1) >= abs(y2 - y1):
        direction = 1 if x2 > x1 else -1
        c.line(x2, y2, x2 - 6 * direction, y2 + 3.5)
        c.line(x2, y2, x2 - 6 * direction, y2 - 3.5)
    else:
        direction = 1 if y2 > y1 else -1
        c.line(x2, y2, x2 - 3.5, y2 - 6 * direction)
        c.line(x2, y2, x2 + 3.5, y2 - 6 * direction)


w, h = 164, 100
xs = [22, 206, 390, 574]
top_y, bottom_y = 252, 90

nodes = [
    (xs[0], top_y, 1, ["Research understanding"],
     ["Define intended use, outcomes,", "prediction time and constraints"], navy),
    (xs[1], top_y, 2, ["Data understanding"],
     ["Audit 2022-2024 guides, coding,", "reporting flags and missingness"], blue),
    (xs[2], top_y, 3, ["Data preparation and", "leakage audit"],
     ["Harmonise cohorts and classify", "predictors by availability time"], blue),
    (xs[3], top_y, 4, ["Model development"],
     ["Fit prespecified models using", "the 2022 development cohort"], green),
    (xs[3], bottom_y, 5, ["Selection and calibration"],
     ["Use 2023 only for tuning,", "thresholds and recalibration"], green),
    (xs[2], bottom_y, 6, ["Locked temporal evaluation"],
     ["Evaluate once on untouched", "2024 outcomes; no model changes"], amber),
    (xs[1], bottom_y, 7, ["Audit, interpretation and", "reporting"],
     ["Subgroups, sensitivity analyses,", "TRIPOD+AI and dissertation"], purple),
]

for x, y, number, title, detail, colour in nodes:
    box(x, y, w, h, number, title, detail, colour)

arrow(xs[0] + w, top_y + h / 2, xs[1], top_y + h / 2)
arrow(xs[1] + w, top_y + h / 2, xs[2], top_y + h / 2)
arrow(xs[2] + w, top_y + h / 2, xs[3], top_y + h / 2)
arrow(xs[3] + w / 2, top_y, xs[3] + w / 2, bottom_y + h)
arrow(xs[3], bottom_y + h / 2, xs[2] + w, bottom_y + h / 2)
arrow(xs[2], bottom_y + h / 2, xs[1] + w, bottom_y + h / 2)

# Controlled iteration before the analysis lock.
c.setStrokeColor(HexColor("#7B8794"))
c.setLineWidth(0.9)
c.setDash(3, 2)
path = c.beginPath()
path.moveTo(xs[3] + 40, bottom_y)
path.lineTo(xs[3] + 40, 48)
path.lineTo(xs[2] + w / 2, 48)
path.lineTo(xs[2] + w / 2, top_y)
c.drawPath(path, fill=0, stroke=1)
c.setDash()
c.setFillColor(HexColor("#7B8794"))
c.setFont("Helvetica-Oblique", 7.5)
c.drawCentredString(493, 34, "Iteration is permitted using 2022-2023 only, before the pipeline is locked")

c.setFillColor(navy)
c.setFont("Helvetica-Bold", 10)
c.drawString(22, 391, "Adapted CRISP-DM workflow for leakage-safe temporal validation")
c.setFillColor(muted)
c.setFont("Helvetica", 8)
c.drawRightString(WIDTH - 22, 391, "The 2024 cohort remains untouched until final evaluation")

c.showPage()
c.save()
