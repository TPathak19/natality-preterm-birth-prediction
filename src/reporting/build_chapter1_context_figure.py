#!/usr/bin/env python3
"""Build the Chapter 1 national birth-outcome context figure.

The values are published all-birth rates from the final NCHS natality
reports. They are contextual statistics, not outputs from the thesis cohort.
"""

from pathlib import Path

from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "reports" / "figures" / "chapter1"
PDF = OUTPUT / "F0_us_birth_outcome_rates.pdf"

NAVY = "#17365D"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREY = "#666666"
LIGHT_GREY = "#E6E6E6"
BLACK = "#1F1F1F"

YEARS = [2022, 2023, 2024]
PRETERM = [10.38, 10.41, 10.41]
LOW_BIRTHWEIGHT = [8.60, 8.58, 8.52]


def x_position(year: int, left: float, width: float) -> float:
    return left + (year - YEARS[0]) / (YEARS[-1] - YEARS[0]) * width


def y_position(value: float, bottom: float, height: float) -> float:
    return bottom + value / 12.0 * height


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    width, height = 500, 285
    chart = canvas.Canvas(str(PDF), pagesize=(width, height), pageCompression=1)
    chart.setTitle("US preterm birth and low birthweight rates, 2022-2024")

    left, bottom, plot_width, plot_height = 62, 58, 392, 167

    chart.setFillColor(NAVY)
    chart.setFont("Helvetica-Bold", 14)
    chart.drawString(left, 258, "US birth-outcome context, 2022 to 2024")
    chart.setFillColor(GREY)
    chart.setFont("Helvetica", 8.5)
    chart.drawString(left, 244, "Final national rates among all registered births")

    for tick in [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]:
        y = y_position(tick, bottom, plot_height)
        chart.setStrokeColor(LIGHT_GREY)
        chart.setLineWidth(0.7)
        chart.line(left, y, left + plot_width, y)
        chart.setFillColor(GREY)
        chart.setFont("Helvetica", 8)
        chart.drawRightString(left - 8, y - 3, f"{tick:.0f}")

    chart.setStrokeColor(GREY)
    chart.line(left, bottom, left, bottom + plot_height)
    chart.line(left, bottom, left + plot_width, bottom)
    chart.saveState()
    chart.translate(19, bottom + plot_height / 2)
    chart.rotate(90)
    chart.setFillColor(BLACK)
    chart.setFont("Helvetica", 9)
    chart.drawCentredString(0, 0, "Percentage of births")
    chart.restoreState()

    for year in YEARS:
        x = x_position(year, left, plot_width)
        chart.setStrokeColor(GREY)
        chart.line(x, bottom, x, bottom - 4)
        chart.setFillColor(BLACK)
        chart.setFont("Helvetica", 8.5)
        chart.drawCentredString(x, bottom - 17, str(year))

    for values, colour, label in [
        (PRETERM, BLUE, "Preterm birth"),
        (LOW_BIRTHWEIGHT, ORANGE, "Low birthweight"),
    ]:
        points = [
            (x_position(year, left, plot_width), y_position(value, bottom, plot_height))
            for year, value in zip(YEARS, values)
        ]
        chart.setStrokeColor(colour)
        chart.setFillColor(colour)
        chart.setLineWidth(2.2)
        path = chart.beginPath()
        path.moveTo(*points[0])
        for point in points[1:]:
            path.lineTo(*point)
        chart.drawPath(path, fill=0, stroke=1)
        for (x, y), value in zip(points, values):
            chart.circle(x, y, 3.7, fill=1, stroke=0)
            chart.setFont("Helvetica-Bold", 8)
            chart.drawCentredString(x, y + 8, f"{value:.2f}%")

        legend_x = left + (0 if label == "Preterm birth" else 155)
        chart.setLineWidth(2.2)
        chart.line(legend_x, 231, legend_x + 18, 231)
        chart.circle(legend_x + 9, 231, 3.2, fill=1, stroke=0)
        chart.setFillColor(BLACK)
        chart.setFont("Helvetica", 8.5)
        chart.drawString(legend_x + 24, 228, label)

    chart.setFillColor(GREY)
    chart.setFont("Helvetica", 6.8)
    chart.drawString(
        left,
        19,
        "Source: NCHS Births: Final Data for 2022, 2023 and 2024. Rates include singleton and multiple births.",
    )
    chart.save()
    print(PDF)


if __name__ == "__main__":
    main()
