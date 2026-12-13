
import pandas as pd
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet

CSV_FILE = "emotion_history.csv"
PDF_FILE = "emotion_detection_report.pdf"


def generate_pdf():

    if not os.path.exists(CSV_FILE):
        print("Emotion history file not found!")
        return

    data = pd.read_csv(CSV_FILE)

    if data.empty:
        print("No emotion records available!")
        return

    pdf = SimpleDocTemplate(
        PDF_FILE,
        pagesize=A4
    )

    styles = getSampleStyleSheet()
    elements = []

    elements.append(
        Paragraph(
            "Facial Emotion Recognition Report",
            styles["Title"]
        )
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            f"Total Records: {len(data)}",
            styles["Heading2"]
        )
    )

    elements.append(Spacer(1, 15))

    # Prepare table
    table_data = [
        ["Date", "Time", "Emotion", "Confidence"]
    ]

    for _, row in data.iterrows():
        table_data.append([
            str(row["Date"]),
            str(row["Time"]),
            str(row["Emotion"]),
            f'{row["Confidence"]}%'
        ])

    report_table = Table(
        table_data,
        repeatRows=1
    )

    report_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 1, colors.grey),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("PADDING", (0, 0), (-1, -1), 8),
        ])
    )

    elements.append(report_table)

    pdf.build(elements)

    print("PDF report generated successfully!")
    print("File:", PDF_FILE)


if __name__ == "__main__":
    generate_pdf()
