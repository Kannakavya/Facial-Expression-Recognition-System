
import pandas as pd
import os

CSV_FILE = "emotion_history.csv"
EXCEL_FILE = "emotion_detection_report.xlsx"


def export_to_excel():

    if not os.path.exists(CSV_FILE):
        print("Emotion history file not found!")
        return

    data = pd.read_csv(CSV_FILE)

    if data.empty:
        print("No emotion records available!")
        return

    # Create Excel report
    data.to_excel(
        EXCEL_FILE,
        index=False,
        sheet_name="Emotion Report"
    )

    print("\nExcel report created successfully!")
    print("File name:", EXCEL_FILE)

    print("\nReport Preview:")
    print(data.head())


if __name__ == "__main__":
    export_to_excel()
