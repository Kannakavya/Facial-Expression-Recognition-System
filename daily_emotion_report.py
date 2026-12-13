
import pandas as pd
import os

CSV_FILE = "emotion_history.csv"
REPORT_FILE = "daily_emotion_report.csv"


def generate_daily_report():

    if not os.path.exists(CSV_FILE):
        print("Emotion history file not found!")
        return

    data = pd.read_csv(CSV_FILE)

    if data.empty:
        print("No emotion records available!")
        return

    # Combine date and emotion counts
    report = pd.crosstab(
        data["Date"],
        data["Emotion"]
    )

    # Add total detections for each date
    report["Total"] = report.sum(axis=1)

    print("\nDAILY EMOTION REPORT")
    print("--------------------")

    print(report)

    # Save report
    report.to_csv(REPORT_FILE)

    print("\nDaily report generated successfully!")
    print("Saved as:", REPORT_FILE)


if __name__ == "__main__":
    generate_daily_report()
