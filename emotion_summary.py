
import pandas as pd
import os

CSV_FILE = "emotion_history.csv"


def emotion_summary():

    if not os.path.exists(CSV_FILE):
        print("Emotion history file not found!")
        return

    data = pd.read_csv(CSV_FILE)

    if data.empty:
        print("No emotion records found!")
        return

    total = len(data)

    emotion_counts = data["Emotion"].value_counts()

    percentages = (
        emotion_counts / total
    ) * 100

    average_confidence = data["Confidence"].mean()

    highest_emotion = emotion_counts.idxmax()
    lowest_emotion = emotion_counts.idxmin()

    print("\n================================")
    print("     EMOTION ANALYSIS SUMMARY")
    print("================================")

    print("Total Detections:", total)

    print("Most Detected Emotion:", highest_emotion)

    print("Least Detected Emotion:", lowest_emotion)

    print(
        "Average Confidence:",
        round(average_confidence, 2), "%"
    )

    print("\nEmotion-wise Analysis:")
    print("---------------------")

    for emotion, count in emotion_counts.items():

        percentage = percentages[emotion]

        print(
            f"{emotion}: {count} detections "
            f"({percentage:.2f}%)"
        )

    print("\n================================")


if __name__ == "__main__":
    emotion_summary()
