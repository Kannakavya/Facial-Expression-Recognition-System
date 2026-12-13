
import pandas as pd
import matplotlib.pyplot as plt
import os

CSV_FILE = "emotion_history.csv"

if not os.path.exists(CSV_FILE):
    print("Emotion history file not found!")
    exit()

# Read emotion history
data = pd.read_csv(CSV_FILE)

if data.empty:
    print("No emotion records available!")
    exit()

# Count each emotion
emotion_counts = data["Emotion"].value_counts()

print("\nFACIAL EMOTION STATISTICS")
print("-------------------------")

print(emotion_counts)

# Display bar chart
plt.figure(figsize=(10, 6))

emotion_counts.plot(
    kind="bar",
    title="Facial Emotion Detection Statistics"
)

plt.xlabel("Emotions")
plt.ylabel("Number of Detections")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("emotion_statistics.png")

plt.show()

print("\nGraph saved as emotion_statistics.png")
