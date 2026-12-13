
import cv2
import numpy as np
import tensorflow as tf
import csv
import os
from datetime import datetime

# Load trained model
model = tf.keras.models.load_model("best_emotion_model.keras")

# Emotion labels
emotion_labels = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

# CSV history file
CSV_FILE = "emotion_history.csv"

# Create CSV file if it does not exist
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Date",
            "Time",
            "Emotion",
            "Confidence"
        ])

# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Check detector
if face_detector.empty():
    print("Error: Face detector not loaded!")
    exit()

# Open webcam
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera could not be opened!")
    exit()

print("Real-time emotion detection started!")
print("Press Q to quit.")

last_emotion = ""
last_log_time = None

while True:

    success, frame = camera.read()

    if not success:
        print("Unable to read camera.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(40, 40)
    )

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(face, (48, 48))

        face = face.astype("float32") / 255.0

        face = np.expand_dims(face, axis=-1)
        face = np.expand_dims(face, axis=0)

        predictions = model.predict(face, verbose=0)

        emotion_index = np.argmax(predictions)

        emotion = emotion_labels[emotion_index]

        confidence = float(
            predictions[0][emotion_index] * 100
        )

        # Draw face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # Display emotion and confidence
        display_text = f"{emotion}: {confidence:.1f}%"

        cv2.putText(
            frame,
            display_text,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Save history when emotion changes
        current_time = datetime.now()

        should_log = (
            emotion != last_emotion
            or last_log_time is None
            or (current_time - last_log_time).total_seconds() >= 5
        )

        if should_log:

            with open(CSV_FILE, "a", newline="") as file:

                writer = csv.writer(file)

                writer.writerow([
                    current_time.strftime("%Y-%m-%d"),
                    current_time.strftime("%H:%M:%S"),
                    emotion,
                    round(confidence, 2)
                ])

            print(
                f"Saved: {emotion} - {confidence:.2f}%"
            )

            last_emotion = emotion
            last_log_time = current_time

    cv2.imshow(
        "AI Facial Emotion Recognition",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Camera stopped.")
print("Emotion history saved in:", CSV_FILE)
