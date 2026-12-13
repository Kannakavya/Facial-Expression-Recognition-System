
import cv2
import numpy as np
import tensorflow as tf
from datetime import datetime
import csv
import os

# File names
MODEL_FILE = "best_emotion_model.keras"
CSV_FILE = "live_emotion_monitor.csv"

# Emotion classes (same order used during training)
EMOTIONS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

# Load trained model
print("Loading emotion detection model...")

model = tf.keras.models.load_model(MODEL_FILE)

print("Model loaded successfully!")

# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    print("Face detector could not be loaded!")
    exit()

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

# Open webcam using DirectShow
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():

    print("Camera could not be opened!")
    exit()

print("\nLive Emotion Monitor Started")
print("Press Q to stop the camera")

# Last logged time
last_logged = ""

while True:

    success, frame = camera.read()

    if not success:

        print("Camera reading failed!")
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Detect faces
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(40, 40)
    )

    for (x, y, w, h) in faces:

        # Extract face
        face = gray[y:y+h, x:x+w]

        # Resize to model input size
        face = cv2.resize(
            face,
            (48, 48)
        )

        # Normalize pixel values
        face = face.astype("float32") / 255.0

        # Prepare input shape
        face = np.expand_dims(face, axis=-1)
        face = np.expand_dims(face, axis=0)

        # Predict emotion
        prediction = model.predict(
            face,
            verbose=0
        )

        emotion_index = np.argmax(prediction)

        emotion = EMOTIONS[emotion_index]

        confidence = float(
            prediction[0][emotion_index] * 100
        )

        # Current date and time
        now = datetime.now()

        date = now.strftime("%Y-%m-%d")
        time = now.strftime("%H:%M:%S")

        # Draw face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # Display emotion
        cv2.putText(
            frame,
            f"{emotion} ({confidence:.1f}%)",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Display date and time
        cv2.putText(
            frame,
            time,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # Save one record per second
        if last_logged != time:

            with open(CSV_FILE, "a", newline="") as file:

                writer = csv.writer(file)

                writer.writerow([
                    date,
                    time,
                    emotion,
                    round(confidence, 2)
                ])

            last_logged = time

    # Show webcam window
    cv2.imshow(
        "Live Emotion Monitor",
        frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
camera.release()
cv2.destroyAllWindows()

print("\nLive Emotion Monitor Stopped")
print("Emotion history saved in:", CSV_FILE)
