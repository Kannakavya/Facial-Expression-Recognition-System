
import cv2
import numpy as np
import tensorflow as tf
import time

MODEL_FILE = "best_emotion_model.keras"

EMOTIONS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

print("Loading model...")

model = tf.keras.models.load_model(MODEL_FILE)

print("Model loaded successfully!")

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera could not be opened!")
    exit()

# Camera resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_count = 0
cached_faces = []
cached_predictions = []

start_time = time.time()
fps = 0

print("Optimized Emotion Detection Started")
print("Press Q to exit")

while True:

    success, frame = camera.read()

    if not success:
        print("Camera reading failed!")
        break

    frame_count += 1

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Detect and predict every second frame
    if frame_count % 2 == 0:

        cached_faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(40, 40)
        )

        cached_predictions = []

        for (x, y, w, h) in cached_faces:

            face = gray[y:y+h, x:x+w]

            face = cv2.resize(face, (48, 48))

            face = face.astype("float32") / 255.0

            face = np.expand_dims(face, axis=-1)
            face = np.expand_dims(face, axis=0)

            prediction = model.predict(
                face,
                verbose=0
            )

            emotion_index = np.argmax(prediction)

            emotion = EMOTIONS[emotion_index]

            confidence = float(
                prediction[0][emotion_index] * 100
            )

            cached_predictions.append(
                (emotion, confidence)
            )

    # Display cached predictions
    for (x, y, w, h), (emotion, confidence) in zip(
        cached_faces,
        cached_predictions
    ):

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"{emotion}: {confidence:.1f}%",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Calculate FPS
    elapsed = time.time() - start_time

    if elapsed >= 1:
        fps = frame_count / elapsed
        frame_count = 0
        start_time = time.time()

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "Optimized Emotion Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Emotion Detection Stopped")
