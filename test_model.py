
import os
import mediapipe as mp

MODEL_PATH = "models/face_landmarker.task"

print("Checking model file...")

if not os.path.exists(MODEL_PATH):
    print("ERROR: Model file not found!")
else:
    print("Model file found!")

    try:
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=MODEL_PATH
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1
        )

        detector = mp.tasks.vision.FaceLandmarker.create_from_options(
            options
        )

        print("SUCCESS: MediaPipe model loaded!")

        detector.close()

    except Exception as error:
        print("MODEL ERROR:", error)

