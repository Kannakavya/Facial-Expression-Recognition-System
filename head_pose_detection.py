
import cv2
import mediapipe as mp
import time

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/face_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_faces=1
)

# Webcam setup
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("Head Movement Detection Started")
print("Press Q to quit")

start_time = time.perf_counter()

with FaceLandmarker.create_from_options(options) as landmarker:

    while True:

        success, frame = cap.read()

        if not success:
            print("Cannot read webcam frame")
            break

        height, width, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(
            (time.perf_counter() - start_time) * 1000
        )

        result = landmarker.detect_for_video(
            mp_image, timestamp
        )

        head_status = "No Face"

        if result.face_landmarks:

            landmarks = result.face_landmarks[0]

            # Nose tip landmark
            nose = landmarks[1]

            # Face center reference
            left_eye = landmarks[33]
            right_eye = landmarks[263]

            eye_center_x = (
                left_eye.x + right_eye.x
            ) / 2

            eye_center_y = (
                left_eye.y + right_eye.y
            ) / 2

            # Nose position relative to eye center
            horizontal_difference = nose.x - eye_center_x
            vertical_difference = nose.y - eye_center_y

            # Basic head direction estimate
            if horizontal_difference > 0.035:
                head_status = "Head Right"

            elif horizontal_difference < -0.035:
                head_status = "Head Left"

            elif vertical_difference > 0.13:
                head_status = "Head Down"

            elif vertical_difference < 0.08:
                head_status = "Head Up"

            else:
                head_status = "Head Center"

            # Draw nose point
            x = int(nose.x * width)
            y = int(nose.y * height)

            cv2.circle(
                frame,
                (x, y),
                6,
                (0, 255, 255),
                -1
            )

        # Display head movement
        cv2.putText(
            frame,
            head_status,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "AI Head Movement Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

print("Head Movement Detection Stopped")
