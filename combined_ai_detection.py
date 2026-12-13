
import cv2
import mediapipe as mp
import time
import math
import csv
import os
from datetime import datetime

# ==========================================
# 1. MEDIAPIPE CONFIGURATION
# ==========================================

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "models/face_landmarker.task"

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.VIDEO,
    num_faces=1
)


# ==========================================
# 2. DISTANCE FUNCTION
# ==========================================

def distance(landmarks, p1, p2, width, height):

    x1 = landmarks[p1].x * width
    y1 = landmarks[p1].y * height

    x2 = landmarks[p2].x * width
    y2 = landmarks[p2].y * height

    return math.dist((x1, y1), (x2, y2))


# ==========================================
# 3. EYE BLINK DETECTION
# ==========================================

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def calculate_ear(landmarks, points, width, height):

    vertical1 = distance(
        landmarks, points[1], points[5], width, height
    )

    vertical2 = distance(
        landmarks, points[2], points[4], width, height
    )

    horizontal = distance(
        landmarks, points[0], points[3], width, height
    )

    if horizontal == 0:
        return 0

    return (vertical1 + vertical2) / (2 * horizontal)


# ==========================================
# 4. CSV FILE CONFIGURATION
# ==========================================

csv_file = "face_action_history.csv"

file_exists = (
    os.path.exists(csv_file)
    and os.path.getsize(csv_file) > 0
)

csv_output = open(
    csv_file,
    "a",
    newline="",
    encoding="utf-8"
)

csv_writer = csv.writer(csv_output)

if not file_exists:

    csv_writer.writerow([
        "Date and Time",
        "Face Status",
        "Eye Status",
        "Blink Count",
        "Mouth Status",
        "Smile Status",
        "Head Movement"
    ])

    csv_output.flush()


# ==========================================
# 5. START WEBCAM
# ==========================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():

    print("Cannot open webcam")
    csv_output.close()
    exit()

print("AI Face Action Detection Started")
print("Press Q to quit")

blink_count = 0
eyes_closed = False

EAR_THRESHOLD = 0.20

start_time = time.perf_counter()
previous_state = None


# ==========================================
# 6. MAIN DETECTION
# ==========================================

try:

    with FaceLandmarker.create_from_options(options) as landmarker:

        while True:

            success, frame = cap.read()

            if not success:

                print("Cannot read webcam frame")
                break

            height, width, _ = frame.shape

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(
                (time.perf_counter() - start_time) * 1000
            )

            result = landmarker.detect_for_video(
                mp_image,
                timestamp
            )

            face_status = "No Face"
            eye_status = "Not Detected"
            mouth_status = "Not Detected"
            smile_status = "Not Detected"
            head_status = "Not Detected"

            smile_ratio = 0
            corner_lift = 0

            # ==================================
            # 7. FACE DETECTION
            # ==================================

            if result.face_landmarks:

                landmarks = result.face_landmarks[0]

                face_status = "Face Detected"

                # ==================================
                # 8. EYE BLINK DETECTION
                # ==================================

                left_ear = calculate_ear(
                    landmarks,
                    LEFT_EYE,
                    width,
                    height
                )

                right_ear = calculate_ear(
                    landmarks,
                    RIGHT_EYE,
                    width,
                    height
                )

                ear = (left_ear + right_ear) / 2

                if ear < EAR_THRESHOLD:

                    eye_status = "Eyes Closed"

                    if not eyes_closed:

                        blink_count += 1
                        eyes_closed = True

                else:

                    eye_status = "Eyes Open"
                    eyes_closed = False

                # ==================================
                # 9. MOUTH OPEN DETECTION
                # ==================================

                mouth_height = distance(
                    landmarks, 13, 14, width, height
                )

                mouth_width = distance(
                    landmarks, 61, 291, width, height
                )

                mouth_ratio = (
                    mouth_height / mouth_width
                    if mouth_width > 0 else 0
                )

                if mouth_ratio > 0.12:

                    mouth_status = "Mouth Open"

                else:

                    mouth_status = "Mouth Closed"

                # ==================================
                # 10. SMILE ESTIMATION
                # ==================================

                left_corner = landmarks[61]
                right_corner = landmarks[291]
                upper_lip = landmarks[13]
                lower_lip = landmarks[14]

                smile_width = math.dist(
                    (left_corner.x, left_corner.y),
                    (right_corner.x, right_corner.y)
                )

                smile_height = math.dist(
                    (upper_lip.x, upper_lip.y),
                    (lower_lip.x, lower_lip.y)
                )

                smile_ratio = (
                    smile_width / smile_height
                    if smile_height > 0 else 0
                )

                corner_y = (
                    left_corner.y + right_corner.y
                ) / 2

                corner_lift = (
                    upper_lip.y - corner_y
                )

                if (
                    smile_ratio > 4.0
                    and corner_lift > 0.015
                ):

                    smile_status = "Possible Smile"

                else:

                    smile_status = "No Smile"

                # ==================================
                # 11. HEAD MOVEMENT ESTIMATION
                # ==================================

                nose = landmarks[1]

                left_eye = landmarks[33]
                right_eye = landmarks[263]

                eye_center_x = (
                    left_eye.x + right_eye.x
                ) / 2

                eye_center_y = (
                    left_eye.y + right_eye.y
                ) / 2

                horizontal = nose.x - eye_center_x
                vertical = nose.y - eye_center_y

                if horizontal > 0.035:

                    head_status = "Right"

                elif horizontal < -0.035:

                    head_status = "Left"

                elif vertical > 0.13:

                    head_status = "Down"

                elif vertical < 0.08:

                    head_status = "Up"

                else:

                    head_status = "Center"

                # ==================================
                # 12. DRAW FACIAL LANDMARKS
                # ==================================

                for index in [
                    1, 13, 14, 33, 263, 61, 291
                ]:

                    x = int(
                        landmarks[index].x * width
                    )

                    y = int(
                        landmarks[index].y * height
                    )

                    cv2.circle(
                        frame,
                        (x, y),
                        3,
                        (0, 255, 255),
                        -1
                    )

            else:

                eyes_closed = False

            # ==================================
            # 13. SAVE RESULTS TO CSV
            # ==================================

            current_state = (
                face_status,
                eye_status,
                blink_count,
                mouth_status,
                smile_status,
                head_status
            )

            if current_state != previous_state:

                current_time = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

                csv_writer.writerow([
                    current_time,
                    face_status,
                    eye_status,
                    blink_count,
                    mouth_status,
                    smile_status,
                    head_status
                ])

                csv_output.flush()

                previous_state = current_state

            # ==================================
            # 14. DISPLAY RESULTS
            # ==================================

            display_text = [

                f"Face: {face_status}",
                f"Eyes: {eye_status}",
                f"Blink Count: {blink_count}",
                f"Mouth: {mouth_status}",
                f"Smile: {smile_status}",
                f"Head: {head_status}"

            ]

            for i, text in enumerate(display_text):

                cv2.putText(
                    frame,
                    text,
                    (20, 30 + i * 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            # Display smile measurements

            if face_status == "Face Detected":

                cv2.putText(
                    frame,
                    f"Smile Ratio: {smile_ratio:.2f}",
                    (20, 245),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Corner Lift: {corner_lift:.3f}",
                    (20, 275),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2
                )

            cv2.imshow(
                "Complete AI Face Action Detection",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):

                break

finally:

    # ==================================
    # 15. RELEASE RESOURCES
    # ==================================

    cap.release()
    csv_output.close()
    cv2.destroyAllWindows()

    print("Total Blink Count:", blink_count)
    print("Results saved in:", csv_file)
    print("AI Face Action Detection Stopped")
