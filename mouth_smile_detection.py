
import cv2
import mediapipe as mp
import time
import math

# --------------------------------
# 1. MEDIAPIPE SETUP
# --------------------------------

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


# --------------------------------
# 2. DISTANCE FUNCTION
# --------------------------------

def distance(landmarks, point1, point2, width, height):

    x1 = landmarks[point1].x * width
    y1 = landmarks[point1].y * height

    x2 = landmarks[point2].x * width
    y2 = landmarks[point2].y * height

    return math.dist((x1, y1), (x2, y2))


# --------------------------------
# 3. START WEBCAM
# --------------------------------

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("Mouth and Smile Detection Started")
print("Press Q to quit")

start_time = time.perf_counter()


# --------------------------------
# 4. FACE LANDMARK DETECTION
# --------------------------------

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

        mouth_status = "No Face"
        smile_status = "Not Detected"

        # --------------------------------
        # 5. MOUTH AND SMILE DETECTION
        # --------------------------------

        if result.face_landmarks:

            landmarks = result.face_landmarks[0]

            # Mouth measurements
            mouth_height = distance(
                landmarks, 13, 14, width, height
            )

            mouth_width = distance(
                landmarks, 61, 291, width, height
            )

            mouth_ratio = mouth_height / mouth_width if mouth_width > 0 else 0

            # Mouth open or closed
            if mouth_ratio > 0.12:
                mouth_status = "Mouth Open"
            else:
                mouth_status = "Mouth Closed"

            # Smile measurements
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

            # Geometric smile estimate
            corner_y = (
                left_corner.y + right_corner.y
            ) / 2

            smile_curve = upper_lip.y - corner_y

            if smile_ratio > 4.0 and smile_curve > 0.005:
                smile_status = "Possible Smile"
            else:
                smile_status = "No Smile"

            # Draw mouth landmarks
            for index in [13, 14, 61, 291]:

                x = int(landmarks[index].x * width)
                y = int(landmarks[index].y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 255, 255),
                    -1
                )

            # Display measurements
            cv2.putText(
                frame,
                f"Mouth Ratio: {mouth_ratio:.3f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Smile Ratio: {smile_ratio:.2f}",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

        # --------------------------------
        # 6. DISPLAY RESULTS
        # --------------------------------

        cv2.putText(
            frame,
            mouth_status,
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            smile_status,
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow(
            "AI Mouth and Smile Detection",
            frame
        )

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


# --------------------------------
# 7. RELEASE RESOURCES
# --------------------------------

cap.release()
cv2.destroyAllWindows()

print("Mouth and Smile Detection Stopped")
