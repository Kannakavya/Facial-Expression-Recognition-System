
import tkinter as tk
from tkinter import messagebox
import cv2
import mediapipe as mp
import math
import time
import csv
import os
from datetime import datetime
from PIL import Image, ImageTk


# ---------------- CONFIGURATION ----------------

MODEL_PATH = os.path.join("models", "face_landmarker.task")
CSV_FILE = "face_action_history.csv"

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

EAR_THRESHOLD = 0.20
MOUTH_THRESHOLD = 0.12

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


# ---------------- CALCULATIONS ----------------

def distance(p1, p2):
    return math.sqrt(
        (p1.x - p2.x) ** 2 +
        (p1.y - p2.y) ** 2
    )


def calculate_ear(landmarks, indices):
    p1, p2, p3, p4, p5, p6 = [
        landmarks[i] for i in indices
    ]

    vertical1 = distance(p2, p6)
    vertical2 = distance(p3, p5)
    horizontal = distance(p1, p4)

    if horizontal == 0:
        return 0

    return (vertical1 + vertical2) / (2 * horizontal)


def calculate_mouth_ratio(landmarks):
    top = landmarks[13]
    bottom = landmarks[14]
    left = landmarks[61]
    right = landmarks[291]

    width = distance(left, right)

    if width == 0:
        return 0

    return distance(top, bottom) / width


# ---------------- MAIN DASHBOARD ----------------

class FaceActionDashboard:

    def __init__(self, root):

        self.root = root
        self.root.title("AI Face Action Detection System")
        self.root.geometry("1100x720")
        self.root.configure(bg="#17202A")

        self.running = False
        self.cap = None
        self.landmarker = None
        self.photo = None

        self.blink_count = 0
        self.eye_closed = False

        self.previous_state = ""

        self.create_interface()

    # ---------------- GUI ----------------

    def create_interface(self):

        title = tk.Label(
            self.root,
            text="AI FACE ACTION DETECTION",
            font=("Arial", 23, "bold"),
            bg="#17202A",
            fg="white"
        )
        title.pack(pady=15)

        main_frame = tk.Frame(
            self.root,
            bg="#17202A"
        )
        main_frame.pack(fill="both", expand=True, padx=15)

        # Camera panel

        camera_frame = tk.Frame(
            main_frame,
            bg="#263747",
            width=650,
            height=500
        )
        camera_frame.pack(
            side="left",
            padx=10,
            pady=10
        )
        camera_frame.pack_propagate(False)

        tk.Label(
            camera_frame,
            text="LIVE CAMERA",
            font=("Arial", 16, "bold"),
            bg="#263747",
            fg="white"
        ).pack(pady=10)

        self.camera_label = tk.Label(
            camera_frame,
            text="Camera is stopped",
            bg="black",
            fg="white",
            font=("Arial", 16)
        )
        self.camera_label.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )

        # Status panel

        status_frame = tk.Frame(
            main_frame,
            bg="#263747",
            width=350
        )
        status_frame.pack(
            side="right",
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )

        tk.Label(
            status_frame,
            text="DETECTION RESULTS",
            font=("Arial", 16, "bold"),
            bg="#263747",
            fg="white"
        ).pack(pady=15)

        self.status_labels = {}

        status_items = [
            "Face",
            "Eyes",
            "Blink Count",
            "Mouth",
            "Smile",
            "Head Direction"
        ]

        for item in status_items:

            label = tk.Label(
                status_frame,
                text=item + ": Waiting",
                font=("Arial", 13),
                bg="#263747",
                fg="#00FFAA",
                anchor="w"
            )

            label.pack(
                fill="x",
                padx=15,
                pady=12
            )

            self.status_labels[item] = label

        # Buttons

        button_frame = tk.Frame(
            self.root,
            bg="#17202A"
        )
        button_frame.pack(pady=15)

        tk.Button(
            button_frame,
            text="START DETECTION",
            command=self.start_detection,
            font=("Arial", 13, "bold"),
            bg="#229954",
            fg="white",
            width=20
        ).pack(side="left", padx=15)

        tk.Button(
            button_frame,
            text="STOP DETECTION",
            command=self.stop_detection,
            font=("Arial", 13, "bold"),
            bg="#C0392B",
            fg="white",
            width=20
        ).pack(side="left", padx=15)

        self.message_label = tk.Label(
            self.root,
            text="Click Start Detection",
            font=("Arial", 11),
            bg="#17202A",
            fg="white"
        )
        self.message_label.pack(pady=5)

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close_application
        )

    # ---------------- START ----------------

    def start_detection(self):

        if self.running:
            return

        if not os.path.exists(MODEL_PATH):
            messagebox.showerror(
                "Model Missing",
                "Cannot find models/face_landmarker.task"
            )
            return

        try:

            self.message_label.config(
                text="Opening camera..."
            )

            self.cap = cv2.VideoCapture(
                CAMERA_INDEX,
                cv2.CAP_DSHOW
            )

            self.cap.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                CAMERA_WIDTH
            )

            self.cap.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                CAMERA_HEIGHT
            )

            if not self.cap.isOpened():
                raise RuntimeError(
                    "Camera could not be opened"
                )

            # MediaPipe setup

            BaseOptions = mp.tasks.BaseOptions
            FaceLandmarker = mp.tasks.vision.FaceLandmarker
            FaceLandmarkerOptions = (
                mp.tasks.vision.FaceLandmarkerOptions
            )
            RunningMode = mp.tasks.vision.RunningMode

            options = FaceLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=MODEL_PATH
                ),
                running_mode=RunningMode.VIDEO,
                num_faces=1
            )

            self.landmarker = FaceLandmarker.create_from_options(
                options
            )

            self.running = True
            self.message_label.config(
                text="AI detection is running"
            )

            self.update_frame()

        except Exception as error:

            self.release_resources()

            messagebox.showerror(
                "Camera Error",
                str(error)
            )

            self.message_label.config(
                text="Unable to start detection"
            )

    # ---------------- UPDATE CAMERA ----------------

    def update_frame(self):

        if not self.running:
            return

        try:

            if self.cap is None or not self.cap.isOpened():
                raise RuntimeError("Camera connection lost")

            success, frame = self.cap.read()

            if not success:
                self.root.after(30, self.update_frame)
                return

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp = int(time.monotonic() * 1000)

            results = self.landmarker.detect_for_video(
                mp_image,
                timestamp
            )

            if results.face_landmarks:

                landmarks = results.face_landmarks[0]

                self.detect_actions(
                    landmarks,
                    frame
                )

            else:

                self.update_status(
                    "Face", "Not Detected"
                )

                self.update_status(
                    "Eyes", "Not Detected"
                )

                self.update_status(
                    "Mouth", "Not Detected"
                )

                self.update_status(
                    "Smile", "Unknown"
                )

                self.update_status(
                    "Head Direction", "Unknown"
                )

            # Display camera

            display_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            image = Image.fromarray(display_frame)

            image.thumbnail((620, 430))

            self.photo = ImageTk.PhotoImage(image)

            self.camera_label.config(
                image=self.photo,
                text=""
            )

            # Schedule next frame

            if self.running:
                self.root.after(
                    15,
                    self.update_frame
                )

        except Exception as error:

            self.running = False

            self.release_resources()

            self.message_label.config(
                text="Detection stopped due to an error"
            )

            messagebox.showerror(
                "Detection Error",
                str(error)
            )

    # ---------------- ACTION DETECTION ----------------

    def detect_actions(self, landmarks, frame):

        # Face

        self.update_status("Face", "Detected")

        # Eye blink detection

        left_ear = calculate_ear(
            landmarks,
            LEFT_EYE
        )

        right_ear = calculate_ear(
            landmarks,
            RIGHT_EYE
        )

        ear = (left_ear + right_ear) / 2

        if ear < EAR_THRESHOLD:

            eye_status = "Closed"

            if not self.eye_closed:
                self.blink_count += 1

            self.eye_closed = True

        else:

            eye_status = "Open"
            self.eye_closed = False

        self.update_status(
            "Eyes", eye_status
        )

        self.update_status(
            "Blink Count", str(self.blink_count)
        )

        # Mouth detection

        mouth_ratio = calculate_mouth_ratio(
            landmarks
        )

        if mouth_ratio > MOUTH_THRESHOLD:
            mouth_status = "Open"
        else:
            mouth_status = "Closed"

        self.update_status(
            "Mouth", mouth_status
        )

        # Approximate smile detection

        left_corner = landmarks[61]
        right_corner = landmarks[291]
        upper_lip = landmarks[13]
        lower_lip = landmarks[14]

        mouth_width = distance(
            left_corner,
            right_corner
        )

        mouth_height = distance(
            upper_lip,
            lower_lip
        )

        if mouth_height > 0:

            smile_ratio = mouth_width / mouth_height

            corner_lift = (
                (left_corner.y + right_corner.y) / 2
                - upper_lip.y
            )

            if (
                smile_ratio > 4.0
                and corner_lift > 0.015
                and mouth_status == "Closed"
            ):
                smile_status = "Possible Smile"
            else:
                smile_status = "No Smile"

        else:
            smile_status = "Unknown"

        self.update_status(
            "Smile", smile_status
        )

        # Head direction approximation

        nose = landmarks[1]

        eye_center_x = (
            landmarks[33].x +
            landmarks[263].x
        ) / 2

        eye_center_y = (
            landmarks[33].y +
            landmarks[263].y
        ) / 2

        horizontal = nose.x - eye_center_x
        vertical = nose.y - eye_center_y

        if horizontal > 0.035:
            direction = "Right"

        elif horizontal < -0.035:
            direction = "Left"

        elif vertical > 0.13:
            direction = "Down"

        elif vertical < 0.08:
            direction = "Up"

        else:
            direction = "Center"

        self.update_status(
            "Head Direction", direction
        )

        # Draw landmarks

        height, width, _ = frame.shape

        for index in [
            1, 13, 14, 33, 263, 61, 291
        ]:

            point = landmarks[index]

            x = int(point.x * width)
            y = int(point.y * height)

            cv2.circle(
                frame,
                (x, y),
                3,
                (0, 255, 0),
                -1
            )

        # Save history when state changes

        state = (
            eye_status,
            mouth_status,
            smile_status,
            direction
        )

        if state != self.previous_state:

            self.save_history(
                eye_status,
                mouth_status,
                smile_status,
                direction
            )

            self.previous_state = state

    # ---------------- STATUS ----------------

    def update_status(self, name, value):

        self.status_labels[name].config(
            text=f"{name}: {value}"
        )

    # ---------------- CSV HISTORY ----------------

    def save_history(
        self,
        eyes,
        mouth,
        smile,
        direction
    ):

        file_exists = os.path.exists(CSV_FILE)

        try:

            with open(
                CSV_FILE,
                "a",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.writer(file)

                if not file_exists:

                    writer.writerow([
                        "Date",
                        "Time",
                        "Eyes",
                        "Mouth",
                        "Smile",
                        "Head Direction"
                    ])

                now = datetime.now()

                writer.writerow([
                    now.strftime("%Y-%m-%d"),
                    now.strftime("%H:%M:%S"),
                    eyes,
                    mouth,
                    smile,
                    direction
                ])

        except OSError as error:
            print("CSV Error:", error)

    # ---------------- STOP ----------------

    def release_resources(self):

        if self.cap is not None:

            self.cap.release()
            self.cap = None

        if self.landmarker is not None:

            try:
                self.landmarker.close()
            except Exception as error:
                print("Landmarker close error:", error)

            self.landmarker = None

        cv2.destroyAllWindows()

    def stop_detection(self):

        self.running = False

        self.release_resources()

        self.camera_label.config(
            image="",
            text="Camera is stopped"
        )

        self.photo = None

        self.message_label.config(
            text="Detection stopped"
        )

    # ---------------- CLOSE APPLICATION ----------------

    def close_application(self):

        self.running = False

        self.release_resources()

        self.root.destroy()


# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":

    root = tk.Tk()

    app = FaceActionDashboard(root)

    root.mainloop()
