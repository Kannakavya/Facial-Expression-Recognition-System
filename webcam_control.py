
import tkinter as tk
from tkinter import messagebox
import cv2
import threading


class WebcamControl:

    def __init__(self, root):

        self.root = root
        self.root.title("Webcam Control")
        self.root.geometry("500x350")
        self.root.configure(bg="#eef3f8")

        self.camera = None
        self.running = False

        tk.Label(
            root,
            text="WEBCAM CONTROL PANEL",
            font=("Arial", 20, "bold"),
            bg="#eef3f8"
        ).pack(pady=30)

        self.status = tk.Label(
            root,
            text="Camera Status: STOPPED",
            font=("Arial", 14, "bold"),
            fg="red",
            bg="#eef3f8"
        )
        self.status.pack(pady=20)

        tk.Button(
            root,
            text="START CAMERA",
            font=("Arial", 12, "bold"),
            bg="green",
            fg="white",
            width=20,
            command=self.start_camera
        ).pack(pady=10)

        tk.Button(
            root,
            text="STOP CAMERA",
            font=("Arial", 12, "bold"),
            bg="red",
            fg="white",
            width=20,
            command=self.stop_camera
        ).pack(pady=10)

        tk.Button(
            root,
            text="EXIT",
            font=("Arial", 12),
            command=self.close
        ).pack(pady=10)

        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def start_camera(self):

        if self.running:
            return

        self.camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None
            messagebox.showerror(
                "Camera Error",
                "Unable to open webcam!"
            )
            return

        self.running = True

        self.status.config(
            text="Camera Status: RUNNING",
            fg="green"
        )

        threading.Thread(
            target=self.show_camera,
            daemon=True
        ).start()

    def show_camera(self):

        while self.running:

            success, frame = self.camera.read()

            if not success:
                break

            cv2.imshow("Webcam Preview", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.stop_camera()

    def stop_camera(self):

        self.running = False

        if self.camera is not None:
            self.camera.release()
            self.camera = None

        cv2.destroyAllWindows()

        self.status.config(
            text="Camera Status: STOPPED",
            fg="red"
        )

    def close(self):

        self.stop_camera()
        self.root.destroy()


root = tk.Tk()
app = WebcamControl(root)
root.mainloop()
