
import tkinter as tk
from tkinter import messagebox
import subprocess
import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def open_module(filename):

    file_path = os.path.join(BASE_DIR, filename)

    if not os.path.exists(file_path):
        messagebox.showerror(
            "File Missing",
            f"{filename} was not found."
        )
        return

    try:
        subprocess.Popen(
            [sys.executable, file_path],
            cwd=BASE_DIR
        )

    except Exception as error:
        messagebox.showerror(
            "Application Error",
            str(error)
        )


root = tk.Tk()

root.title("AI Face Action Detection System")
root.geometry("850x650")
root.configure(bg="#17202A")

title = tk.Label(
    root,
    text="AI FACE ACTION DETECTION SYSTEM",
    font=("Arial", 23, "bold"),
    bg="#17202A",
    fg="white"
)
title.pack(pady=30)

subtitle = tk.Label(
    root,
    text="Real-Time Facial Action Monitoring",
    font=("Arial", 13),
    bg="#17202A",
    fg="#00FFAA"
)
subtitle.pack(pady=5)


def create_button(text, command):

    tk.Button(
        root,
        text=text,
        command=command,
        font=("Arial", 14, "bold"),
        bg="#2874A6",
        fg="white",
        activebackground="#1F618D",
        width=30,
        height=2,
        cursor="hand2"
    ).pack(pady=12)


create_button(
    "LIVE CAMERA DETECTION",
    lambda: open_module("face_action_dashboard.py")
)

create_button(
    "VIEW DETECTION HISTORY",
    lambda: open_module("view_history.py")
)

create_button(
    "DETECTION STATISTICS",
    lambda: open_module("detection_report.py")
)

create_button(
    "DETECTION GRAPH",
    lambda: open_module("detection_graph.py")
)


tk.Label(
    root,
    text="Developed using Python, OpenCV, MediaPipe and Tkinter",
    font=("Arial", 10),
    bg="#17202A",
    fg="white"
).pack(side="bottom", pady=20)


root.mainloop()
