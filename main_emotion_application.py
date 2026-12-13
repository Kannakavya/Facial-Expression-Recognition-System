
import tkinter as tk
from tkinter import messagebox
import subprocess
import sys
import os

# Project files
PROJECT_FILES = {
    "Live Emotion Detection": "realtime_emotion_detection.py",
    "Live Emotion Monitor": "live_emotion_monitor.py",
    "Emotion Dashboard": "emotion_dashboard.py",
    "View Emotion History": "view_emotion_history.py",
    "Search Emotion History": "search_emotion_history.py",
    "Emotion Statistics": "emotion_statistics.py",
    "Daily Emotion Report": "daily_emotion_report.py",
    "Emotion Summary": "emotion_summary.py",
    "Export Excel Report": "export_emotion_excel.py",
    "Export PDF Report": "export_emotion_pdf.py"
}


def open_feature(filename):

    if not os.path.exists(filename):
        messagebox.showerror(
            "File Not Found",
            f"{filename} was not found in the project folder."
        )
        return

    try:
        subprocess.Popen([sys.executable, filename])

    except Exception as e:
        messagebox.showerror("Error", str(e))


# Main window
root = tk.Tk()

root.title("AI Facial Emotion Recognition System")
root.geometry("750x700")
root.configure(bg="#eef3f8")

# Heading
heading = tk.Label(
    root,
    text="AI FACIAL EMOTION RECOGNITION",
    font=("Arial", 22, "bold"),
    bg="#eef3f8",
    fg="#183153"
)
heading.pack(pady=25)

subtitle = tk.Label(
    root,
    text="Intelligent Face Emotion Analysis System",
    font=("Arial", 12),
    bg="#eef3f8"
)
subtitle.pack(pady=5)

# Feature buttons
button_frame = tk.Frame(root, bg="#eef3f8")
button_frame.pack(pady=25)

for title, filename in PROJECT_FILES.items():

    button = tk.Button(
        button_frame,
        text=title,
        width=32,
        height=2,
        font=("Arial", 11, "bold"),
        bg="#2874a6",
        fg="white",
        command=lambda f=filename: open_feature(f)
    )

    button.pack(pady=5)

# Exit button
exit_button = tk.Button(
    root,
    text="Exit Application",
    width=25,
    font=("Arial", 12, "bold"),
    bg="#c0392b",
    fg="white",
    command=root.destroy
)
exit_button.pack(pady=15)

# Footer
footer = tk.Label(
    root,
    text="AI/ML Project | Facial Emotion Recognition",
    font=("Arial", 10),
    bg="#eef3f8",
    fg="gray"
)
footer.pack(side="bottom", pady=15)

root.mainloop()
