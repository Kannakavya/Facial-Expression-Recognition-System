
import tkinter as tk
from tkinter import ttk, messagebox
import json
import os

SETTINGS_FILE = "emotion_config.json"

DEFAULT_SETTINGS = {
    "camera_index": 0,
    "confidence_threshold": 40,
    "show_confidence": True
}


def load_settings():

    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r") as file:
                saved = json.load(file)

            settings = DEFAULT_SETTINGS.copy()
            settings.update(saved)
            return settings

        except (json.JSONDecodeError, OSError):
            return DEFAULT_SETTINGS.copy()

    return DEFAULT_SETTINGS.copy()


def save_settings():

    try:
        camera_index = int(camera_var.get())
        threshold = float(confidence_var.get())

        if camera_index < 0:
            raise ValueError("Camera number cannot be negative.")

        if not 0 <= threshold <= 100:
            raise ValueError("Confidence must be between 0 and 100.")

        settings = {
            "camera_index": camera_index,
            "confidence_threshold": threshold,
            "show_confidence": show_confidence_var.get()
        }

        with open(SETTINGS_FILE, "w") as file:
            json.dump(settings, file, indent=4)

        messagebox.showinfo(
            "Success",
            "Settings saved successfully!"
        )

    except ValueError as error:
        messagebox.showerror("Invalid Settings", str(error))

    except OSError as error:
        messagebox.showerror("File Error", str(error))


# Load saved settings
settings = load_settings()

# Main window
root = tk.Tk()
root.title("Emotion Detection Settings")
root.geometry("500x450")
root.configure(bg="#eef3f8")

tk.Label(
    root,
    text="EMOTION DETECTION SETTINGS",
    font=("Arial", 18, "bold"),
    bg="#eef3f8"
).pack(pady=25)

# Camera selection
tk.Label(
    root,
    text="Camera Index:",
    font=("Arial", 12),
    bg="#eef3f8"
).pack(pady=5)

camera_var = tk.StringVar(
    value=str(settings["camera_index"])
)

camera_box = ttk.Combobox(
    root,
    textvariable=camera_var,
    values=["0", "1", "2"],
    state="readonly",
    width=15
)

camera_box.pack(pady=5)

# Confidence threshold
tk.Label(
    root,
    text="Minimum Confidence (0-100):",
    font=("Arial", 12),
    bg="#eef3f8"
).pack(pady=10)

confidence_var = tk.StringVar(
    value=str(settings["confidence_threshold"])
)

confidence_entry = tk.Entry(
    root,
    textvariable=confidence_var,
    width=18,
    justify="center"
)

confidence_entry.pack(pady=5)

# Show confidence option
show_confidence_var = tk.BooleanVar(
    value=settings["show_confidence"]
)

tk.Checkbutton(
    root,
    text="Display Confidence Percentage",
    variable=show_confidence_var,
    font=("Arial", 11),
    bg="#eef3f8"
).pack(pady=15)

# Save button
tk.Button(
    root,
    text="SAVE SETTINGS",
    font=("Arial", 12, "bold"),
    bg="#2874a6",
    fg="white",
    width=20,
    command=save_settings
).pack(pady=20)

tk.Label(
    root,
    text="Settings are saved in emotion_config.json",
    font=("Arial", 9),
    bg="#eef3f8",
    fg="gray"
).pack()

root.mainloop()
