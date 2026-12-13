
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox

CSV_FILE = "emotion_history.csv"


def search_records():

    emotion = emotion_entry.get().strip().lower()
    date = date_entry.get().strip()

    try:
        min_confidence = float(confidence_entry.get() or 0)

        if not 0 <= min_confidence <= 100:
            raise ValueError

    except ValueError:
        messagebox.showerror(
            "Invalid Input",
            "Enter confidence between 0 and 100."
        )
        return

    try:
        data = pd.read_csv(CSV_FILE)

        if data.empty:
            messagebox.showinfo("Info", "No records found!")
            return

        # Clear previous results
        for item in table.get_children():
            table.delete(item)

        # Filter by emotion
        if emotion:
            data = data[
                data["Emotion"].str.lower() == emotion
            ]

        # Filter by date
        if date:
            data = data[data["Date"] == date]

        # Filter by confidence
        data = data[
            data["Confidence"] >= min_confidence
        ]

        # Display results
        for _, row in data.iterrows():
            table.insert(
                "",
                "end",
                values=(
                    row["Date"],
                    row["Time"],
                    row["Emotion"],
                    row["Confidence"]
                )
            )

        result_label.config(
            text=f"Records found: {len(data)}"
        )

    except FileNotFoundError:
        messagebox.showerror(
            "Error",
            "Emotion history file not found!"
        )

    except Exception as e:
        messagebox.showerror("Error", str(e))


# Main window
root = tk.Tk()
root.title("Emotion History Search")
root.geometry("850x600")
root.configure(bg="#f0f4f8")

title = tk.Label(
    root,
    text="EMOTION HISTORY SEARCH",
    font=("Arial", 20, "bold"),
    bg="#f0f4f8"
)
title.pack(pady=20)

# Emotion input
tk.Label(
    root,
    text="Emotion (e.g. Happy, Sad):",
    bg="#f0f4f8"
).pack()

emotion_entry = tk.Entry(root, width=30)
emotion_entry.pack(pady=5)

# Date input
tk.Label(
    root,
    text="Date (YYYY-MM-DD):",
    bg="#f0f4f8"
).pack()

date_entry = tk.Entry(root, width=30)
date_entry.pack(pady=5)

# Confidence input
tk.Label(
    root,
    text="Minimum Confidence (0-100):",
    bg="#f0f4f8"
).pack()

confidence_entry = tk.Entry(root, width=30)
confidence_entry.insert(0, "0")
confidence_entry.pack(pady=5)

# Search button
tk.Button(
    root,
    text="Search Records",
    command=search_records,
    font=("Arial", 12, "bold"),
    bg="#3498db",
    fg="white"
).pack(pady=15)

# Results table
table = ttk.Treeview(
    root,
    columns=("Date", "Time", "Emotion", "Confidence"),
    show="headings"
)

for column in ("Date", "Time", "Emotion", "Confidence"):
    table.heading(column, text=column)
    table.column(column, width=170, anchor="center")

table.pack(pady=15, fill="both", expand=True)

result_label = tk.Label(
    root,
    text="Records found: 0",
    font=("Arial", 12, "bold"),
    bg="#f0f4f8"
)
result_label.pack(pady=10)

root.mainloop()
