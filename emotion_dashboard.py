
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import matplotlib.pyplot as plt
import os

CSV_FILE = "emotion_history.csv"


# Load dashboard statistics
def load_dashboard():

    if not os.path.exists(CSV_FILE):
        messagebox.showerror(
            "Error",
            "Emotion history file not found!"
        )
        return

    try:
        data = pd.read_csv(CSV_FILE)

        if data.empty:
            messagebox.showinfo(
                "Information",
                "No emotion records found!"
            )
            return

        total = len(data)
        counts = data["Emotion"].value_counts()
        most_common = counts.idxmax()

        total_label.config(
            text=f"Total Records: {total}"
        )

        common_label.config(
            text=f"Most Detected Emotion: {most_common}"
        )

        # Clear old table records
        for item in table.get_children():
            table.delete(item)

        # Insert updated records
        for emotion, count in counts.items():
            table.insert(
                "",
                "end",
                values=(emotion, count)
            )

    except Exception as e:
        messagebox.showerror("Error", str(e))


# Display emotion graph
def show_graph():

    if not os.path.exists(CSV_FILE):
        messagebox.showerror(
            "Error",
            "Emotion history file not found!"
        )
        return

    try:
        data = pd.read_csv(CSV_FILE)

        if data.empty:
            messagebox.showinfo(
                "Information",
                "No emotion records available!"
            )
            return

        counts = data["Emotion"].value_counts()

        plt.figure(figsize=(9, 5))

        counts.plot(
            kind="bar",
            title="Facial Emotion Detection Statistics"
        )

        plt.xlabel("Emotions")
        plt.ylabel("Detection Count")
        plt.xticks(rotation=45)

        plt.tight_layout()
        plt.show()

    except Exception as e:
        messagebox.showerror("Error", str(e))


# Main window
root = tk.Tk()

root.title("Facial Emotion Recognition Dashboard")
root.geometry("700x550")
root.configure(bg="#f0f4f8")


# Dashboard heading
title = tk.Label(
    root,
    text="FACIAL EMOTION RECOGNITION",
    font=("Arial", 20, "bold"),
    bg="#f0f4f8",
    fg="#1f3c5b"
)

title.pack(pady=25)


# Total records
total_label = tk.Label(
    root,
    text="Total Records: 0",
    font=("Arial", 15, "bold"),
    bg="#f0f4f8"
)

total_label.pack(pady=10)


# Most detected emotion
common_label = tk.Label(
    root,
    text="Most Detected Emotion: None",
    font=("Arial", 15, "bold"),
    bg="#f0f4f8"
)

common_label.pack(pady=10)


# Emotion statistics table
table = ttk.Treeview(
    root,
    columns=("Emotion", "Count"),
    show="headings",
    height=9
)

table.heading("Emotion", text="Emotion")
table.heading("Count", text="Detection Count")

table.column("Emotion", width=250, anchor="center")
table.column("Count", width=250, anchor="center")

table.pack(pady=20)


# Refresh button
refresh_button = tk.Button(
    root,
    text="Refresh Dashboard",
    font=("Arial", 12, "bold"),
    command=load_dashboard,
    bg="#3498db",
    fg="white",
    width=22
)

refresh_button.pack(pady=8)


# Graph button
graph_button = tk.Button(
    root,
    text="Show Emotion Graph",
    font=("Arial", 12, "bold"),
    command=show_graph,
    bg="#27ae60",
    fg="white",
    width=22
)

graph_button.pack(pady=8)


# Close button
close_button = tk.Button(
    root,
    text="Close Dashboard",
    font=("Arial", 12),
    command=root.destroy,
    width=22
)

close_button.pack(pady=8)


# Load data when dashboard opens
load_dashboard()

root.mainloop()
