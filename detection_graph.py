
import csv
import os
import tkinter as tk
from tkinter import messagebox

import matplotlib
matplotlib.use("TkAgg")

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


CSV_FILE = "face_action_history.csv"


def generate_graph():

    if not os.path.exists(CSV_FILE):
        messagebox.showwarning(
            "Missing File",
            "Run the AI detection dashboard first."
        )
        return

    counts = {
        "Eyes Open": 0,
        "Eyes Closed": 0,
        "Mouth Open": 0,
        "Possible Smile": 0
    }

    try:
        with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            for row in reader:
                if row.get("Eyes") == "Open":
                    counts["Eyes Open"] += 1

                elif row.get("Eyes") == "Closed":
                    counts["Eyes Closed"] += 1

                if row.get("Mouth") == "Open":
                    counts["Mouth Open"] += 1

                if row.get("Smile") == "Possible Smile":
                    counts["Possible Smile"] += 1

        ax.clear()

        labels = list(counts.keys())
        values = list(counts.values())

        ax.bar(labels, values)

        ax.set_title("AI Face Action Detection Statistics")
        ax.set_ylabel("Recorded State Changes")
        ax.set_xlabel("Detected Actions")

        ax.tick_params(axis="x", rotation=15)

        figure.tight_layout()
        canvas.draw()

    except Exception as error:
        messagebox.showerror("Error", str(error))


root = tk.Tk()
root.title("AI Face Action Detection Graph")
root.geometry("900x600")
root.configure(bg="#17202A")

title = tk.Label(
    root,
    text="FACE ACTION DETECTION ANALYTICS",
    font=("Arial", 20, "bold"),
    bg="#17202A",
    fg="white"
)
title.pack(pady=15)

figure = Figure(figsize=(8, 4), dpi=100)

ax = figure.add_subplot(111)

canvas = FigureCanvasTkAgg(
    figure,
    master=root
)

canvas.get_tk_widget().pack(
    fill="both",
    expand=True,
    padx=15,
    pady=10
)

button = tk.Button(
    root,
    text="REFRESH GRAPH",
    command=generate_graph,
    font=("Arial", 12, "bold"),
    bg="#229954",
    fg="white"
)
button.pack(pady=15)

generate_graph()

root.mainloop()
