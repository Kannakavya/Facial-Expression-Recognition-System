
import tkinter as tk
from tkinter import messagebox
import csv
import os

CSV_FILE = "face_action_history.csv"


def generate_report():

    if not os.path.exists(CSV_FILE):
        messagebox.showwarning(
            "Missing File",
            "Please run the AI detection dashboard first."
        )
        return

    total = 0
    eyes_open = 0
    eyes_closed = 0
    mouth_open = 0
    smiles = 0

    try:
        with open(
            CSV_FILE,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                total += 1

                if row.get("Eyes") == "Open":
                    eyes_open += 1

                elif row.get("Eyes") == "Closed":
                    eyes_closed += 1

                if row.get("Mouth") == "Open":
                    mouth_open += 1

                if row.get("Smile") == "Possible Smile":
                    smiles += 1

        total_label.config(text=f"Total Events: {total}")
        open_label.config(text=f"Eyes Open Events: {eyes_open}")
        closed_label.config(text=f"Eyes Closed Events: {eyes_closed}")
        mouth_label.config(text=f"Mouth Open Events: {mouth_open}")
        smile_label.config(text=f"Possible Smile Events: {smiles}")

    except Exception as error:
        messagebox.showerror("Report Error", str(error))


root = tk.Tk()
root.title("AI Face Action Detection - Report")
root.geometry("600x500")
root.configure(bg="#17202A")

tk.Label(
    root,
    text="AI DETECTION REPORT",
    font=("Arial", 22, "bold"),
    bg="#17202A",
    fg="white"
).pack(pady=25)

total_label = tk.Label(root, text="Total Events: 0")
open_label = tk.Label(root, text="Eyes Open Events: 0")
closed_label = tk.Label(root, text="Eyes Closed Events: 0")
mouth_label = tk.Label(root, text="Mouth Open Events: 0")
smile_label = tk.Label(root, text="Possible Smile Events: 0")

for label in [
    total_label,
    open_label,
    closed_label,
    mouth_label,
    smile_label
]:
    label.config(
        font=("Arial", 15, "bold"),
        bg="#263747",
        fg="#00FFAA",
        width=35,
        pady=12
    )
    label.pack(pady=8)

tk.Button(
    root,
    text="GENERATE REPORT",
    command=generate_report,
    font=("Arial", 12, "bold"),
    bg="#229954",
    fg="white"
).pack(pady=20)

generate_report()

root.mainloop()
