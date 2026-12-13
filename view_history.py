
import tkinter as tk
from tkinter import ttk, messagebox
import csv
import os

CSV_FILE = "face_action_history.csv"


def load_history():

    if not os.path.exists(CSV_FILE):
        messagebox.showwarning(
            "No History",
            "No detection history found. Run the AI dashboard first."
        )
        return

    for row in table.get_children():
        table.delete(row)

    try:
        with open(
            CSV_FILE,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            for record in reader:
                table.insert(
                    "",
                    "end",
                    values=(
                        record.get("Date", ""),
                        record.get("Time", ""),
                        record.get("Eyes", ""),
                        record.get("Mouth", ""),
                        record.get("Smile", ""),
                        record.get("Head Direction", "")
                    )
                )

    except Exception as error:
        messagebox.showerror("Error", str(error))


root = tk.Tk()
root.title("AI Face Action Detection - History")
root.geometry("1000x550")
root.configure(bg="#17202A")

title = tk.Label(
    root,
    text="FACE ACTION DETECTION HISTORY",
    font=("Arial", 20, "bold"),
    bg="#17202A",
    fg="white"
)
title.pack(pady=20)

columns = (
    "Date",
    "Time",
    "Eyes",
    "Mouth",
    "Smile",
    "Head Direction"
)

table = ttk.Treeview(
    root,
    columns=columns,
    show="headings",
    height=18
)

for column in columns:
    table.heading(column, text=column)
    table.column(column, width=145, anchor="center")

table.pack(
    fill="both",
    expand=True,
    padx=20,
    pady=10
)

button = tk.Button(
    root,
    text="REFRESH HISTORY",
    command=load_history,
    font=("Arial", 12, "bold"),
    bg="#229954",
    fg="white"
)
button.pack(pady=15)

load_history()

root.mainloop()
