
import tkinter as tk
from tkinter import ttk, messagebox
import csv
import os

CSV_FILE = "emotion_history.csv"

root = tk.Tk()
root.title("Facial Emotion Recognition - History")
root.geometry("850x500")
root.configure(bg="#eef2f7")

title = tk.Label(
    root,
    text="FACIAL EMOTION HISTORY",
    font=("Arial", 20, "bold"),
    bg="#eef2f7",
    fg="#243b55"
)
title.pack(pady=20)

# Table frame
table_frame = tk.Frame(root)
table_frame.pack(fill="both", expand=True, padx=20, pady=10)

columns = ("Date", "Time", "Emotion", "Confidence")

tree = ttk.Treeview(
    table_frame,
    columns=columns,
    show="headings"
)

for col in columns:
    tree.heading(col, text=col)
    tree.column(col, width=180, anchor="center")

tree.pack(side="left", fill="both", expand=True)

scrollbar = ttk.Scrollbar(
    table_frame,
    orient="vertical",
    command=tree.yview
)
scrollbar.pack(side="right", fill="y")

tree.configure(yscrollcommand=scrollbar.set)


def load_history():

    for item in tree.get_children():
        tree.delete(item)

    if not os.path.exists(CSV_FILE):
        messagebox.showinfo(
            "Information",
            "No emotion history found. Run webcam detection first."
        )
        return

    with open(CSV_FILE, "r", newline="") as file:

        reader = csv.reader(file)

        next(reader, None)

        for row in reader:
            if len(row) == 4:
                tree.insert("", "end", values=row)


def refresh_history():
    load_history()


button_frame = tk.Frame(root, bg="#eef2f7")
button_frame.pack(pady=15)

refresh_button = tk.Button(
    button_frame,
    text="Refresh History",
    command=refresh_history,
    font=("Arial", 12, "bold"),
    bg="#2563eb",
    fg="white",
    padx=15,
    pady=8
)
refresh_button.pack(side="left", padx=10)

close_button = tk.Button(
    button_frame,
    text="Close",
    command=root.destroy,
    font=("Arial", 12, "bold"),
    bg="#dc2626",
    fg="white",
    padx=15,
    pady=8
)
close_button.pack(side="left", padx=10)

load_history()

root.mainloop()
