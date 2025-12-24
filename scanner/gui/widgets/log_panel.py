from tkinter import ttk
import tkinter as tk

class LogPanel(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)

        self.text = tk.Text(self, height=8, wrap="word", undo=False, borderwidth=0,)
        self.scroll = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=self.scroll.set)

        self.text.grid(row=0, column=0, sticky="nsew")
        self.scroll.grid(row=0, column=1, sticky="ns")

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Make it feel like a console (read-only by default)
        self.text.insert("end", "Log output will appear here.\n")
        self.text.configure(state="disabled")

    def write(self, msg: str):
        self.text.configure(state="normal")
        self.text.insert("end", msg)
        self.text.see("end")
        self.text.configure(state="disabled")

    def clear(self):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")
