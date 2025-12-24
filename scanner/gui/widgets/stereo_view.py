import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import numpy as np

class StereoView(ttk.Frame):
    
    def __init__(self, parent, title):
        super().__init__(parent)

        self.label_frame = ttk.LabelFrame(self, text=title)
        self.label_frame.pack(fill="both", expand=True)

        self.label = ttk.Label(self.label_frame)
        self.label.pack(fill="both", expand=True)

        self._photo = None  # keep reference!

    def show_frame(self, frame: np.ndarray):
        image = Image.fromarray(frame)
        self._photo = ImageTk.PhotoImage(image=image)
        self.label.configure(image=self._photo)
