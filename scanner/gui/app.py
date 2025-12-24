import tkinter as tk
from tkinter import ttk

from scanner.gui.main_window import MainWindow
from scanner.core.camera_manager import CameraManager

class ScannerApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Stereo Scanner")
        self.root.minsize(1100, 700)

        style = ttk.Style(self.root)
        preferred = ["vista", "clam", "alt", "default"]
        for t in preferred:
            if t in style.theme_names():
                style.theme_use(t)
                break

        self.camera_manager = CameraManager()
        self.main_window = MainWindow(self.root, camera_manager = self.camera_manager)

    def run(self):
        self.root.mainloop()
