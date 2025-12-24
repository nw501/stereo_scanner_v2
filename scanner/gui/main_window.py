import tkinter as tk
import time
from tkinter import ttk
from scanner.gui.widgets.log_panel import LogPanel
from scanner.core.camera_manager import ConnectionState
from scanner.gui.widgets.stereo_view import StereoView
from scanner.core.camera_manager import ConnectionState, PreviewState
import cv2
import numpy as np
import threading

CHECKERBOARD_INNER_CORNERS = (9, 6)  # (cols, rows) inner corners

class MainWindow(ttk.Frame):

    def __init__(self, root: tk.Tk, camera_manager):
        super().__init__(root)
        self.root = root
        self.camera_manager = camera_manager

        self.camera_manager.set_state_callback(self._on_connection_state)
        self.camera_manager.set_frame_callback(self._on_new_frames)

        self.pack(fill="both", expand=True)

        self.exposure_left_var = tk.DoubleVar(value=5.0)
        self.exposure_right_var = tk.DoubleVar(value=5.0)

        self._last_frame_time = None
        self._fps = 0.0
        self._last_meta = None

        self._sharpness_peak_left = 0.0
        self._sharpness_peak_right = 0.0

        self._prep_locked = False

        self._last_calib_detect_time = 0.0
        self._calib_detect_interval = 0.25  # seconds (4 Hz)

        self.calib_preview_enabled = tk.BooleanVar(value=False)
        self._calib_left_ok = False
        self._calib_right_ok = False
        self._calib_left_n = 0
        self._calib_right_n = 0
        self._last_calib_left_corners = None
        self._last_calib_right_corners = None

        self._calib_worker_running = False
        self._calib_worker_thread = None
        self._latest_left_for_calib = None
        self._latest_right_for_calib = None


        self._build_menubar()
        self._build_layout()
        self._update_ui_for_state(ConnectionState.DISCONNECTED)

    def _build_menubar(self):
        menubar = tk.Menu(self.root)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open Project…")
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)

        view_menu = tk.Menu(menubar, tearoff=0)
        view_menu.add_command(label="Reset Layout", command=self._reset_layout)

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="About")

        menubar.add_cascade(label="File", menu=file_menu)
        menubar.add_cascade(label="View", menu=view_menu)
        menubar.add_cascade(label="Help", menu=help_menu)

        self.root.config(menu=menubar)

    def _build_layout(self):
        # Root grid: toolbar row, main row, status row
        self.grid(row=0, column=0, sticky="nsew")
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self.grid_rowconfigure(1, weight=1)   # main content expands
        self.grid_columnconfigure(0, weight=1)

        # Toolbar
        self.toolbar = ttk.Frame(self, padding=(10, 8))
        self.toolbar.grid(row=0, column=0, sticky="ew")
        self.toolbar.grid_columnconfigure(10, weight=1)

        ttk.Label(self.toolbar, text="Stereo Scanner", font=("Segoe UI", 12, "bold")).grid(row=0, column=0, sticky="w")

        self.btn_connect = ttk.Button(self.toolbar, text="Connect", command=self.camera_manager.connect)
        self.btn_connect.grid(row=0, column=1, padx=(15, 5))

        self.btn_disconnect = ttk.Button(self.toolbar,text="Disconnect",command=self.camera_manager.disconnect)
        self.btn_disconnect.grid(row=0, column=2, padx=5)

        self.btn_preview = ttk.Button(self.toolbar, text="Preview", command=self._toggle_preview)
        self.btn_preview.grid(row=0, column=3, padx=5)

        ttk.Button(self.toolbar, text="Capture").grid(row=0, column=4, padx=5)
        ttk.Button(self.toolbar, text="Process").grid(row=0, column=5, padx=5)

        self.chk_calib_preview = ttk.Checkbutton(self.toolbar, text="Calib Preview", variable=self.calib_preview_enabled, command=self._on_calib_preview_toggle)
        self.chk_calib_preview.grid(row=0, column=6, padx=(15, 0))

        # Spacer (push right-side indicators)
        ttk.Label(self.toolbar, text="").grid(row=0, column=10, sticky="ew")

        self.indicator = ttk.Label(self.toolbar, text="● DISCONNECTED")
        self.indicator.grid(row=0, column=11, sticky="e")

        # Main area: PanedWindow (left controls + center view), and bottom log
        self.main_panes = ttk.Panedwindow(self, orient="vertical")
        self.main_panes.grid(row=1, column=0, sticky="nsew")

        top_pane = ttk.Panedwindow(self.main_panes, orient="horizontal")
        self.main_panes.add(top_pane, weight=4)

        # Left sidebar (controls/workflow)
        self.sidebar = ttk.Frame(top_pane, padding=10)
        top_pane.add(self.sidebar, weight=1)

        ttk.Label(self.sidebar, text="Workflow", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 8))
        self.steps = ttk.LabelFrame(self.sidebar, text="Steps", padding=10)
        self.steps.grid(row=1, column=0, sticky="nsew")

        for i, name in enumerate(["1) Calibrate", "2) Preview", "3) Capture", "4) Reconstruct"]):
            ttk.Label(self.steps, text=name).grid(row=i, column=0, sticky="w", pady=2)

        self.params_frame = ttk.LabelFrame(self.sidebar, text="Parameters", padding=10)
        self.params_frame.grid(row=2, column=0, sticky="nsew", pady=(10, 0))

        ttk.Label(self.params_frame, text="Prep", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 5))

        ttk.Label(self.params_frame, text="Sharpness", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(8, 0))
        self.sharpness_left_label = ttk.Label(self.params_frame, text="Left: --")
        self.sharpness_left_label.pack(anchor="w")
        self.sharpness_left_peak_label = ttk.Label(self.params_frame, text="Left Peak: --")
        self.sharpness_left_peak_label.pack(anchor="w")
        self.sharpness_right_label = ttk.Label(self.params_frame, text="Right: --")
        self.sharpness_right_label.pack(anchor="w", pady=(6, 0))
        self.sharpness_right_peak_label = ttk.Label(self.params_frame, text="Right Peak: --")
        self.sharpness_right_peak_label.pack(anchor="w")

        ttk.Label( self.params_frame, text="Exposure (Left)", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(10, 0))
        self.exposure_left_slider = ttk.Scale(self.params_frame, from_=0.0,to=10.0, orient="horizontal", variable=self.exposure_left_var, command=self._on_exposure_left_change)
        self.exposure_left_slider.pack(fill="x", pady=(2, 0))
        self.exposure_left_label = ttk.Label(self.params_frame, text="Left: 5.0")
        self.exposure_left_label.pack(anchor="w")

        ttk.Label(self.params_frame, text="Exposure (Right)", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(8, 0))
        self.exposure_right_slider = ttk.Scale(self.params_frame, from_=0.0, to=10.0, orient="horizontal", variable=self.exposure_right_var, command=self._on_exposure_right_change)
        self.exposure_right_slider.pack(fill="x", pady=(2, 0))
        self.exposure_right_label = ttk.Label(self.params_frame, text="Right: 5.0")
        self.exposure_right_label.pack(anchor="w")

        self.sidebar.grid_rowconfigure(3, weight=1)
        self.sidebar.grid_columnconfigure(0, weight=1)

        self.lock_prep_btn = ttk.Button(self.params_frame, text="Lock Prep Settings", command=self._toggle_prep_lock)
        self.lock_prep_btn.pack(fill="x", pady=(12, 0))

        # Center stereo view area
        self.center = ttk.Frame(top_pane, padding=10)
        top_pane.add(self.center, weight=4)

        self.center.grid_rowconfigure(0, weight=1)
        self.center.grid_rowconfigure(1, weight=0)
        self.center.grid_columnconfigure(0, weight=1)
        self.center.grid_columnconfigure(1, weight=1)

        self.left_view = StereoView(self.center, title="Left")
        self.right_view = StereoView(self.center, title="Right")

        self.left_view.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.right_view.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        ttk.Label(self.left_view, text="(left image placeholder)").pack(expand=True)
        ttk.Label(self.right_view, text="(right image placeholder)").pack(expand=True)

        # Bottom info strip under views (future: fps, exposure, baseline, etc.)
        self.info_strip = ttk.Frame(self.center)
        self.info_strip.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 0))

        self.info_label = ttk.Label(self.info_strip, text="")
        self.info_label.pack(side="left")

        # Log panel (bottom)
        self.log_panel = LogPanel(self.main_panes)
        self.main_panes.add(self.log_panel, weight=1)

        # Status bar
        self.status = ttk.Frame(self, padding=(10, 6))
        self.status.grid(row=2, column=0, sticky="ew")
        self.status.grid_columnconfigure(0, weight=1)

        self.status_left = ttk.Label(self.status, text="Ready")
        self.status_left.grid(row=0, column=0, sticky="w")

        self.status_right = ttk.Label(self.status, text="v0.1")
        self.status_right.grid(row=0, column=1, sticky="e")

    def _reset_layout(self):
        # Placeholder for later (restore pane positions, etc.)
        self.log_panel.write("Layout reset (placeholder)\n")

    def _on_connection_state(self, state, message):
        # Always marshal back onto Tk thread
        self.root.after(0, self._apply_state, state, message)

    def _apply_state(self, state, message):
        self._update_ui_for_state(state)

        if message:
            self.log_panel.write(message + "\n")
            self.status_left.config(text=message)
        if message == "Preview starting":
            if message == "Preview starting":
                self._sharpness_peak_left = 0.0
                self._sharpness_peak_right = 0.0
        if state in (ConnectionState.DISCONNECTED,):
            self._prep_locked = False

        self.lock_prep_btn.config(text="Lock Prep Settings")

    def _update_ui_for_state(self, state):
        if state == ConnectionState.DISCONNECTED:
            self.indicator.config(text="● DISCONNECTED")
            self.btn_connect.config(state="normal")
            self.btn_disconnect.config(state="disabled")

        elif state == ConnectionState.CONNECTING:
            self.indicator.config(text="● CONNECTING")
            self.btn_connect.config(state="disabled")
            self.btn_disconnect.config(state="disabled")

        elif state == ConnectionState.CONNECTED:
            self.indicator.config(text="● CONNECTED")
            self.btn_connect.config(state="disabled")
            self.btn_disconnect.config(state="normal")
            self.btn_preview.config(state="normal")

        elif state == ConnectionState.ERROR:
            self.indicator.config(text="● ERROR")

        if self.camera_manager.preview_state == PreviewState.RUNNING:
            self.btn_preview.config(text="Stop Preview")
        else:
            self.btn_preview.config(text="Preview")

        can_calib_preview = self._prep_locked

        if can_calib_preview:
            self.chk_calib_preview.state(["!disabled"])
        else:
            # force off if we’re not allowed
            self.calib_preview_enabled.set(False)
            self.chk_calib_preview.state(["disabled"])

    def _on_new_frames(self, left, right, meta):
        self.root.after(
            0,
            lambda: self._update_frames(left, right, meta)
        )

    def _update_frames(self, left, right, meta):
        now = time.time()

        if self._last_frame_time is not None:
            dt = now - self._last_frame_time
            if dt > 0:
                self._fps = 1.0 / dt

        self._last_frame_time = now
        self._last_meta = meta

        if self.calib_preview_enabled.get():
            now = time.monotonic()
            if now - self._last_calib_detect_time >= self._calib_detect_interval:
                self._last_calib_detect_time = now

                l_ok, l_corners, l_n = self._detect_checkerboard(left)
                r_ok, r_corners, r_n = self._detect_checkerboard(right)

                self._calib_left_ok, self._calib_right_ok = l_ok, r_ok
                self._calib_left_n, self._calib_right_n = l_n, r_n

                self._last_calib_left_corners = l_corners
                self._last_calib_right_corners = r_corners

            left_to_show = self._draw_checkerboard_overlay(left, self._calib_left_ok, self._last_calib_left_corners)
            right_to_show = self._draw_checkerboard_overlay(right, self._calib_right_ok, self._last_calib_right_corners)
        
        if self.calib_preview_enabled.get():
            self._latest_left_for_calib = left.copy()
            self._latest_right_for_calib = right.copy()

        else:
            left_to_show, right_to_show = left, right
            self._calib_left_ok = self._calib_right_ok = False
            self._calib_left_n = self._calib_right_n = 0

        self.left_view.show_frame(left_to_show)
        self.right_view.show_frame(right_to_show)

        self._update_info_strip()

        sharp_l = int(self._compute_sharpness(left))
        sharp_r = int(self._compute_sharpness(right))

        if sharp_l > self._sharpness_peak_left:
            self._sharpness_peak_left = sharp_l

        if sharp_r > self._sharpness_peak_right:
            self._sharpness_peak_right = sharp_r

        self.sharpness_left_label.config(text=f"Left: {sharp_l}")
        self.sharpness_left_peak_label.config(text=f"Left Peak: {self._sharpness_peak_left}")

        self.sharpness_right_label.config(text=f"Right: {sharp_r}")
        self.sharpness_right_peak_label.config(text=f"Right Peak: {self._sharpness_peak_right}")

    def _toggle_preview(self):
        if self.camera_manager.is_preview_running():
            self.camera_manager.stop_preview()
        else:
            self.camera_manager.start_preview()

    def _update_info_strip(self):
        if not self._last_meta:
            self.info_label.config(
                text=f"FPS: {self._fps:5.1f}   Prep: {'LOCKED' if self._prep_locked else 'UNLOCKED'}"
            )
            return

        dt_lr_ms = (self._last_meta["right_ts"] - self._last_meta["left_ts"]) * 1000.0

        if self.calib_preview_enabled.get():
            l = "✓" if self._calib_left_ok else "✖"
            r = "✓" if self._calib_right_ok else "✖"
            calib_txt = f"Calib: L{l}({self._calib_left_n}) R{r}({self._calib_right_n})   "
        else:
            calib_txt = ""

        self.info_label.config(
            text=(
                f"FPS: {self._fps:5.1f}   "
                f"L#{self._last_meta['left_id']} "
                f"R#{self._last_meta['right_id']}   "
                f"Δt: {dt_lr_ms:+6.2f} ms   "
                f"{calib_txt}"
                f"Prep: {'LOCKED' if self._prep_locked else 'UNLOCKED'}"
            )
        )

    def _compute_sharpness(self, frame_rgb):
        # Convert to grayscale
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)

        # Variance of Laplacian
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return lap.var()
    
    def _quantise_05(self, v):
        return round(v * 2) / 2.0

    def _on_exposure_left_change(self, _):
        v = self._quantise_05(self.exposure_left_var.get())
        self.exposure_left_var.set(v)
        self.exposure_left_label.config(text=f"Left: {v:.1f}")
        self.camera_manager.set_exposure_left(v)

    def _on_exposure_right_change(self, _):
        v = self._quantise_05(self.exposure_right_var.get())
        self.exposure_right_var.set(v)
        self.exposure_right_label.config(text=f"Right: {v:.1f}")
        self.camera_manager.set_exposure_right(v)

    def _toggle_prep_lock(self):
        self._prep_locked = not self._prep_locked

        locked = self._prep_locked

        # Disable / enable exposure controls
        state = "disabled" if locked else "normal"

        self.exposure_left_slider.state([state] if state == "disabled" else ["!disabled"])
        self.exposure_right_slider.state([state] if state == "disabled" else ["!disabled"])

        # Update button text
        self.lock_prep_btn.config(text="Unlock Prep Settings" if locked else "Lock Prep Settings")

        # Log it
        self.log_panel.write("Prep settings locked\n" if locked else "Prep settings unlocked\n")

        # Force info strip refresh
        self._update_info_strip()

        self._update_ui_for_state(self.camera_manager.state)

    def _on_calib_preview_toggle(self):
        if self.calib_preview_enabled.get():
            self._start_calib_worker()
        else:
            self._stop_calib_worker()

    def _detect_checkerboard(self, frame_rgb):
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        #gray = cv2.bitwise_not(gray)

        flags = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)

        found, corners = cv2.findChessboardCornersSB(gray, CHECKERBOARD_INNER_CORNERS, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)


        n = 0 if corners is None else len(corners)
        cv2.imwrite("debug_gray.png", gray)

        return found, corners, n

    def _draw_checkerboard_overlay(self, frame_rgb, found, corners):
        # drawChessboardCorners expects BGR for “correct” colours, so convert and back
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        cv2.drawChessboardCorners(bgr, CHECKERBOARD_INNER_CORNERS, corners, found)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        
    def start_calibration_capture(self):
        if not self._prep_locked:
            self.log_panel.write(
                "Calibration blocked: prep settings not locked\n"
            )
            return
        
    def _start_calib_worker(self):
        if self._calib_worker_running:
            return
        self._calib_worker_running = True
        self._calib_worker_thread = threading.Thread(
            target=self._calib_worker_loop,
            daemon=True
        )
        self._calib_worker_thread.start()

    def _stop_calib_worker(self):
        self._calib_worker_running = False

    def _calib_worker_loop(self):
        while self._calib_worker_running:
            if self._latest_left_for_calib is None:
                time.sleep(0.05)
                continue

            left = self._latest_left_for_calib
            right = self._latest_right_for_calib

            l_ok, l_corners, l_n = self._detect_checkerboard(left)
            r_ok, r_corners, r_n = self._detect_checkerboard(right)

            self._calib_left_ok = l_ok
            self._calib_right_ok = r_ok
            self._calib_left_n = l_n
            self._calib_right_n = r_n
            self._last_calib_left_corners = l_corners
            self._last_calib_right_corners = r_corners

            time.sleep(0.2)  # ~5 Hz


