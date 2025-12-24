from enum import Enum, auto
import threading
import time
import numpy as np
import cv2

class ConnectionState(Enum):
    DISCONNECTED = auto()
    CONNECTING = auto()
    CONNECTED = auto()
    ERROR = auto()

class PreviewState(Enum):
    STOPPED = auto()
    STARTING = auto()
    RUNNING = auto()
    STOPPING = auto()

class CameraManager:

    def __init__(self):
        self.state = ConnectionState.DISCONNECTED
        self._state_callback = None
        self._frame_callback = None
        
        self._last_applied_exp_left = None
        self._last_applied_exp_right = None

        self._preview_running = False
        self.preview_state = PreviewState.STOPPED

        self.backend = "opencv"   # or "fake"
        self.left_index = 0
        self.right_index = 1
        
        self._left_frame_id = 0
        self._right_frame_id = 0
        self._exposure_left = 5.0
        self._exposure_right = 5.0

    def set_state_callback(self, callback):
        """
        GUI registers a callback: callback(new_state: ConnectionState, message: str)
        """
        self._state_callback = callback

    def _set_state(self, new_state, message=""):
        self.state = new_state
        if self._state_callback:
            self._state_callback(new_state, message)

    def connect(self):
        if self.state != ConnectionState.DISCONNECTED:
            return

        self._set_state(ConnectionState.CONNECTING, "Connecting to cameras...")

        # Simulate slow hardware init without blocking GUI
        threading.Thread(target=self._fake_connect, daemon=True).start()

    def _fake_connect(self):
        time.sleep(1.0)
        self._set_state(ConnectionState.CONNECTED, "Cameras connected")

    def disconnect(self):
        if self._preview_running:
            self.stop_preview()

        if self.state == ConnectionState.DISCONNECTED:
            return

        self._set_state(ConnectionState.DISCONNECTED, "Disconnected")

    def set_frame_callback(self, callback):
        """
        callback(left_frame: np.ndarray, right_frame: np.ndarray)
        """
        self._frame_callback = callback

    def start_preview(self):
        if self.state != ConnectionState.CONNECTED:
            return
        if self.preview_state != PreviewState.STOPPED:
            return

        self.preview_state = PreviewState.STARTING
        self._preview_running = True
        self._notify_ui("Preview starting")

        if self.backend == "opencv":
            threading.Thread(target=self._opencv_preview_loop, daemon=True).start()
        else:
            threading.Thread(target=self._fake_preview_loop, daemon=True).start()

        self._left_frame_id = 0
        self._right_frame_id = 0
        
        self._last_applied_exp_left = None
        self._last_applied_exp_right = None

    def stop_preview(self):
        if self.preview_state != PreviewState.RUNNING:
            return

        self.preview_state = PreviewState.STOPPING
        self._preview_running = False
        self._notify_ui("Preview stopping")

    def _fake_preview_loop(self):
        self.preview_state = PreviewState.RUNNING
        self._notify_ui("Preview running")

        h, w = self.get_frame_shape()
        t = 0

        while self._preview_running:
            # Moving gradient pattern
            left = np.zeros((h, w, 3), dtype=np.uint8)
            right = np.zeros((h, w, 3), dtype=np.uint8)

            left[..., 0] = (np.sin(t / 10) * 127 + 128).astype(np.uint8)
            left[..., 1] = np.linspace(0, 255, w).astype(np.uint8)

            right[..., 2] = (np.cos(t / 10) * 127 + 128).astype(np.uint8)
            right[..., 1] = np.linspace(255, 0, w).astype(np.uint8)

            if self._frame_callback:
                self._frame_callback(left, right)

            t += 1
            time.sleep(0.0166)  # ~60 FPS

        self.preview_state = PreviewState.STOPPED
        self._notify_ui("Preview stopped")
    
    def _opencv_preview_loop(self):
        self.preview_state = PreviewState.RUNNING
        self._notify_ui("OpenCV stereo preview running")

        cap_left = cv2.VideoCapture(self.left_index, cv2.CAP_DSHOW)
        cap_right = cv2.VideoCapture(self.right_index, cv2.CAP_DSHOW)

        cap_left.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
        cap_right.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)

        if not cap_left.isOpened() or not cap_right.isOpened():
            self.preview_state = PreviewState.STOPPED
            self._notify_ui("ERROR: Could not open one or both cameras")
            return

        # Request resolution (best effort)
        h, w = self.get_frame_shape()
        for cap in (cap_left, cap_right):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

        while self._preview_running:
            ret_l, frame_l = cap_left.read()
            ret_r, frame_r = cap_right.read()
            self._apply_exposure_if_needed(cap_left, cap_right)

            if not ret_l or not ret_r:
                self._notify_ui("Frame read failed")
                break

            # BGR → RGB
            frame_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2RGB)
            frame_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2RGB)

            self._left_frame_id += 1
            self._right_frame_id += 1

            ts_left = time.monotonic()
            ts_right = time.monotonic()

            meta = {
                "left_id": self._left_frame_id,
                "right_id": self._right_frame_id,
                "left_ts": ts_left,
                "right_ts": ts_right,
            }


            if self._frame_callback:
                self._frame_callback(frame_l, frame_r, meta)

            time.sleep(0.001)

        cap_left.release()
        cap_right.release()

        self.preview_state = PreviewState.STOPPED
        self._notify_ui("Stereo preview stopped")

    def is_preview_running(self):
        return self._preview_running

    def get_frame_shape(self):
        """
        Returns (height, width)
        """
        return 480, 640

    def _notify_ui(self, message=""):
        if self._state_callback:
            self._state_callback(self.state, message)

    def set_exposure_left(self, level: float):
        self._exposure_left = level

    def set_exposure_right(self, level: float):
        self._exposure_right = level

    def _map_exposure(self, level):
        # Typical UVC range (tune once if needed)
        return -13 + (level / 10.0) * 12

    def _apply_exposure_if_needed(self, cap_left, cap_right):
        exp_l = self._map_exposure(self._exposure_left)
        exp_r = self._map_exposure(self._exposure_right)

        if exp_l != self._last_applied_exp_left:
            cap_left.set(cv2.CAP_PROP_EXPOSURE, exp_l)
            self._last_applied_exp_left = exp_l

        if exp_r != self._last_applied_exp_right:
            cap_right.set(cv2.CAP_PROP_EXPOSURE, exp_r)
            self._last_applied_exp_right = exp_r











