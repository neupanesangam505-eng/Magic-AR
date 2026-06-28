from __future__ import annotations

import threading
from typing import Optional

import cv2
import numpy as np

from config import CAM_HEIGHT, CAM_INDEX, CAM_WIDTH, TARGET_FPS

class Camera:

    def __init__(
        self,
        index: int = CAM_INDEX,
        width: int = CAM_WIDTH,
        height: int = CAM_HEIGHT,
        fps: int = TARGET_FPS,
    ) -> None:
        self._capture = cv2.VideoCapture(index, cv2.CAP_ANY)
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._capture.set(cv2.CAP_PROP_FPS, fps)

        if not self._capture.isOpened():
            raise RuntimeError(f"Could not open webcam at index {index}.")

        self.width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        self.height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height

        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "Camera":
        if self._running:
            return self
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while self._running:
            ok, frame = self._capture.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            with self._lock:
                self._frame = frame

    def read_rgb(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._frame is None:
                return None
            frame = self._frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb)

    def release(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._capture.release()
