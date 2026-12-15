"""Threaded monocular camera.

Frames are continuously read in a background daemon thread so image processing
never blocks capture: :meth:`MonocularCamera.read` always returns a copy of the
**latest** frame, never a stale buffered one.
"""
from __future__ import annotations

import threading
import time
from dataclasses import replace
from typing import Optional, Tuple

import numpy as np

from ..config import CameraConfig
from ..debug_logger import logger
from .base import FrameSource
from .grabbers import FrameGrabber, build_grabber_candidates


class MonocularCamera(FrameSource):
    """Threaded single-camera capture with automatic backend selection.

    Backends are tried in this order (see :func:`subedar_vision.camera.grabbers.camera_backend_candidates`):

    * Windows / macOS / non-Pi Linux: ``opencv`` (webcam, video file, stream URL)
    * Raspberry Pi (int source): ``picamera2`` -> ``gstreamer`` -> ``opencv``
    * Explicit ``backend`` or ``SUBEDAR_CAMERA_BACKEND`` env var overrides the order.

    Usage::

        with MonocularCamera() as cam:
            ok, frame = cam.read()
    """

    def __init__(
        self,
        config: Optional[CameraConfig] = None,
        *,
        source=None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        backend: Optional[str] = None,
        grabber: Optional[FrameGrabber] = None,
    ):
        base = config or CameraConfig()
        overrides = {}
        if source is not None:
            overrides["source"] = source
        if width is not None:
            overrides["width"] = width
        if height is not None:
            overrides["height"] = height
        if backend is not None:
            overrides["backend"] = backend
        self.config = replace(base, **overrides) if overrides else base

        self.source = self.config.source
        self.width = self.config.width
        self.height = self.config.height

        self._grabber: Optional[FrameGrabber] = grabber
        self.grabbed = False
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self._failures = 0
        self._frame_id = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def backend_name(self) -> str:
        return self._grabber.name if self._grabber is not None else "none"

    def start(self) -> "MonocularCamera":
        if self.running:
            return self

        if self._grabber is None:
            grabber, first_frame = self._open_first_grabber()
            self._grabber = grabber
        else:
            self._grabber.open()
            ok, first_frame = self._grabber.read()
            if not ok or first_frame is None:
                self._safe_close(self._grabber)
                raise RuntimeError(
                    f"Failed to capture initial frame from camera backend '{self._grabber.name}'."
                )

        with self.lock:
            self.grabbed = True
            self.frame = first_frame

        self._failures = 0
        self.running = True
        self.thread = threading.Thread(
            target=self._capture_loop, name="subedar-camera", daemon=True
        )
        self.thread.start()
        logger.info(f"Camera capture started (backend: {self._grabber.describe()}).")
        return self

    def _open_first_grabber(self):
        errors = []
        for grabber in build_grabber_candidates(self.config):
            try:
                grabber.open()
                ok, frame = grabber.read()
            except Exception as exc:
                errors.append(f"{grabber.name}: {exc}")
                logger.debug(f"Camera backend '{grabber.name}' unavailable: {exc}")
                self._safe_close(grabber)
                continue
            if not ok or frame is None:
                errors.append(f"{grabber.name}: opened but returned no frames")
                logger.debug(f"Camera backend '{grabber.name}' returned no frames.")
                self._safe_close(grabber)
                continue
            return grabber, frame

        detail = "\n  ".join(errors) if errors else "(no camera backends were attempted)"
        raise RuntimeError(
            "Could not open any camera backend:\n  "
            + detail
            + "\n"
            + self._help_text()
        )

    def _help_text(self) -> str:
        from ..platform_info import get_platform_info

        info = get_platform_info()
        hints = []
        if info.is_raspberry_pi:
            hints.append(
                "On Raspberry Pi: sudo apt install python3-picamera2 gstreamer1.0-libcamera python3-opencv"
            )
        hints.append("Connect a webcam / check the --source value.")
        hints.append("No camera available? Run the safe demo: subedar-vision --demo")
        return "\n".join(hints)

    @staticmethod
    def _safe_close(grabber: FrameGrabber) -> None:
        try:
            grabber.close()
        except Exception:
            pass

    def _capture_loop(self) -> None:
        while self.running:
            grabber = self._grabber
            if grabber is None:
                break
            try:
                ok, frame = grabber.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                self._failures += 1
                time.sleep(0.01)
                continue
            with self.lock:
                self.grabbed = True
                self.frame = frame
                self._frame_id += 1

    @property
    def frame_id(self) -> int:
        """Monotonic counter incremented each time a new frame is stored."""
        with self.lock:
            return self._frame_id

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Thread-safe read of the latest frame (returns a copy)."""
        with self.lock:
            if not self.grabbed or self.frame is None:
                return False, None
            return True, self.frame.copy()

    def stop(self) -> None:
        self.running = False
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.thread = None
        if self._grabber is not None:
            self._safe_close(self._grabber)
        with self.lock:
            self.grabbed = False
            self.frame = None
        logger.info("Camera released.")
