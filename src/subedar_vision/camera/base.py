"""Abstract frame source interface shared by all camera implementations."""
from __future__ import annotations

import abc
from typing import Optional, Tuple

import numpy as np

Frame = np.ndarray


class FrameSource(abc.ABC):
    """A start/stop-able source of BGR frames (camera, video file or synthetic feed).

    Any object implementing this interface can be injected into
    :class:`subedar_vision.app.RobotApp` (useful for tests or custom cameras).
    """

    @property
    @abc.abstractmethod
    def backend_name(self) -> str:
        """Short identifier of the active backend (e.g. ``"opencv"``, ``"synthetic"``)."""

    @abc.abstractmethod
    def start(self) -> "FrameSource":
        """Open the source and begin capturing. Returns ``self``."""

    @abc.abstractmethod
    def read(self) -> Tuple[bool, Optional[Frame]]:
        """Return ``(True, frame_bgr)`` with the latest frame, or ``(False, None)``."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Stop capturing and release resources."""

    def __enter__(self) -> "FrameSource":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
