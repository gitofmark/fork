"""Camera module: threaded capture with pluggable backends.

    from subedar_vision.camera import MonocularCamera, create_frame_source

    with create_frame_source() as cam:
        ok, frame = cam.read()
"""
from __future__ import annotations

from typing import Optional

from ..config import CameraConfig
from .base import Frame, FrameSource
from .grabbers import (
    FrameGrabber,
    GStreamerGrabber,
    OpenCVGrabber,
    Picamera2Grabber,
    SyntheticGrabber,
    build_gstreamer_pipeline,
    build_grabber_candidates,
    camera_backend_candidates,
    make_grabber,
    normalize_camera_backend,
)
from .monocular import MonocularCamera


def create_frame_source(config: Optional[CameraConfig] = None) -> MonocularCamera:
    """Create a :class:`MonocularCamera` for *config* (backends are opened on ``start()``)."""
    return MonocularCamera(config)


__all__ = [
    "CameraConfig",
    "Frame",
    "FrameSource",
    "FrameGrabber",
    "MonocularCamera",
    "OpenCVGrabber",
    "GStreamerGrabber",
    "Picamera2Grabber",
    "SyntheticGrabber",
    "build_gstreamer_pipeline",
    "build_grabber_candidates",
    "camera_backend_candidates",
    "make_grabber",
    "normalize_camera_backend",
    "create_frame_source",
]
