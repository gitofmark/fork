"""Low-level camera grabbers and backend selection.

A *grabber* is a thin wrapper that knows how to open one kind of video source
and read frames from it:

* :class:`OpenCVGrabber`   - webcam index, video file, RTSP/HTTP stream (all platforms)
* :class:`GStreamerGrabber` - ``libcamerasrc`` pipeline (Raspberry Pi CSI camera)
* :class:`Picamera2Grabber` - libcamera / Picamera2 (Raspberry Pi OS, Pi 4 & Pi 5)
* :class:`SyntheticGrabber` - generated moving-line test feed (``--demo``)

OpenCV is imported lazily inside the methods so that this module can be imported
for backend diagnostics even when OpenCV is not installed.
"""
from __future__ import annotations

import abc
import functools
import os
import time
from typing import List, Optional, Tuple

import numpy as np

from ..config import CameraConfig
from ..opencv import get_cv2
from ..platform_info import get_platform_info

DEFAULT_GSTREAMER_PIPELINE = (
    "libcamerasrc ! "
    "video/x-raw,width={width},height={height},framerate={fps}/1,format=NV12 ! "
    "queue leaky=downstream ! videoconvert ! video/x-raw,format=BGR ! "
    "appsink max-buffers=1 drop=true sync=false"
)

_BACKEND_ALIASES = {
    "auto": "auto",
    "opencv": "opencv",
    "cv2": "opencv",
    "webcam": "opencv",
    "v4l2": "opencv",
    "gstreamer": "gstreamer",
    "gst": "gstreamer",
    "picamera2": "picamera2",
    "picam2": "picamera2",
    "libcamera": "picamera2",
    "synthetic": "synthetic",
    "demo": "synthetic",
    "sim": "synthetic",
    "simulation": "synthetic",
}


def build_gstreamer_pipeline(config: CameraConfig) -> str:
    """Build the default ``libcamerasrc`` pipeline for the configured size/fps."""
    if config.gstreamer_pipeline:
        return config.gstreamer_pipeline
    return DEFAULT_GSTREAMER_PIPELINE.format(
        width=int(config.width), height=int(config.height), fps=max(1, int(config.fps))
    )


@functools.lru_cache(maxsize=1)
def cv2_has_gstreamer() -> bool:
    """True when the installed OpenCV build was compiled with GStreamer support."""
    try:
        cv2 = get_cv2()
    except ImportError:
        return False
    try:
        build_info = cv2.getBuildInformation()
    except Exception:
        return False
    for line in build_info.splitlines():
        stripped = line.strip().lower()
        if stripped.startswith("gstreamer:"):
            return "yes" in stripped
    return False


class FrameGrabber(abc.ABC):
    """Interface implemented by all camera grabbers."""

    name = "abstract"

    def __init__(self, config: Optional[CameraConfig] = None):
        self.config = config or CameraConfig()

    @abc.abstractmethod
    def open(self) -> None:
        """Open the underlying capture device. Raises on failure."""

    @abc.abstractmethod
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Grab one frame as a BGR numpy array."""

    @abc.abstractmethod
    def close(self) -> None:
        """Release the capture device (must be safe to call repeatedly)."""

    def describe(self) -> str:
        return self.name


class OpenCVGrabber(FrameGrabber):
    """OpenCV ``VideoCapture``: webcam index, video file or network stream."""

    name = "opencv"

    def __init__(self, config: Optional[CameraConfig] = None):
        super().__init__(config)
        self._cap = None

    def open(self) -> None:
        cv2 = get_cv2()

        source = self.config.source
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            raise RuntimeError(f"could not open video source {source!r}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.width))
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.height))
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # reduce lag for real-time processing
        except Exception:
            pass

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._cap is None:
            return False, None
        grabbed, frame = self._cap.read()
        if not grabbed or frame is None:
            return False, None
        return True, frame

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def describe(self) -> str:
        return f"opencv (source={self.config.source!r})"


class GStreamerGrabber(FrameGrabber):
    """OpenCV GStreamer pipeline, by default ``libcamerasrc`` for Raspberry Pi CSI cameras."""

    name = "gstreamer"

    def __init__(self, config: Optional[CameraConfig] = None, pipeline: Optional[str] = None):
        super().__init__(config)
        self.pipeline = pipeline or build_gstreamer_pipeline(self.config)
        self._cap = None

    def open(self) -> None:
        cv2 = get_cv2()

        if not cv2_has_gstreamer():
            raise RuntimeError(
                "this OpenCV build has no GStreamer support "
                "(on Raspberry Pi OS install it with: sudo apt install python3-opencv)"
            )
        self._cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            raise RuntimeError(
                "GStreamer pipeline failed to open "
                "(is the libcamera GStreamer plugin installed? sudo apt install gstreamer1.0-libcamera)"
            )

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._cap is None:
            return False, None
        grabbed, frame = self._cap.read()
        if not grabbed or frame is None:
            return False, None
        return True, frame

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def describe(self) -> str:
        first = self.pipeline.split("!", 1)[0].strip() or "gstreamer"
        return f"gstreamer ({first})"


class Picamera2Grabber(FrameGrabber):
    """Raspberry Pi ``Picamera2`` backend (works on Pi 5 with the RP1 camera stack)."""

    name = "picamera2"

    def __init__(self, config: Optional[CameraConfig] = None):
        super().__init__(config)
        self._picam = None

    def open(self) -> None:
        try:
            from picamera2 import Picamera2
        except Exception as exc:
            raise RuntimeError(
                f"picamera2 is not installed ({exc}); install it with: sudo apt install python3-picamera2"
            ) from exc

        width = int(self.config.width) - (int(self.config.width) % 2)
        height = int(self.config.height) - (int(self.config.height) % 2)
        try:
            picam = Picamera2()
            # In libcamera "RGB888" has memory order [B, G, R] which is exactly
            # what OpenCV expects, so no channel swap is needed afterwards.
            picam_config = picam.create_video_configuration(
                main={"size": (width, height), "format": "RGB888"},
                buffer_count=4,
            )
            picam.configure(picam_config)
            picam.start()
        except Exception as exc:
            raise RuntimeError(f"could not start Picamera2 camera: {exc}") from exc
        self._picam = picam

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._picam is None:
            return False, None
        try:
            frame = self._picam.capture_array()
        except Exception:
            return False, None
        if frame is None:
            return False, None
        if frame.ndim == 2:
            cv2 = get_cv2()
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 4:
            frame = frame[:, :, :3]
        return True, np.ascontiguousarray(frame)

    def close(self) -> None:
        picam = self._picam
        self._picam = None
        if picam is None:
            return
        try:
            picam.stop()
        except Exception:
            pass
        closer = getattr(picam, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:
                pass

    def describe(self) -> str:
        return f"picamera2 ({int(self.config.width)}x{int(self.config.height)} RGB888)"


class SyntheticGrabber(FrameGrabber):
    """Generates a moving synthetic scene so the whole pipeline runs without a camera."""

    name = "synthetic"

    def __init__(self, config: Optional[CameraConfig] = None):
        super().__init__(config)
        self._time = 0.0
        self._fps = max(1, int(self.config.fps or 30))
        self._running = False

    def open(self) -> None:
        self._time = 0.0
        self._running = True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._running:
            return False, None
        from ..vision.synthetic import generate_fork_frame, generate_synthetic_frame

        if str(getattr(self.config, "synthetic_scene", "line")).lower() == "fork":
            marker = getattr(self.config, "synthetic_fork_marker", "left")
            if marker is not None:
                marker = str(marker).lower()
            frame = generate_fork_frame(
                self._time, int(self.config.width), int(self.config.height), marker=marker
            )
        else:
            frame = generate_synthetic_frame(
                self._time, int(self.config.width), int(self.config.height)
            )
        self._time += 1.0 / self._fps
        time.sleep(1.0 / self._fps)  # pace the feed at the configured fps
        return True, frame

    def close(self) -> None:
        self._running = False

    def describe(self) -> str:
        scene = str(getattr(self.config, "synthetic_scene", "line")).lower()
        return (
            f"synthetic {scene} demo feed "
            f"({int(self.config.width)}x{int(self.config.height)} @ {self._fps} fps)"
        )


_GRABBER_CLASSES = {
    "opencv": OpenCVGrabber,
    "gstreamer": GStreamerGrabber,
    "picamera2": Picamera2Grabber,
    "synthetic": SyntheticGrabber,
}


def normalize_camera_backend(name: Optional[str]) -> str:
    """Map a user supplied backend name (or alias) to its canonical name."""
    key = (name or "auto").strip().lower()
    try:
        return _BACKEND_ALIASES[key]
    except KeyError:
        choices = ", ".join(sorted(set(_BACKEND_ALIASES.values())))
        raise ValueError(f"Unknown camera backend {name!r}. Choose one of: {choices}") from None


def requested_camera_backend(config: Optional[CameraConfig] = None) -> str:
    """Resolve config + ``SUBEDAR_CAMERA_BACKEND`` env var into a backend name."""
    cfg = config or CameraConfig()
    name = normalize_camera_backend(cfg.backend)
    if name == "auto":
        env = os.environ.get("SUBEDAR_CAMERA_BACKEND")
        if env:
            name = normalize_camera_backend(env)
    return name


def camera_backend_candidates(config: Optional[CameraConfig] = None) -> List[str]:
    """Ordered list of camera backends to try for *config*."""
    cfg = config or CameraConfig()
    name = requested_camera_backend(cfg)
    if name != "auto":
        return [name]

    source = cfg.source
    if isinstance(source, str) and "!" in source:
        # A raw GStreamer pipeline was passed as the source.
        return ["gstreamer"]

    info = get_platform_info()
    if info.is_raspberry_pi and not isinstance(source, str):
        return ["picamera2", "gstreamer", "opencv"]
    return ["opencv"]


def make_grabber(name: str, config: Optional[CameraConfig] = None) -> FrameGrabber:
    """Instantiate one grabber by canonical backend name."""
    cfg = config or CameraConfig()
    if name not in _GRABBER_CLASSES:
        choices = ", ".join(sorted(_GRABBER_CLASSES))
        raise ValueError(f"Unknown camera backend {name!r}. Choose one of: {choices}")
    if name == "gstreamer":
        pipeline = None
        if isinstance(cfg.source, str) and "!" in cfg.source:
            pipeline = cfg.source
        elif cfg.gstreamer_pipeline:
            pipeline = cfg.gstreamer_pipeline
        return GStreamerGrabber(cfg, pipeline=pipeline)
    return _GRABBER_CLASSES[name](cfg)


def build_grabber_candidates(config: Optional[CameraConfig] = None) -> List[FrameGrabber]:
    """Build grabbers in the order they should be attempted."""
    cfg = config or CameraConfig()
    return [make_grabber(name, cfg) for name in camera_backend_candidates(cfg)]
