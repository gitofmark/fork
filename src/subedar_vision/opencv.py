"""OpenCV import helper with platform-specific, actionable error messages.

OpenCV (the ``cv2`` module) cannot be shipped inside this package because each
platform needs a different build:

* Windows / macOS / desktop Linux: ``opencv-python``
* headless Linux (servers, SSH, containers, Raspberry Pi OS Lite):
  ``opencv-python-headless`` or the distro ``python3-opencv``
* Raspberry Pi: ``sudo apt install python3-opencv`` (includes GStreamer/libcamera)

If the import fails (missing package, missing libGL, architecture mismatch),
:func:`get_cv2` raises an ``ImportError`` that explains exactly what to install.
"""
from __future__ import annotations

from typing import Any


def _build_hint(exc: BaseException) -> str:
    text = str(exc)
    lines = [f"OpenCV (cv2) could not be imported: {text}"]
    try:
        from .platform_info import get_platform_info

        info = get_platform_info()
    except Exception:  # pragma: no cover - platform detection must never mask the real error
        info = None

    if info is not None and info.is_raspberry_pi:
        lines.append("Raspberry Pi: install the distro build:  sudo apt install python3-opencv")
    elif info is not None and info.is_linux:
        lines.append("Linux options:")
        lines.append("  pip install opencv-python-headless   # servers / SSH / no display")
        lines.append("  pip install opencv-python            # desktop with display")
        lines.append("  sudo apt install python3-opencv      # Debian / Ubuntu")
        if "libgl" in text.lower():
            lines.append(
                "libGL is missing for the GUI build: sudo apt install libgl1 libglib2.0-0 "
                "or use opencv-python-headless"
            )
    else:
        lines.append("Install OpenCV with:  pip install opencv-python")
    return "\n".join(lines)


def get_cv2() -> Any:
    """Return the imported ``cv2`` module, or raise a helpful ``ImportError``."""
    try:
        import cv2

        return cv2
    except Exception as exc:  # ImportError, OSError (missing shared libs), ...
        raise ImportError(_build_hint(exc)) from exc


def cv2_available() -> bool:
    """True when OpenCV can be imported on this machine."""
    try:
        get_cv2()
        return True
    except ImportError:
        return False


def cv2_import_error() -> str:
    """Return the error text from trying to import OpenCV (empty when it works)."""
    try:
        get_cv2()
        return ""
    except ImportError as exc:
        return str(exc)
