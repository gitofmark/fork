"""OpenCV window display that degrades gracefully in headless environments.

* Adds ``DISPLAY`` fallback detection on Linux (SSH without X11 -> no windows)
* Never crashes the robot loop if ``cv2.imshow`` is unsupported
  (e.g. ``opencv-python-headless`` on a Raspberry Pi Lite image)
"""
from __future__ import annotations

import os
from typing import Optional

from .debug_logger import logger


def display_available() -> bool:
    """Best-effort check whether GUI windows can be shown."""
    from .opencv import get_cv2

    try:
        cv2 = get_cv2()
    except ImportError:
        return False
    # The headless OpenCV build throws when imshow is called; detect by build info
    try:
        info = cv2.getBuildInformation()
        for line in info.splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("gui:"):
                if "none" in stripped.lower():
                    return False
                break
    except Exception:
        pass
    if os.name != "nt" and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return False
    return hasattr(cv2, "imshow")


class Display:
    """Wraps ``cv2.imshow``/``waitKey`` with safe fallbacks.

    ``show(frame, window="Robot Vision")`` returns the pressed key (or -1).
    If GUI is unavailable, it logs once and silently does nothing.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._available: Optional[bool] = None
        self._warned = False

    def _check(self) -> bool:
        if self._available is None:
            self._available = display_available() if self.enabled else False
            if self.enabled and not self._available and not self._warned:
                self._warned = True
                logger.info(
                    "Display unavailable (headless OpenCV or no DISPLAY) - running without windows."
                )
        return self._available

    def show(self, frame, window: str = "Robot Vision") -> int:
        """Display *frame*; returns ``cv2.waitKey(1) & 0xFF`` or -1 when disabled."""
        if not self._check():
            return -1
        from .opencv import get_cv2

        try:
            cv2 = get_cv2()
            cv2.imshow(window, frame)
            return cv2.waitKey(1) & 0xFF
        except Exception as exc:
            self._available = False
            if not self._warned:
                self._warned = True
                logger.info(f"Display disabled after error: {exc}")
            return -1

    def close(self) -> None:
        if self._available:
            try:
                from .opencv import get_cv2

                get_cv2().destroyAllWindows()
            except Exception:
                pass
        self._available = None
