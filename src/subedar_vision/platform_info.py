"""Platform / Raspberry Pi detection helpers.

Used by the GPIO and camera factories to pick the right backend:

* Windows / macOS / generic Linux  -> mock GPIO, OpenCV camera
* Raspberry Pi                     -> lgpio (or RPi.GPIO + pigpio) and
                                      picamera2 / GStreamer / OpenCV camera
"""
from __future__ import annotations

import functools
import os
import platform
from dataclasses import dataclass
from typing import Optional

_MODEL_PATHS = (
    "/proc/device-tree/model",
    "/sys/firmware/devicetree/base/model",
)


@dataclass(frozen=True)
class PlatformInfo:
    """Snapshot of the machine we are running on."""

    system: str
    machine: str
    os_name: str
    is_windows: bool
    is_linux: bool
    is_raspberry_pi: bool
    pi_model: Optional[str]
    is_pi5: bool

    def describe(self) -> str:
        text = f"{self.system} {self.machine}"
        if self.pi_model:
            text += f" ({self.pi_model})"
        return text


def _clean_model(raw: bytes) -> str:
    return raw.decode("utf-8", errors="ignore").strip("\x00 \t\r\n")


def _read_pi_model() -> Optional[str]:
    """Read the device-tree model string on a Raspberry Pi (None on other machines)."""
    for path in _MODEL_PATHS:
        try:
            with open(path, "rb") as fh:
                model = _clean_model(fh.read())
            if model:
                return model
        except OSError:
            continue
    # Fallback for systems without device-tree: parse /proc/cpuinfo "Model : ..."
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.lower().startswith("model") and "raspberry pi" in line.lower():
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def is_pi5_model(model: Optional[str]) -> bool:
    """True for Raspberry Pi 5 / Pi 500 / Compute Module 5 (RP1 GPIO controller)."""
    if not model:
        return False
    text = model.lower()
    return (
        "raspberry pi 5" in text
        or "compute module 5" in text
        or "raspberry pi 500" in text
        or " pi 500" in text
    )


@functools.lru_cache(maxsize=1)
def get_platform_info() -> PlatformInfo:
    """Detect OS, architecture and Raspberry Pi model (cached)."""
    system = platform.system()
    machine = platform.machine()
    model = _read_pi_model()
    is_pi = bool(model and "raspberry pi" in model.lower())
    return PlatformInfo(
        system=system,
        machine=machine,
        os_name=os.name,
        is_windows=(os.name == "nt"),
        is_linux=(system == "Linux"),
        is_raspberry_pi=is_pi,
        pi_model=model if is_pi else None,
        is_pi5=is_pi and is_pi5_model(model),
    )
