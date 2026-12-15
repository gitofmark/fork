"""Subedar Vision: modular monocular vision and motor control for a line-following robot.

Runs on Raspberry Pi (camera + GPIO hardware), on Windows/macOS and on Linux
(where GPIO falls back to a simulation backend), from the same code base.
"""

from .config import (
    AppConfig,
    CameraConfig,
    ControlConfig,
    ForkConfig,
    GPIOConfig,
    LineFollowerConfig,
    MARKER_COLOR_PRESETS,
)
from .debug_logger import get_logger, logger, setup_logger

__version__ = "2.1.0"

__all__ = [
    "__version__",
    "AppConfig",
    "CameraConfig",
    "ControlConfig",
    "ForkConfig",
    "GPIOConfig",
    "LineFollowerConfig",
    "MARKER_COLOR_PRESETS",
    "logger",
    "get_logger",
    "setup_logger",
]

# Heavy / optional modules (OpenCV, camera, GPIO) are imported lazily so that
# ``import subedar_vision`` stays fast and works without hardware libraries.
_LAZY = {
    "RobotApp": ".app",
    "MonocularCamera": ".camera.monocular",
    "create_frame_source": ".camera",
    "GPIOInterface": ".gpio.base",
    "MockGPIO": ".gpio.mock",
    "LGPIOBackend": ".gpio.lgpio_backend",
    "create_gpio": ".gpio",
    "MotorCommandMapper": ".control",
    "RobustLineFollower": ".vision.line_follower",
    "PIDController": ".vision.pid",
    "generate_synthetic_frame": ".vision.synthetic",
    "ForkDetector": ".vision.fork",
    "ForkResult": ".vision.fork",
    "ForkBranch": ".vision.fork",
    "normalize_side": ".vision.fork",
    "generate_fork_frame": ".vision.synthetic",
}


def __getattr__(name):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(target, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
