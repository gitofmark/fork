"""Vision pipeline: preprocessing, slice tracking, steering and debug HUD.

Heavy submodules (which need OpenCV) are loaded lazily, so e.g.
``from subedar_vision.vision.state import TrackingState`` works even when
OpenCV is not installed yet.
"""
from __future__ import annotations

from ..config import ForkConfig, LineFollowerConfig, MARKER_COLOR_PRESETS

__all__ = [
    "ControlOutput",
    "ForkBranch",
    "ForkConfig",
    "ForkDetector",
    "ForkResult",
    "LineFollowerConfig",
    "LinePreprocessor",
    "MARKER_COLOR_PRESETS",
    "PIDController",
    "RobustLineFollower",
    "SliceTracker",
    "SteeringController",
    "TrackingState",
    "draw_hud",
    "generate_fork_frame",
    "generate_synthetic_frame",
    "normalize_side",
]

_LAZY = {
    "ControlOutput": ".steering",
    "ForkBranch": ".fork",
    "ForkDetector": ".fork",
    "ForkResult": ".fork",
    "LinePreprocessor": ".preprocessing",
    "PIDController": ".pid",
    "RobustLineFollower": ".line_follower",
    "SliceTracker": ".tracking",
    "SteeringController": ".steering",
    "TrackingState": ".state",
    "draw_hud": ".hud",
    "generate_fork_frame": ".synthetic",
    "generate_synthetic_frame": ".synthetic",
    "normalize_side": ".fork",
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
