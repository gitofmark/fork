"""Vision pipeline: preprocessing, slice tracking, steering and debug HUD.

Heavy submodules (which need OpenCV) are loaded lazily, so e.g.
``from subedar_vision.vision.state import TrackingState`` works even when
OpenCV is not installed yet.
"""
from __future__ import annotations

from ..config import LineFollowerConfig

__all__ = [
    "ControlOutput",
    "LineFollowerConfig",
    "LinePreprocessor",
    "PIDController",
    "RobustLineFollower",
    "SliceTracker",
    "SteeringController",
    "TrackingState",
    "draw_hud",
    "generate_synthetic_frame",
]

_LAZY = {
    "ControlOutput": ".steering",
    "LinePreprocessor": ".preprocessing",
    "PIDController": ".pid",
    "RobustLineFollower": ".line_follower",
    "SliceTracker": ".tracking",
    "SteeringController": ".steering",
    "TrackingState": ".state",
    "draw_hud": ".hud",
    "generate_synthetic_frame": ".synthetic",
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
