"""Backward-compatibility shims for the original (v1) flat module layout.

The v1 project was imported as a set of top-level files::

    import config
    from camera_module import MonocularCamera
    from gpio_interface import GPIOInterface
    from debug_logger import logger

If other scripts in your robot project still use those names, import the
bridge once at startup::

    import subedar_vision_bridge  # noqa: F401  (registers the v1 names)
    from gpio_interface import GPIOInterface

This module exposes the helpers that make that work. OpenCV is only imported
if the v1 ``line_follower`` names are actually used.
"""
from __future__ import annotations

import importlib
import os
import sys
import types

from . import config as _config_module


def make_legacy_config(**overrides) -> types.ModuleType:
    """Create a module-like object equivalent to the v1 ``config.py``."""
    camera = _config_module.CameraConfig()
    app = _config_module.AppConfig()
    module = types.ModuleType("config")
    module.CAMERA_SOURCE = camera.source
    module.FRAME_WIDTH = camera.width
    module.FRAME_HEIGHT = camera.height
    module.DEBUG = app.debug
    module.GPIO = app.gpio
    module.LINE_FOLLOWER = app.line_follower
    module.APP = app
    for key, value in overrides.items():
        setattr(module, key, value)
    return module


class _LegacyLineFollowerModule(types.ModuleType):
    """``line_follower`` alias whose OpenCV-dependent names load on first access."""

    _LAZY_SOURCES = {
        "RobustLineFollower": ("subedar_vision.vision.line_follower", "RobustLineFollower"),
        "PIDController": ("subedar_vision.vision.pid", "PIDController"),
        "generate_synthetic_frame": ("subedar_vision.vision.synthetic", "generate_synthetic_frame"),
    }

    def __getattr__(self, name: str):
        source = self._LAZY_SOURCES.get(name)
        if source is None:
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")
        module_name, attr = source
        value = getattr(importlib.import_module(module_name), attr)
        setattr(self, name, value)  # cache for subsequent lookups
        return value


def install_legacy_aliases(force: bool = False) -> None:
    """Register ``config``, ``camera_module``, ``gpio_interface``, ``debug_logger``
    and ``line_follower`` in ``sys.modules`` pointing at the v2 package.

    Safe to call multiple times. Existing modules are left untouched unless
    ``force=True``. OpenCV is only imported if the v1 ``line_follower`` names
    are actually used.
    """
    from . import camera, debug_logger, gpio

    cfg = _config_module.GPIOConfig()

    legacy_gpio = types.ModuleType("gpio_interface")
    legacy_gpio.GPIOInterface = gpio.GPIOInterface
    legacy_gpio.GPIOBackend = gpio.GPIOBackend
    legacy_gpio.MockGPIO = gpio.MockGPIO
    legacy_gpio.IS_WINDOWS = os.name == "nt"
    legacy_gpio.PIN_FORWARD = cfg.pin_forward
    legacy_gpio.PIN_RIGHT = cfg.pin_right
    legacy_gpio.PIN_LEFT = cfg.pin_left
    legacy_gpio.PIN_STOP = cfg.pin_stop
    legacy_gpio.PIN_SERVO = cfg.pin_servo
    legacy_gpio.SERVO_MIN_US = cfg.servo_min_us
    legacy_gpio.SERVO_MAX_US = cfg.servo_max_us
    legacy_gpio.create_gpio = gpio.create_gpio

    legacy_camera = types.ModuleType("camera_module")
    legacy_camera.MonocularCamera = camera.MonocularCamera
    legacy_camera.FrameSource = camera.FrameSource
    legacy_camera.create_frame_source = camera.create_frame_source

    legacy_debug = types.ModuleType("debug_logger")
    legacy_debug.logger = debug_logger.logger
    legacy_debug.setup_logger = debug_logger.setup_logger

    legacy_line = _LegacyLineFollowerModule("line_follower")
    legacy_line.__doc__ = (
        "Compatibility alias for subedar_vision.vision.line_follower "
        "(OpenCV is imported on first use of its classes)."
    )
    legacy_line.LineFollowerConfig = _config_module.LineFollowerConfig

    aliases = {
        "config": make_legacy_config(),
        "gpio_interface": legacy_gpio,
        "camera_module": legacy_camera,
        "debug_logger": legacy_debug,
        "line_follower": legacy_line,
    }
    for name, module in aliases.items():
        if force or name not in sys.modules:
            sys.modules[name] = module


__all__ = ["install_legacy_aliases", "make_legacy_config"]
