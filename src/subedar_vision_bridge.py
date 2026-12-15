"""Compatibility bridge for the legacy v1 module names.

Import this once at startup::

    import subedar_vision_bridge  # noqa: F401
    from camera_module import MonocularCamera
    from gpio_interface import GPIOInterface
    from debug_logger import logger
"""
from subedar_vision.legacy import install_legacy_aliases

install_legacy_aliases(force=True)
