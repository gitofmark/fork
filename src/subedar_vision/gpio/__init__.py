"""GPIO module: hardware-agnostic motor + servo control.

    from subedar_vision.gpio import GPIOInterface, create_gpio

    with GPIOInterface() as gpio:          # auto-selects the best backend
        gpio.send_command("F")
"""
from __future__ import annotations

from typing import Optional

from ..config import GPIOConfig
from .base import COMMANDS, GPIOBackend, GPIOInterface, angle_to_pulse_us
from .factory import (
    create_backend,
    gpio_backend_candidates,
    make_backend,
    normalize_gpio_backend,
    requested_gpio_backend,
)
from .lgpio_backend import LGPIOBackend, discover_gpiochip_numbers, resolve_gpiochip_number
from .mock import MockGPIO
from .rpi_gpio import RPiGPIOBackend


def create_gpio(config: Optional[GPIOConfig] = None) -> GPIOInterface:
    """Create a :class:`GPIOInterface` (backend is selected on ``setup()``)."""
    return GPIOInterface(config)


__all__ = [
    "COMMANDS",
    "GPIOConfig",
    "GPIOBackend",
    "GPIOInterface",
    "MockGPIO",
    "LGPIOBackend",
    "RPiGPIOBackend",
    "angle_to_pulse_us",
    "create_backend",
    "create_gpio",
    "discover_gpiochip_numbers",
    "gpio_backend_candidates",
    "make_backend",
    "normalize_gpio_backend",
    "requested_gpio_backend",
    "resolve_gpiochip_number",
]
