"""Simulation GPIO backend.

Used on Windows, macOS and Linux machines without GPIO hardware (including
desktop Linux / CI). Commands are validated and tracked exactly like on a
Raspberry Pi, but nothing is written to hardware - state changes are logged
as ``[GPIO Mock]`` entries so the whole robot logic can be tested safely.
"""
from __future__ import annotations

from typing import Dict, Optional

from ..config import GPIOConfig
from ..debug_logger import logger
from .base import GPIOBackend


class MockGPIO(GPIOBackend):
    """In-memory GPIO backend that records pin levels instead of driving hardware."""

    name = "mock"

    def __init__(self, config: Optional[GPIOConfig] = None):
        self.config = config or GPIOConfig()
        self.levels: Dict[int, int] = {}
        self.pulses_us: Dict[int, int] = {}
        self.command_log = []  # list of ("write", pin, level) / ("servo", pin, pulse_us)
        self._setup_done = False

    def setup(self) -> None:
        if self._setup_done:
            return
        self._setup_done = True
        logger.info("[GPIO Mock] Running GPIO in simulation mode.")
        for pin in (
            self.config.pin_forward,
            self.config.pin_right,
            self.config.pin_left,
            self.config.pin_stop,
            self.config.pin_servo,
        ):
            self.levels[pin] = 0

    def write(self, pin: int, level: int) -> None:
        level = 1 if level else 0
        self.levels[pin] = level
        self.command_log.append(("write", pin, level))

    def set_servo_pulse_us(self, pin: int, pulse_us: int) -> None:
        pulse_us = max(0, int(pulse_us))
        self.pulses_us[pin] = pulse_us
        self.command_log.append(("servo", pin, pulse_us))

    def get_level(self, pin: int) -> int:
        return self.levels.get(pin, 0)

    def get_pulse_us(self, pin: int) -> int:
        return self.pulses_us.get(pin, 0)

    def cleanup(self) -> None:
        if not self._setup_done:
            return
        self._setup_done = False
        logger.info("[GPIO Mock] Cleanup complete.")

    def describe(self) -> str:
        return "mock (simulation)"
