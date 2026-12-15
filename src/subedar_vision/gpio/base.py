"""GPIO abstraction layer.

Two layers:

* :class:`GPIOBackend` - low-level byte-level interface implemented by
  :class:`~subedar_vision.gpio.mock.MockGPIO`,
  :class:`~subedar_vision.gpio.lgpio_backend.LGPIOBackend` and
  :class:`~subedar_vision.gpio.rpi_gpio.RPiGPIOBackend`.
* :class:`GPIOInterface` - high-level, hardware-agnostic API used by the robot:
  motor commands ('F', 'R', 'L', 'S'), the camera-tilt servo and a
  safety-first cleanup.

Every backend works with BCM pin numbers. When two motor pins could ever be
HIGH at the same time, :meth:`GPIOInterface.send_command` avoids it by pulling
all motor pins LOW before raising the requested one.
"""
from __future__ import annotations

import abc
from typing import Dict, Optional

from ..config import GPIOConfig
from ..debug_logger import logger

# Valid motor commands, in canonical order
COMMANDS = ("F", "R", "L", "S")


def angle_to_pulse_us(angle: float, min_us: int = 500, max_us: int = 2500) -> int:
    """Convert a servo angle (0-180 degrees) to a pulse width in microseconds."""
    angle = max(0.0, min(180.0, float(angle)))
    return int(round(min_us + (angle / 180.0) * (max_us - min_us)))


class GPIOBackend(abc.ABC):
    """Low-level GPIO driver contract."""

    name = "abstract"

    @abc.abstractmethod
    def setup(self) -> None:
        """Claim/configure all pins. Raises on failure."""

    @abc.abstractmethod
    def write(self, pin: int, level: int) -> None:
        """Drive *pin* to *level* (0 = LOW, 1 = HIGH)."""

    @abc.abstractmethod
    def set_servo_pulse_us(self, pin: int, pulse_us: int) -> None:
        """Output a servo pulse of *pulse_us* microseconds (0 = stop pulses)."""

    @abc.abstractmethod
    def cleanup(self) -> None:
        """Release pins / close handles. Must be safe to call twice."""

    def describe(self) -> str:
        return self.name


class GPIOInterface:
    """High-level robot motor + servo controller.

    Example::

        with GPIOInterface() as gpio:
            gpio.set_servo_angle(165)
            gpio.send_command("F")
            gpio.send_command("S")
    """

    def __init__(self, config: Optional[GPIOConfig] = None, backend: Optional[GPIOBackend] = None):
        self.config = config or GPIOConfig()
        self.command_pins: Dict[str, int] = {
            "F": self.config.pin_forward,
            "R": self.config.pin_right,
            "L": self.config.pin_left,
            "S": self.config.pin_stop,
        }
        self.servo_pin = self.config.pin_servo
        self._backend = backend
        self._initialized = False
        self._last_cmd: Optional[str] = None
        self._last_angle: Optional[float] = None
        self._last_pulse_us: Optional[int] = None

    # ------------------------------------------------------------------
    # Backend management
    # ------------------------------------------------------------------
    @property
    def backend(self) -> GPIOBackend:
        if self._backend is None:
            from .factory import create_backend

            self._backend = create_backend(self.config)
        return self._backend

    @property
    def backend_name(self) -> str:
        if self._backend is None:
            from .factory import requested_gpio_backend

            return requested_gpio_backend(self.config)
        return self._backend.name

    @property
    def initialized(self) -> bool:
        return self._initialized

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def setup(self) -> "GPIOInterface":
        if self._initialized:
            return self
        backend = self.backend
        backend.setup()
        self._initialized = True
        description = (
            backend.describe()
            if callable(getattr(backend, "describe", None))
            else getattr(backend, "name", type(backend).__name__)
        )
        logger.info(f"GPIO initialized (backend: {description}).")
        return self

    def cleanup(self) -> None:
        if not self._initialized:
            return
        try:
            if self._backend is not None:
                # Always force the stop command on shutdown, even if 'S' was
                # already the last command (ensures hardware is really LOW/HIGH).
                self._apply_command("S")
        finally:
            try:
                if self._backend is not None:
                    self._backend.set_servo_pulse_us(self.servo_pin, 0)
                    self._backend.cleanup()
            finally:
                self._initialized = False
                logger.info("GPIO cleanup complete.")

    # ------------------------------------------------------------------
    # Motor commands
    # ------------------------------------------------------------------
    def _validate_command(self, cmd: str) -> str:
        if not isinstance(cmd, str):
            raise ValueError(f"Invalid command {cmd!r}. Use 'F', 'R', 'L', or 'S'.")
        cmd = cmd.strip().upper()
        if cmd not in self.command_pins:
            raise ValueError(f"Invalid command '{cmd}'. Use 'F', 'R', 'L', or 'S'.")
        return cmd

    def send_command(self, cmd: str) -> None:
        """Drive the motor for *cmd* ('F', 'R', 'L' or 'S'). Case-insensitive.

        Safety interlock: every motor pin is pulled LOW before the requested
        pin is driven HIGH, so two motor pins are never HIGH together.
        Repeated identical commands are a no-op at the hardware level.
        """
        cmd = self._validate_command(cmd)
        if cmd == self._last_cmd:
            return
        self._apply_command(cmd)

    def _apply_command(self, cmd: str) -> None:
        backend = self.backend
        for pin in self.command_pins.values():
            backend.write(pin, 0)
        backend.write(self.command_pins[cmd], 1)
        if getattr(backend, "name", "") == "mock":
            logger.info(f"[GPIO Mock] Command: {cmd} (Pin {self.command_pins[cmd]} HIGH)")
        else:
            logger.debug(f"GPIO Command: {cmd} (Pin {self.command_pins[cmd]} HIGH)")
        self._last_cmd = cmd

    # ------------------------------------------------------------------
    # Servo
    # ------------------------------------------------------------------
    def set_servo_angle(self, angle: float) -> None:
        """Move the camera tilt servo to *angle* degrees (clamped to 0-180)."""
        angle = max(0.0, min(180.0, float(angle)))
        pulse_us = angle_to_pulse_us(
            angle, self.config.servo_min_us, self.config.servo_max_us
        )
        if angle == self._last_angle:
            return
        self.backend.set_servo_pulse_us(self.servo_pin, pulse_us)
        if getattr(self._backend, "name", "") == "mock":
            logger.info(f"[GPIO Mock] Servo: {angle:.1f} deg ({pulse_us} us on Pin {self.servo_pin})")
        else:
            logger.debug(f"Servo: {angle:.1f} deg ({pulse_us} us on Pin {self.servo_pin})")
        self._last_angle = angle
        self._last_pulse_us = pulse_us

    def stop_servo(self) -> None:
        """Stop sending pulses (the servo stays where it is, without jitter)."""
        self.backend.set_servo_pulse_us(self.servo_pin, 0)
        self._last_angle = None
        self._last_pulse_us = None

    @property
    def last_angle(self) -> Optional[float]:
        return self._last_angle

    @property
    def last_pulse_us(self) -> Optional[int]:
        return self._last_pulse_us

    @property
    def last_command(self) -> Optional[str]:
        return self._last_cmd

    def pin_levels(self) -> Dict[str, int]:
        """Current logical motor pin levels keyed by command letter (mostly for tests)."""
        levels: Dict[str, int] = {}
        for cmd, pin in self.command_pins.items():
            getter = getattr(self._backend, "get_level", None)
            if callable(getter):
                levels[cmd] = int(bool(getter(pin)))
            else:
                levels[cmd] = 1 if self._last_cmd == cmd else 0
        return levels

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------
    def __enter__(self) -> "GPIOInterface":
        return self.setup()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cleanup()
