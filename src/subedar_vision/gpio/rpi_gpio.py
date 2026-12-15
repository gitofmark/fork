"""Legacy Raspberry Pi backend: ``RPi.GPIO`` (or rpi-lgpio) for motors + optional ``pigpio`` servo.

Kept for compatibility with existing wiring/projects:

* motor pins via ``RPi.GPIO`` (BCM mode)
* servo via ``pigpio`` hardware PWM when the daemon is running
  (``sudo pigpiod``), otherwise software PWM through ``RPi.GPIO.PWM`` at 50 Hz.

Prefer :class:`~subedar_vision.gpio.lgpio_backend.LGPIOBackend` on Raspberry Pi 5.
"""
from __future__ import annotations

from typing import Optional

from ..config import GPIOConfig
from ..debug_logger import logger
from .base import GPIOBackend


class RPiGPIOBackend(GPIOBackend):
    """``RPi.GPIO`` + ``pigpio``-if-available implementation."""

    name = "rpi"

    def __init__(self, config: Optional[GPIOConfig] = None):
        self.config = config or GPIOConfig()
        self._gpio = None
        self._servo_pi = None
        self._pwm = None
        self._setup_done = False

    def setup(self) -> None:
        if self._setup_done:
            return
        try:
            import RPi.GPIO as GPIO
        except Exception as exc:
            raise RuntimeError(
                f"RPi.GPIO is not installed ({exc}); install it with "
                "sudo apt install python3-rpi.gpio or use the lgpio backend"
            ) from exc

        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BCM)
        for pin in (
            self.config.pin_forward,
            self.config.pin_right,
            self.config.pin_left,
            self.config.pin_stop,
        ):
            GPIO.setup(pin, GPIO.OUT)
            GPIO.output(pin, GPIO.LOW)
        self._gpio = GPIO

        # Servo: prefer pigpio hardware PWM, fall back to RPi.GPIO software PWM
        try:
            import pigpio

            pi = pigpio.pi()
            if pi.connected:
                pi.set_mode(self.config.pin_servo, pigpio.OUTPUT)
                self._servo_pi = pi
                logger.info("Servo via pigpio hardware PWM.")
            else:
                logger.warning(
                    "pigpiod not running (start with: sudo pigpiod) - "
                    "falling back to RPi.GPIO software PWM for the servo."
                )
        except Exception as exc:
            logger.debug(f"pigpio unavailable ({exc}) - using RPi.GPIO software PWM for the servo.")

        if self._servo_pi is None:
            GPIO.setup(self.config.pin_servo, GPIO.OUT)
            self._pwm = GPIO.PWM(self.config.pin_servo, self.config.servo_frequency_hz)
            self._pwm.start(0)

        self._setup_done = True
        logger.info("RPi.GPIO initialized.")

    def write(self, pin: int, level: int) -> None:
        if self._gpio is None:
            raise RuntimeError("GPIO backend is not set up; call setup() first.")
        self._gpio.output(pin, self._gpio.HIGH if level else self._gpio.LOW)

    def set_servo_pulse_us(self, pin: int, pulse_us: int) -> None:
        if not self._setup_done:
            raise RuntimeError("GPIO backend is not set up; call setup() first.")
        pulse_us = int(pulse_us)
        if self._servo_pi is not None:
            self._servo_pi.set_servo_pulsewidth(pin, max(0, pulse_us))
            return
        if self._pwm is not None:
            if pulse_us <= 0:
                self._pwm.ChangeDutyCycle(0)
            else:
                period_us = 1_000_000.0 / max(1, self.config.servo_frequency_hz)
                duty = max(0.0, min(100.0, (pulse_us / period_us) * 100.0))
                self._pwm.ChangeDutyCycle(duty)

    def cleanup(self) -> None:
        if not self._setup_done and self._gpio is None:
            return
        if self._servo_pi is not None:
            try:
                self._servo_pi.set_servo_pulsewidth(self.config.pin_servo, 0)
                self._servo_pi.stop()
            except Exception:
                pass
            self._servo_pi = None
        if self._pwm is not None:
            try:
                self._pwm.stop()
            except Exception:
                pass
            self._pwm = None
        if self._gpio is not None:
            try:
                self._gpio.cleanup()
            except Exception:
                pass
            self._gpio = None
        self._setup_done = False
        logger.info("RPi.GPIO cleanup complete.")

    def describe(self) -> str:
        servo = "pigpio" if self._servo_pi is not None else "RPi.GPIO PWM"
        return f"RPi.GPIO + {servo}"
