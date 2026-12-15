"""GPIO backend based on ``lgpio`` (works on Raspberry Pi 4, Pi 5 and other Linux SBCs).

``lgpio`` talks to the kernel's ``/dev/gpiochip*`` character devices, so it
works on every Raspberry Pi model including the Pi 5 (RP1 controller) where
the legacy ``RPi.GPIO`` and ``pigpio`` do not.

The correct gpiochip number is resolved automatically:

1. ``SUBEDAR_GPIOCHIP`` / ``RPI_LGPIO_CHIP`` environment variable override
2. sysfs chip-label match (``pinctrl-rp1``, ``pinctrl-bcm2711``, ``pinctrl-bcm2835``)
3. every other ``/dev/gpiochip*`` in ascending order (0 first)

Each candidate is actually opened; the first one that succeeds wins.
"""
from __future__ import annotations

import glob
import os
from typing import List, Optional

from ..config import GPIOConfig
from ..debug_logger import logger
from .base import GPIOBackend

# Chip labels used by Raspberry Pi GPIO controllers (see /sys/class/gpio/gpiochipN/label)
_PREFERRED_CHIP_LABELS = ("pinctrl-rp1", "pinctrl-bcm2711", "pinctrl-bcm2835")


def _read_sysfs_chip_label(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def discover_gpiochip_numbers() -> List[int]:
    """Return gpiochip numbers found under ``/dev/gpiochip*`` (never raises)."""
    numbers = []
    for dev in glob.glob("/dev/gpiochip*"):
        suffix = dev.rsplit("gpiochip", 1)[-1]
        if suffix.isdigit():
            numbers.append(int(suffix))
    # De-duplicate (e.g. a symlink /dev/gpiochip4 -> gpiochip0) while keeping order
    seen = set()
    unique = []
    for num in numbers:
        if num not in seen:
            seen.add(num)
            unique.append(num)
    return unique


def order_chip_candidates(numbers: List[int]) -> List[int]:
    """Order gpiochip candidates: sysfs-label matches first, then 0, then the rest."""
    if not numbers:
        return []
    labels = {}
    for num in numbers:
        labels[num] = _read_sysfs_chip_label(f"/sys/class/gpio/gpiochip{num}/label")

    preferred: List[int] = []
    for wanted in _PREFERRED_CHIP_LABELS:
        for num in numbers:
            if labels.get(num) == wanted and num not in preferred:
                preferred.append(num)
    if 0 in numbers and 0 not in preferred:
        preferred.append(0)
    for num in sorted(numbers):
        if num not in preferred:
            preferred.append(num)
    return preferred


def gpiochip_candidates() -> List[int]:
    """Ordered gpiochip numbers to try: env override, then sysfs-ordered devices."""
    env_chip = os.environ.get("SUBEDAR_GPIOCHIP") or os.environ.get("RPI_LGPIO_CHIP")
    if env_chip:
        try:
            return [int(env_chip)]
        except ValueError:
            logger.warning(f"Ignoring non-numeric gpiochip override: {env_chip!r}")
    return order_chip_candidates(discover_gpiochip_numbers())


def resolve_gpiochip_number() -> Optional[int]:
    """Pick the gpiochip that most likely owns the 40-pin header (None if no chip exists)."""
    candidates = gpiochip_candidates()
    return candidates[0] if candidates else None


class LGPIOBackend(GPIOBackend):
    """``lgpio`` implementation: digital outputs + software-timed servo pulses."""

    name = "lgpio"

    def __init__(self, config: Optional[GPIOConfig] = None, chip: Optional[int] = None):
        self.config = config or GPIOConfig()
        self._chip = chip
        self._handle: Optional[int] = None
        self._claimed: List[int] = []
        self._lgpio = None
        self._exceptions: tuple = (Exception,)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _import_lgpio(self):
        if self._lgpio is None:
            import lgpio  # raises ImportError on systems without lgpio

            self._lgpio = lgpio
            exc_type = getattr(lgpio, "error", None)
            self._exceptions = (exc_type,) if isinstance(exc_type, type) else ()
        return self._lgpio

    def _error_text(self, code_or_exc) -> str:
        lgpio = self._lgpio
        if isinstance(code_or_exc, int):
            try:
                return lgpio.error_text(code_or_exc)
            except Exception:
                return f"error code {code_or_exc}"
        return str(code_or_exc)

    def _check(self, rc: int, action: str) -> None:
        """Convert lgpio's negative error codes into RuntimeError."""
        if isinstance(rc, int) and rc < 0:
            raise RuntimeError(f"{action} failed: {self._error_text(rc)}")

    @property
    def chip(self) -> Optional[int]:
        return self._chip

    # ------------------------------------------------------------------
    def _open_chip(self) -> int:
        """Open the first gpiochip that works, in candidate order."""
        lgpio = self._import_lgpio()
        explicit = self._chip is not None
        candidates = [self._chip] if explicit else gpiochip_candidates()
        if not candidates:
            raise RuntimeError(
                "No /dev/gpiochip* device found - this machine has no GPIO hardware."
            )

        errors: List[str] = []
        for chip in candidates:
            try:
                handle = lgpio.gpiochip_open(chip)
            except Exception as exc:  # lgpio raises lgpio.error by default
                errors.append(f"gpiochip{chip}: {self._error_text(exc)}")
                continue
            if isinstance(handle, int) and handle >= 0:
                self._chip = chip
                return handle
            errors.append(f"gpiochip{chip}: {self._error_text(handle)}")

        detail = "; ".join(errors)
        raise RuntimeError(
            f"Could not open a GPIO chip ({detail}). "
            "On Raspberry Pi: add your user to the gpio group "
            "(sudo usermod -aG gpio $USER, then log out/in) and check 'gpiodetect'."
        )

    # ------------------------------------------------------------------
    def setup(self) -> None:
        if self._handle is not None:
            return
        lgpio = self._import_lgpio()
        handle = self._open_chip()
        self._handle = handle
        self._claimed = []
        try:
            for pin in (
                self.config.pin_forward,
                self.config.pin_right,
                self.config.pin_left,
                self.config.pin_stop,
                self.config.pin_servo,
            ):
                try:
                    rc = lgpio.gpio_claim_output(handle, pin, 0)
                except Exception as exc:
                    raise RuntimeError(
                        f"Could not claim GPIO {pin}: {self._error_text(exc)} "
                        "(is another program or a kernel driver using the pin?)"
                    ) from exc
                self._check(rc, f"gpio_claim_output({pin})")
                self._claimed.append(pin)
        except Exception:
            self.cleanup()
            raise
        logger.info(f"lgpio initialized on /dev/gpiochip{self._chip}.")

    def write(self, pin: int, level: int) -> None:
        if self._handle is None:
            raise RuntimeError("GPIO backend is not set up; call setup() first.")
        lgpio = self._import_lgpio()
        try:
            rc = lgpio.gpio_write(self._handle, pin, 1 if level else 0)
        except Exception as exc:
            raise RuntimeError(
                f"gpio_write({pin}) failed: {self._error_text(exc)}"
            ) from exc
        self._check(rc, f"gpio_write({pin})")

    def set_servo_pulse_us(self, pin: int, pulse_us: int) -> None:
        if self._handle is None:
            raise RuntimeError("GPIO backend is not set up; call setup() first.")
        lgpio = self._import_lgpio()
        pulse_us = int(pulse_us)
        if pulse_us > 0:
            pulse_us = max(
                self.config.servo_min_us,
                min(self.config.servo_max_us, pulse_us),
            )
        try:
            rc = lgpio.tx_servo(
                self._handle, pin, pulse_us, self.config.servo_frequency_hz
            )
        except Exception as exc:
            raise RuntimeError(
                f"tx_servo({pin}, {pulse_us}) failed: {self._error_text(exc)}"
            ) from exc
        self._check(rc, f"tx_servo({pin}, {pulse_us})")

    def cleanup(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is None:
            return
        lgpio = self._lgpio
        if lgpio is None:
            return
        try:
            lgpio.tx_servo(handle, self.config.pin_servo, 0)
        except Exception:
            pass
        for pin in self._claimed:
            try:
                lgpio.gpio_free(handle, pin)
            except Exception:
                pass
        self._claimed = []
        try:
            lgpio.gpiochip_close(handle)
        except Exception:
            pass

    def describe(self) -> str:
        chip = f"/dev/gpiochip{self._chip}" if self._chip is not None else "auto"
        return f"lgpio ({chip})"
