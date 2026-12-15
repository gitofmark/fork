"""GPIO backend selection.

Selection rules (:func:`requested_gpio_backend`):

* explicit ``config.backend`` (or ``SUBEDAR_GPIO_BACKEND`` env var) wins:
  ``"mock"``, ``"lgpio"`` or ``"rpi"``
* ``"auto"``:
  - Windows / macOS                  -> ``mock``
  - Raspberry Pi                     -> ``lgpio``, ``rpi``, then ``mock``
  - other Linux with ``/dev/gpiochip*`` -> ``lgpio``, then ``mock``
  - other Linux (no GPIO, e.g. x86)  -> ``mock`` (simulation only)

:func:`create_backend` probes the candidates and returns the first backend
that can actually be opened, so the same code runs on a Pi and on a laptop.
"""
from __future__ import annotations

import os
from typing import List, Optional

from ..config import GPIOConfig
from ..debug_logger import logger
from ..platform_info import get_platform_info
from .base import GPIOBackend
from .lgpio_backend import LGPIOBackend, discover_gpiochip_numbers
from .mock import MockGPIO
from .rpi_gpio import RPiGPIOBackend

_BACKEND_ALIASES = {
    "auto": "auto",
    "mock": "mock",
    "sim": "mock",
    "simulation": "mock",
    "dummy": "mock",
    "none": "mock",
    "lgpio": "lgpio",
    "rpi": "rpi",
    "rpi.gpio": "rpi",
    "rpigpio": "rpi",
    "pigpio": "rpi",
}


def normalize_gpio_backend(name: Optional[str]) -> str:
    """Map a user supplied backend name (or alias) to its canonical name."""
    key = (name or "auto").strip().lower()
    try:
        return _BACKEND_ALIASES[key]
    except KeyError:
        choices = ", ".join(sorted(set(_BACKEND_ALIASES.values())))
        raise ValueError(f"Unknown GPIO backend {name!r}. Choose one of: {choices}") from None


def requested_gpio_backend(config: Optional[GPIOConfig] = None) -> str:
    """Resolve config + env var into a backend name ('mock' | 'lgpio' | 'rpi' | 'auto')."""
    cfg = config or GPIOConfig()
    name = normalize_gpio_backend(cfg.backend)
    if name == "auto":
        env = os.environ.get("SUBEDAR_GPIO_BACKEND")
        if env:
            name = normalize_gpio_backend(env)
    return name


def gpio_backend_candidates(config: Optional[GPIOConfig] = None) -> List[str]:
    """Ordered list of GPIO backends that should be attempted for *config*."""
    cfg = config or GPIOConfig()
    name = requested_gpio_backend(cfg)
    if name != "auto":
        return [name]

    info = get_platform_info()
    if not info.is_linux:
        # Windows / macOS / anything else: no GPIO hardware access -> simulation
        return ["mock"]

    candidates: List[str] = []
    if info.is_raspberry_pi:
        candidates.extend(["lgpio", "rpi"])
    elif discover_gpiochip_numbers():
        # Non-Pi Linux SBC / desktop with a gpiochip exposed
        candidates.append("lgpio")
    # Simulation is always the final fallback (e.g. desktop Linux without GPIO)
    candidates.append("mock")
    return candidates


def make_backend(name: str, config: Optional[GPIOConfig] = None) -> GPIOBackend:
    """Instantiate one backend by canonical name (does not call setup())."""
    key = normalize_gpio_backend(name)
    factory = {"mock": MockGPIO, "lgpio": LGPIOBackend, "rpi": RPiGPIOBackend}.get(key)
    if factory is None:
        raise ValueError(f"Cannot instantiate backend {name!r}; choose mock, lgpio or rpi.")
    return factory(config or GPIOConfig())


def create_backend(config: Optional[GPIOConfig] = None) -> GPIOBackend:
    """Create and probe the best available GPIO backend.

    Each candidate is set up in turn; the first one that succeeds is returned
    (already set up). If every hardware candidate fails, the mock backend is
    returned so the robot logic can still run in simulation.
    """
    cfg = config or GPIOConfig()
    errors: List[str] = []
    for name in gpio_backend_candidates(cfg):
        backend = make_backend(name, cfg)
        try:
            backend.setup()
            if errors:
                logger.warning(
                    "GPIO backend fallback: using '%s' after failures (%s)",
                    name,
                    "; ".join(errors),
                )
            return backend
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            logger.debug(f"GPIO backend '{name}' unavailable: {exc}")

    logger.warning(
        "All GPIO backends failed (%s); falling back to simulation mode.",
        "; ".join(errors) if errors else "none available",
    )
    backend = MockGPIO(cfg)
    backend.setup()
    return backend
