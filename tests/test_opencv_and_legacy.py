import sys

import pytest

from subedar_vision import opencv as opencv_mod
from subedar_vision.opencv import cv2_available, cv2_import_error, get_cv2


def test_get_cv2_returns_module_when_installed():
    if cv2_available():
        cv2 = get_cv2()
        assert hasattr(cv2, "cvtColor") or hasattr(cv2, "VideoCapture")
        assert cv2_import_error() == ""


def test_get_cv2_raises_helpful_import_error(monkeypatch):
    # Simulate cv2 missing
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(ImportError) as excinfo:
        get_cv2()
    message = str(excinfo.value)
    assert "OpenCV" in message
    # contains at least one install suggestion for the current platform
    assert "pip install" in message or "apt install" in message


def test_cv2_available_false_when_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    assert cv2_available() is False
    assert "OpenCV" in cv2_import_error()


def test_build_hint_mentions_pi_on_raspberry_pi(monkeypatch):
    from subedar_vision import platform_info as pi_mod

    monkeypatch.setattr(pi_mod, "_read_pi_model", lambda: "Raspberry Pi 5 Model B Rev 1.0")
    pi_mod.get_platform_info.cache_clear()
    hint = opencv_mod._build_hint(ImportError("No module named 'cv2'"))
    assert "python3-opencv" in hint
    pi_mod.get_platform_info.cache_clear()


def test_build_hint_mentions_libgl(monkeypatch):
    from subedar_vision import platform_info as pi_mod

    monkeypatch.setattr(pi_mod, "_read_pi_model", lambda: None)
    pi_mod.get_platform_info.cache_clear()
    hint = opencv_mod._build_hint(ImportError("libGL.so.1: cannot open shared object file"))
    assert "libgl1" in hint or "opencv-python-headless" in hint


# ---------------------------------------------------------------------------
# Legacy bridge
# ---------------------------------------------------------------------------
def test_legacy_aliases_register_v1_names():
    from subedar_vision.legacy import install_legacy_aliases

    install_legacy_aliases(force=True)
    import config as legacy_config
    import camera_module
    import gpio_interface
    import debug_logger as legacy_logger
    import line_follower as legacy_lf
    from subedar_vision.config import GPIOConfig

    cfg = GPIOConfig()
    assert legacy_config.CAMERA_SOURCE == 0
    assert legacy_config.FRAME_WIDTH == 640 and legacy_config.FRAME_HEIGHT == 480
    assert hasattr(camera_module, "MonocularCamera")
    assert hasattr(gpio_interface, "GPIOInterface")
    assert gpio_interface.PIN_FORWARD == cfg.pin_forward
    assert gpio_interface.PIN_SERVO == cfg.pin_servo
    assert gpio_interface.SERVO_MIN_US == 500 and gpio_interface.SERVO_MAX_US == 2500
    assert gpio_interface.IS_WINDOWS is False
    assert hasattr(legacy_logger, "logger") and callable(legacy_logger.setup_logger)
    assert hasattr(legacy_lf, "RobustLineFollower")


def test_legacy_interface_actually_works():
    from subedar_vision.legacy import install_legacy_aliases

    install_legacy_aliases(force=True)
    from gpio_interface import GPIOInterface
    from subedar_vision.gpio.mock import MockGPIO

    gpio = GPIOInterface(backend=MockGPIO()).setup()
    gpio.send_command("F")
    assert gpio.last_command == "F"
    gpio.cleanup()


def test_bridge_module_forces_aliases():
    import subedar_vision_bridge  # noqa: F401
    import gpio_interface
    import camera_module

    assert gpio_interface.GPIOInterface is not None
    assert camera_module.MonocularCamera is not None
