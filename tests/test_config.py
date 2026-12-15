from subedar_vision.config import (
    AppConfig,
    CameraConfig,
    ControlConfig,
    GPIOConfig,
    LineFollowerConfig,
)


def test_camera_config_defaults():
    cfg = CameraConfig()
    assert cfg.source == 0
    assert cfg.width == 640 and cfg.height == 480
    assert cfg.backend == "auto"


def test_gpio_config_pin_defaults_match_v1():
    cfg = GPIOConfig()
    assert cfg.pin_forward == 17
    assert cfg.pin_right == 22
    assert cfg.pin_left == 23
    assert cfg.pin_stop == 27
    assert cfg.pin_servo == 18
    assert cfg.servo_min_us == 500 and cfg.servo_max_us == 2500


def test_line_follower_defaults():
    cfg = LineFollowerConfig()
    assert cfg.track_mode == "dark_line"
    assert cfg.thresh_method == "normalized_otsu"
    assert cfg.num_slices == 6
    assert cfg.kp == 0.85 and cfg.ki == 0.05 and cfg.kd == 0.12


def test_control_config_defaults():
    cfg = ControlConfig()
    assert 0 < cfg.steer_release_threshold < cfg.steer_threshold
    assert cfg.lost_timeout_s > 0


def test_app_config_creates_independent_subconfigs():
    a, b = AppConfig(), AppConfig()
    a.camera.source = 3
    assert b.camera.source == 0
    a.gpio.pin_forward = 99
    assert b.gpio.pin_forward == 17
    assert isinstance(a.line_follower, LineFollowerConfig)
