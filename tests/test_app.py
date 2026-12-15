import time

import numpy as np
import pytest

from subedar_vision.app import RobotApp
from subedar_vision.camera import SyntheticGrabber
from subedar_vision.camera.base import FrameSource
from subedar_vision.cli import build_parser, config_from_args, main as cli_main
from subedar_vision.config import AppConfig
from subedar_vision.display import Display
from subedar_vision.gpio import GPIOInterface, MockGPIO


class StubCamera(FrameSource):
    """Frame source that yields a fixed list of frames, then None."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.started = False
        self.stopped = False

    @property
    def backend_name(self):
        return "stub"

    def start(self):
        self.started = True
        return self

    def read(self):
        if not self.frames:
            return False, None
        time.sleep(0.001)
        return True, self.frames.pop(0)

    def stop(self):
        self.stopped = True


class RecordingDisplay(Display):
    def __init__(self, keys=None):
        super().__init__(enabled=False)
        self.shown = []
        self.keys = list(keys) if keys else None
        self.closed = False

    def show(self, frame, window="Robot Vision"):
        self.shown.append(window)
        if self.keys:
            return self.keys.pop(0)
        return -1

    def close(self):
        self.closed = True


def make_center_line_frames(n, width=320, height=240):
    frames = []
    for _ in range(n):
        f = np.full((height, width, 3), 215, dtype=np.uint8)
        f[:, width // 2 - 20 : width // 2 + 20] = 25
        frames.append(f)
    return frames


def test_app_with_demo_like_feed_and_mock_gpio(tmp_path):
    cfg = AppConfig(debug=False, show_display=False, run_duration_s=0.5)
    cfg.camera.width, cfg.camera.height, cfg.camera.fps = 160, 120, 60
    cfg.log_dir = str(tmp_path)
    gpio = GPIOInterface(cfg.gpio, backend=MockGPIO(cfg.gpio))
    from subedar_vision.camera import MonocularCamera

    app = RobotApp(
        cfg,
        camera=MonocularCamera(cfg.camera, grabber=SyntheticGrabber(cfg.camera)),
        gpio=gpio,
        display=RecordingDisplay(),
    )
    code = app.run()
    assert code == 0
    assert gpio.initialized is False          # cleanup was run
    assert gpio.last_command == "S"           # motors stopped on exit
    assert gpio.backend.get_pulse_us(gpio.servo_pin) == 0


def test_app_processes_frames_and_sends_commands():
    cfg = AppConfig(debug=False, show_display=False, run_duration_s=None)
    gpio = GPIOInterface(cfg.gpio, backend=MockGPIO(cfg.gpio))
    display = RecordingDisplay(keys=[ord("q")])
    cam = StubCamera(make_center_line_frames(3))
    app = RobotApp(cfg, camera=cam, gpio=gpio, display=display, follower=None)
    app._follower = None
    code = app.run()
    assert code == 0
    assert cam.started and cam.stopped
    assert gpio.last_command == "S"
    assert "Robot Vision" in display.shown


def test_app_quit_key_and_cleanup():
    cfg = AppConfig(debug=False, show_display=True, run_duration_s=None)
    cfg.show_display = True
    gpio = GPIOInterface(cfg.gpio, backend=MockGPIO(cfg.gpio))
    display = RecordingDisplay(keys=[-1, ord("q")])
    cam = StubCamera(make_center_line_frames(10))
    app = RobotApp(cfg, camera=cam, gpio=gpio, display=display)
    # show_display False disables debug drawing but display object is still shown
    assert app.run() == 0
    assert display.closed
    assert gpio.last_command == "S"


def test_app_esc_key_stops():
    cfg = AppConfig(debug=False, show_display=False, run_duration_s=None)
    gpio = GPIOInterface(cfg.gpio, backend=MockGPIO(cfg.gpio))
    display = RecordingDisplay(keys=[27])
    cam = StubCamera(make_center_line_frames(5))
    app = RobotApp(cfg, camera=cam, gpio=gpio, display=display)
    assert app.run() == 0
    assert gpio.last_command == "S"


def test_app_camera_failure_returns_error_code_and_still_cleans_gpio():
    class BrokenCamera(StubCamera):
        def start(self):
            raise RuntimeError("camera exploded")

    cfg = AppConfig(debug=False, show_display=False, run_duration_s=0.2)
    gpio = GPIOInterface(cfg.gpio, backend=MockGPIO(cfg.gpio))
    display = RecordingDisplay()
    app = RobotApp(cfg, camera=BrokenCamera([]), gpio=gpio, display=display)
    assert app.run() == 1
    assert gpio.initialized is False          # GPIO still cleaned up
    assert gpio.last_command == "S"           # safe stop command sent
    assert display.closed


def test_app_initial_servo_angle():
    cfg = AppConfig(debug=False, show_display=False, run_duration_s=0.15,
                    initial_servo_angle=165)
    cfg.camera.width, cfg.camera.height, cfg.camera.fps = 160, 120, 60
    gpio = GPIOInterface(cfg.gpio, backend=MockGPIO(cfg.gpio))
    display = RecordingDisplay()
    from subedar_vision.camera import MonocularCamera

    app = RobotApp(
        cfg,
        camera=MonocularCamera(cfg.camera, grabber=SyntheticGrabber(cfg.camera)),
        gpio=gpio,
        display=display,
    )
    assert app.run() == 0
    # servo was moved at start; cleanup then turned the pulses off
    servo_calls = [c for c in gpio.backend.command_log if c[0] == "servo"]
    assert ("servo", 18, 2333) in servo_calls or ("servo", 18, 2334) in servo_calls
    assert servo_calls[-1] == ("servo", 18, 0)


def test_app_demo_flag_uses_synthetic_camera():
    cfg = AppConfig(demo=True, debug=False, show_display=False, run_duration_s=0.1)
    app = RobotApp(cfg)
    cam = app.create_camera()
    assert cam.backend_name == "synthetic"
    cam.start()
    ok, frame = cam.read()
    assert ok and frame is not None
    cam.stop()


def test_app_custom_component_injection():
    cfg = AppConfig(debug=False, show_display=False, run_duration_s=0.05)
    custom_gpio = GPIOInterface(cfg.gpio, backend=MockGPIO(cfg.gpio))
    custom_cam = StubCamera([])
    app = RobotApp(cfg, camera=custom_cam, gpio=custom_gpio)
    assert app.create_camera() is custom_cam
    assert app.create_gpio() is custom_gpio


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_parser_defaults():
    args = build_parser().parse_args([])
    cfg = config_from_args(args)
    assert cfg.camera.source == 0
    assert cfg.camera.backend == "auto"
    assert cfg.gpio.backend == "auto"
    assert cfg.show_display is True
    assert cfg.demo is False


def test_cli_arguments_map_to_config():
    args = build_parser().parse_args([
        "--source", "2", "--camera-backend", "opencv", "--gpio-backend", "mock",
        "--width", "320", "--height", "240", "--no-display", "--show-mask",
        "--duration", "5", "--servo-angle", "90", "--no-debug",
        "--log-dir", "/tmp/logs", "--track-mode", "light_line",
    ])
    cfg = config_from_args(args)
    assert cfg.camera.source == 2
    assert cfg.camera.backend == "opencv"
    assert cfg.gpio.backend == "mock"
    assert (cfg.camera.width, cfg.camera.height) == (320, 240)
    assert cfg.show_display is False and cfg.show_mask is True
    assert cfg.run_duration_s == 5
    assert cfg.initial_servo_angle == 90
    assert cfg.debug is False
    assert cfg.log_dir == "/tmp/logs"
    assert cfg.line_follower.track_mode == "light_line"


def test_cli_string_source_is_kept_as_string():
    args = build_parser().parse_args(["--source", "video.mp4"])
    assert config_from_args(args).camera.source == "video.mp4"


def test_cli_demo_sets_synthetic_backend():
    args = build_parser().parse_args(["--demo"])
    assert config_from_args(args).camera.backend == "synthetic"


def test_cli_info_output(capsys):
    assert cli_main(["--info"]) == 0
    out = capsys.readouterr().out
    assert "Platform" in out
    assert "GPIO backends" in out
    assert "Camera backends" in out


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["--version"])
    assert excinfo.value.code == 0
    assert "subedar-vision" in capsys.readouterr().out


def test_cli_demo_run_end_to_end(tmp_path):
    code = cli_main([
        "--demo", "--no-display", "--duration", "0.4", "--no-debug",
        "--gpio-backend", "mock", "--width", "160", "--height", "120",
        "--log-dir", str(tmp_path),
    ])
    assert code == 0
