import sys
import types
import time

import numpy as np
import pytest

from subedar_vision import platform_info as pi_mod
from subedar_vision.camera import (
    GStreamerGrabber,
    MonocularCamera,
    OpenCVGrabber,
    Picamera2Grabber,
    SyntheticGrabber,
    build_gstreamer_pipeline,
    camera_backend_candidates,
    create_frame_source,
    normalize_camera_backend,
)
from subedar_vision.camera.grabbers import (
    FrameGrabber,
    build_grabber_candidates,
    cv2_has_gstreamer,
)
from subedar_vision.config import CameraConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_test_frame(width=64, height=48):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :, 1] = 128
    return frame


class ScriptedGrabber(FrameGrabber):
    """Test grabber returning a fixed sequence of frames."""

    name = "scripted"

    def __init__(self, frames=None, fail_open=False):
        super().__init__(CameraConfig())
        self.frames = list(frames) if frames is not None else [make_test_frame() for _ in range(3)]
        self.fail_open = fail_open
        self.opened = 0
        self.closed = 0
        self.index = 0
        self._open_state = False

    def open(self):
        self.opened += 1
        if self.fail_open:
            raise RuntimeError("boom")
        self._open_state = True

    def read(self):
        if not self._open_state:
            return False, None
        if not self.frames:
            return False, None
        frame = self.frames[min(self.index, len(self.frames) - 1)]
        self.index += 1
        return True, frame.copy()

    def close(self):
        self.closed += 1
        self._open_state = False


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------
def test_normalize_camera_backend():
    assert normalize_camera_backend("auto") == "auto"
    assert normalize_camera_backend("cv2") == "opencv"
    assert normalize_camera_backend("webcam") == "opencv"
    assert normalize_camera_backend("GST") == "gstreamer"
    assert normalize_camera_backend("libcamera") == "picamera2"
    assert normalize_camera_backend("demo") == "synthetic"
    with pytest.raises(ValueError):
        normalize_camera_backend("toaster")


def test_candidates_on_windows_use_opencv(monkeypatch):
    monkeypatch.setattr(pi_mod, "_read_pi_model", lambda: None)
    monkeypatch.setattr(pi_mod.platform, "system", lambda: "Windows")
    monkeypatch.setattr(pi_mod.os, "name", "nt")
    pi_mod.get_platform_info.cache_clear()
    assert camera_backend_candidates(CameraConfig()) == ["opencv"]
    assert camera_backend_candidates(CameraConfig(source="video.mp4")) == ["opencv"]


def test_candidates_on_raspberry_pi_try_picamera2_first(monkeypatch):
    monkeypatch.setattr(pi_mod, "_read_pi_model", lambda: "Raspberry Pi 5 Model B Rev 1.0")
    pi_mod.get_platform_info.cache_clear()
    assert camera_backend_candidates(CameraConfig(source=0)) == [
        "picamera2",
        "gstreamer",
        "opencv",
    ]


def test_candidates_on_pi_with_string_source_use_opencv(monkeypatch):
    monkeypatch.setattr(pi_mod, "_read_pi_model", lambda: "Raspberry Pi 4 Model B Rev 1.4")
    pi_mod.get_platform_info.cache_clear()
    assert camera_backend_candidates(CameraConfig(source="/home/pi/line.mp4")) == ["opencv"]


def test_pipeline_string_as_source_selects_gstreamer(monkeypatch):
    pipeline = "libcamerasrc ! appsink"
    assert camera_backend_candidates(CameraConfig(source=pipeline)) == ["gstreamer"]


def test_explicit_camera_backend_and_env(monkeypatch):
    assert camera_backend_candidates(CameraConfig(backend="opencv")) == ["opencv"]
    monkeypatch.setenv("SUBEDAR_CAMERA_BACKEND", "synthetic")
    assert camera_backend_candidates(CameraConfig()) == ["synthetic"]


def test_build_gstreamer_pipeline_formats_config():
    cfg = CameraConfig(width=320, height=240, fps=15)
    pipeline = build_gstreamer_pipeline(cfg)
    assert "width=320,height=240,framerate=15/1" in pipeline
    assert "libcamerasrc" in pipeline and "appsink" in pipeline
    custom = CameraConfig(gstreamer_pipeline="videotestsrc ! appsink")
    assert build_gstreamer_pipeline(custom) == "videotestsrc ! appsink"


# ---------------------------------------------------------------------------
# MonocularCamera with injected grabber
# ---------------------------------------------------------------------------
def test_monocular_camera_reads_latest_frame_in_thread():
    frames = []
    for i in range(5):
        f = make_test_frame()
        f[:, :, 0] = i * 10
        frames.append(f)
    grabber = ScriptedGrabber(frames)
    cam = MonocularCamera(grabber=grabber)
    assert cam.backend_name == "scripted"
    cam.start()
    try:
        ok, frame = cam.read()
        assert ok and frame.shape == (48, 64, 3)
        # read() returns a copy: mutating it must not corrupt the source
        frame[:] = 255
        ok2, frame2 = cam.read()
        assert ok2 and frame2.shape == frame.shape
    finally:
        cam.stop()
    assert grabber.closed >= 1
    ok3, none_frame = cam.read()
    assert (ok3, none_frame) == (False, None)
    # start after stop re-opens the same grabber
    cam.start()
    cam.stop()


def test_monocular_camera_raises_when_initial_frame_missing():
    grabber = ScriptedGrabber(frames=[], fail_open=False)
    cam = MonocularCamera(grabber=grabber)
    with pytest.raises(RuntimeError, match="initial frame"):
        cam.start()


def test_monocular_camera_handles_open_failure():
    grabber = ScriptedGrabber(fail_open=True)
    cam = MonocularCamera(grabber=grabber)
    with pytest.raises(RuntimeError):
        cam.start()


def test_monocular_camera_falls_back_across_candidates(monkeypatch):
    from subedar_vision.camera import monocular as mono_mod

    failing = ScriptedGrabber(fail_open=True)
    working = ScriptedGrabber()

    monkeypatch.setattr(
        mono_mod, "build_grabber_candidates", lambda cfg: [failing, working]
    )
    cam = MonocularCamera(CameraConfig())
    cam.start()
    try:
        ok, frame = cam.read()
        assert ok and frame is not None
        assert cam.backend_name == "scripted"
    finally:
        cam.stop()
    assert failing.closed >= 1  # failed candidate was cleanly closed


def test_monocular_camera_all_candidates_fail_with_help(monkeypatch):
    from subedar_vision.camera import monocular as mono_mod

    monkeypatch.setattr(
        mono_mod, "build_grabber_candidates", lambda cfg: [ScriptedGrabber(fail_open=True)]
    )
    cam = MonocularCamera(CameraConfig())
    with pytest.raises(RuntimeError) as excinfo:
        cam.start()
    assert "demo" in str(excinfo.value)


def test_monocular_camera_start_is_idempotent():
    grabber = ScriptedGrabber()
    cam = MonocularCamera(grabber=grabber)
    cam.start()
    try:
        cam.start()
        assert grabber.opened == 1
    finally:
        cam.stop()


def test_create_frame_source_returns_monocular_camera():
    cam = create_frame_source(CameraConfig(backend="synthetic"))
    assert isinstance(cam, MonocularCamera)


# ---------------------------------------------------------------------------
# Synthetic grabber (no camera needed)
# ---------------------------------------------------------------------------
def test_synthetic_grabber_produces_frames():
    cfg = CameraConfig(width=160, height=120, fps=50)
    g = SyntheticGrabber(cfg)
    g.open()
    ok, frame = g.read()
    assert ok and frame.shape == (120, 160, 3)
    ok2, frame2 = g.read()
    assert ok2 and not np.array_equal(frame, frame2)  # line moves over time
    g.close()
    assert g.read() == (False, None)


# ---------------------------------------------------------------------------
# OpenCV / GStreamer / Picamera2 grabbers with fake modules
# ---------------------------------------------------------------------------
class FakeCapture:
    def __init__(self, frames, opened=True):
        self.frames = frames
        self.opened = opened
        self.released = False
        self.props = {}

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


def _install_fake_cv2(monkeypatch, capture_factory, build_info="GStreamer: NO"):
    fake = types.ModuleType("cv2")
    fake.CAP_PROP_FRAME_WIDTH = 3
    fake.CAP_PROP_FRAME_HEIGHT = 4
    fake.CAP_PROP_BUFFERSIZE = 38
    fake.CAP_GSTREAMER = 1800
    fake.COLOR_GRAY2BGR = 8
    fake.cvtColor = lambda frame, code: np.repeat(frame[:, :, None], 3, axis=2)
    fake.getBuildInformation = lambda: build_info
    fake.VideoCapture = capture_factory
    monkeypatch.setitem(sys.modules, "cv2", fake)
    return fake


def test_opencv_grabber_open_read_close(monkeypatch):
    frame = make_test_frame()
    created = {}

    def factory(source):
        cap = FakeCapture([frame.copy()])
        created["cap"] = cap
        created["source"] = source
        return cap

    _install_fake_cv2(monkeypatch, factory)
    cfg = CameraConfig(source=1, width=320, height=240)
    g = OpenCVGrabber(cfg)
    g.open()
    assert created["source"] == 1
    assert created["cap"].props[3] == 320.0
    assert created["cap"].props[4] == 240.0
    ok, out = g.read()
    assert ok and out.shape == frame.shape
    ok2, out2 = g.read()  # frames exhausted
    assert (ok2, out2) == (False, None)
    g.close()
    assert created["cap"].released
    g.close()  # idempotent
    assert g.read() == (False, None)


def test_opencv_grabber_open_failure(monkeypatch):
    _install_fake_cv2(monkeypatch, lambda source: FakeCapture([], opened=False))
    g = OpenCVGrabber(CameraConfig(source="missing.mp4"))
    with pytest.raises(RuntimeError, match="missing.mp4"):
        g.open()


def test_gstreamer_grabber_without_gstreamer_support(monkeypatch):
    _install_fake_cv2(monkeypatch, lambda *a, **k: FakeCapture([]), build_info="GStreamer: NO")
    cv2_has_gstreamer.cache_clear()
    g = GStreamerGrabber(CameraConfig())
    with pytest.raises(RuntimeError, match="GStreamer"):
        g.open()
    cv2_has_gstreamer.cache_clear()


def test_gstreamer_grabber_with_support(monkeypatch):
    frame = make_test_frame()
    seen = {}

    def factory(pipeline, backend):
        seen["pipeline"] = pipeline
        seen["backend"] = backend
        return FakeCapture([frame.copy()])

    _install_fake_cv2(monkeypatch, factory, build_info="  GStreamer:                   YES (4.22.0)")
    cv2_has_gstreamer.cache_clear()
    cfg = CameraConfig(width=640, height=480, fps=30)
    g = GStreamerGrabber(cfg)
    g.open()
    assert seen["backend"] == 1800
    assert "libcamerasrc" in seen["pipeline"]
    assert "width=640,height=480,framerate=30/1" in seen["pipeline"]
    ok, out = g.read()
    assert ok and out.shape == frame.shape
    g.close()
    cv2_has_gstreamer.cache_clear()


def test_cv2_has_gstreamer_false_without_cv2(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    cv2_has_gstreamer.cache_clear()
    assert cv2_has_gstreamer() is False


class FakePicamArray:
    def __init__(self, array):
        self.array = array
        self.started = False
        self.stopped = False
        self.closed = False
        self.config = None


def _fake_picamera2_module(array_factory):
    mod = types.ModuleType("picamera2")
    instances = []

    class Picamera2:
        def __init__(self):
            self.frames = array_factory()
            self.stopped = False
            self.closed = False
            self.config_used = None
            instances.append(self)

        def create_video_configuration(self, main=None, buffer_count=6):
            return {"main": main, "buffer_count": buffer_count}

        def configure(self, config):
            self.config_used = config

        def start(self):
            pass

        def capture_array(self):
            return self.frames.pop(0)

        def stop(self):
            self.stopped = True

        def close(self):
            self.closed = True

    mod.Picamera2 = Picamera2
    mod.instances = instances
    return mod


def test_picamera2_grabber_rgb888_and_4channel_strip(monkeypatch):
    bgr = make_test_frame(64, 48)
    bgra = np.dstack([bgr, np.full((48, 64), 255, np.uint8)])
    mod = _fake_picamera2_module(lambda: [bgr.copy(), bgra.copy()])
    monkeypatch.setitem(sys.modules, "picamera2", mod)

    cfg = CameraConfig(width=641, height=481)  # odd values are rounded down to even
    g = Picamera2Grabber(cfg)
    g.open()
    picam = mod.instances[0]
    main = picam.config_used["main"]
    assert main["format"] == "RGB888"
    assert main["size"] == (640, 480)

    ok, out = g.read()
    assert ok and out.shape == (48, 64, 3)
    ok2, out2 = g.read()
    assert ok2 and out2.shape == (48, 64, 3)  # alpha channel stripped
    g.close()
    assert picam.stopped and picam.closed
    g.close()  # idempotent


def test_picamera2_grabber_without_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "picamera2", None)
    g = Picamera2Grabber(CameraConfig())
    with pytest.raises(RuntimeError, match="picamera2"):
        g.open()


def test_build_grabber_candidates_instantiates_requested_backend(monkeypatch):
    monkeypatch.setattr(pi_mod, "_read_pi_model", lambda: None)
    pi_mod.get_platform_info.cache_clear()
    cands = build_grabber_candidates(CameraConfig(backend="synthetic"))
    assert len(cands) == 1 and isinstance(cands[0], SyntheticGrabber)


def test_monocular_camera_with_synthetic_grabber_end_to_end():
    cfg = CameraConfig(width=160, height=120, fps=50)
    cam = MonocularCamera(cfg, grabber=SyntheticGrabber(cfg))
    cam.start()
    try:
        time.sleep(0.05)
        ok, frame = cam.read()
        assert ok and frame.shape == (120, 160, 3)
        first_id = cam.frame_id
        time.sleep(0.05)
        assert cam.frame_id > first_id
    finally:
        cam.stop()
