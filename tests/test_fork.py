"""Tests for fork detection and branch selection (vision/fork.py)."""
import cv2
import numpy as np
import pytest

from subedar_vision import (
    AppConfig,
    ForkBranch,
    ForkConfig,
    ForkDetector,
    ForkResult,
    LineFollowerConfig,
    MARKER_COLOR_PRESETS,
    RobotApp,
    generate_fork_frame,
    generate_synthetic_frame,
    normalize_side,
)
from subedar_vision.cli import build_parser, config_from_args
from subedar_vision.gpio import GPIOInterface, MockGPIO
from subedar_vision.vision.fork import FORK_STATE_ACTIVE, FORK_STATE_CONFIRMING, FORK_STATE_IDLE
from subedar_vision.vision.preprocessing import LinePreprocessor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def fork_mask(width=320, height=240, top_left_x=None, top_right_x=None):
    """A Y-fork mask: a single stem at the bottom splitting into two branches."""
    m = np.zeros((height, width), np.uint8)
    cx = width // 2
    junction_y = int(height * 0.62)
    lx = int(width * 0.05) if top_left_x is None else top_left_x
    rx = int(width * 0.95) if top_right_x is None else top_right_x
    cv2.rectangle(m, (cx - 12, junction_y), (cx + 12, height - 1), 255, -1)
    cv2.line(m, (cx, junction_y), (lx, 0), 255, thickness=24)
    cv2.line(m, (cx, junction_y), (rx, 0), 255, thickness=24)
    return m


def straight_mask(width=320, height=240, x=None):
    m = np.zeros((height, width), np.uint8)
    cx = width // 2 if x is None else x
    cv2.rectangle(m, (cx - 14, 0), (cx + 14, height - 1), 255, -1)
    return m


def aruco_frame(marker_id, width=320, height=240, base=None):
    """Frame with an ArUco marker pasted in the top-middle (between the branches)."""
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    tag = aruco.generateImageMarker(dictionary, marker_id, 60)
    frame = base if base is not None else generate_fork_frame(0.0, width, height, marker=None)
    y1 = int(height * 0.16)
    x1 = width // 2 - 30
    frame[y1:y1 + 60, x1:x1 + 60] = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
    return frame


# ---------------------------------------------------------------------------
# normalize_side / presets
# ---------------------------------------------------------------------------
def test_normalize_side_accepts_aliases_and_rejects_junk():
    assert normalize_side("left") == "left"
    assert normalize_side(" L ") == "left"
    assert normalize_side("RIGHT") == "right"
    assert normalize_side("r") == "right"
    assert normalize_side("up") is None
    assert normalize_side(None) is None


def test_marker_color_presets_are_valid_hsv_ranges():
    assert {"green", "red", "blue", "yellow"} <= set(MARKER_COLOR_PRESETS)
    for name, (lo, hi) in MARKER_COLOR_PRESETS.items():
        assert len(lo) == 3 and len(hi) == 3, name
        if not (lo[0] > hi[0]):  # non-wrapping ranges must be ordered
            assert lo[0] <= hi[0] and lo[1] <= hi[1] and lo[2] <= hi[2], name


# ---------------------------------------------------------------------------
# Geometry on raw masks
# ---------------------------------------------------------------------------
def test_fork_mask_is_detected_as_left_and_right_branches():
    det = ForkDetector(ForkConfig(confirm_frames=1))
    result = det.process(fork_mask())
    assert result.detected is True
    assert result.state == FORK_STATE_ACTIVE
    assert result.evidence is True and result.evidence_slices >= 2
    sides = {b.side for b in result.branches}
    assert sides == {"left", "right"}
    left = next(b for b in result.branches if b.side == "left")
    right = next(b for b in result.branches if b.side == "right")
    assert left.centroid[0] < 320 / 4 < 320 * 3 / 4 < right.centroid[0]
    assert isinstance(left, ForkBranch)


def test_straight_line_is_not_a_fork():
    det = ForkDetector(ForkConfig())
    for _ in range(10):
        result = det.process(straight_mask())
        assert result.evidence is False and result.detected is False
    assert det.fork_count == 0 and det.state == FORK_STATE_IDLE


def test_empty_mask_is_not_a_fork():
    det = ForkDetector(ForkConfig())
    result = det.process(np.zeros((240, 320), np.uint8))
    assert result.detected is False and result.decision is None and result.state == FORK_STATE_IDLE
    assert det.process(np.zeros((0, 0), np.uint8)).detected is False


def test_two_parallel_lines_without_a_stem_are_rejected():
    det = ForkDetector(ForkConfig(confirm_frames=1))
    m = np.zeros((240, 320), np.uint8)
    cv2.rectangle(m, (40, 0), (64, 239), 255, -1)
    cv2.rectangle(m, (256, 0), (280, 239), 255, -1)
    for _ in range(5):
        result = det.process(m)
    assert result.detected is False
    assert result.evidence is False


def test_converging_border_lines_are_rejected_by_divergence_check():
    width, height = 320, 240
    m = np.zeros((height, width), np.uint8)
    band_h = int(height * 0.65)
    for y in range(band_h):
        t = y / float(band_h - 1)           # narrow at the top -> wide at the bottom
        xl = int(162 - 89 * t)
        xr = int(210 + 89 * t)
        m[y, xl:xl + 12] = 255
        m[y, xr:xr + 12] = 255
    m[band_h:, 150:170] = 255
    det = ForkDetector(ForkConfig(confirm_frames=1))
    result = det.process(m)
    assert result.evidence_slices >= 2   # geometry sees two lines...
    assert result.evidence is False       # ...but they converge, so no fork
    assert result.detected is False


def test_divergence_check_can_be_disabled():
    width, height = 320, 240
    m = np.zeros((height, width), np.uint8)
    band_h = int(height * 0.65)
    for y in range(band_h):
        t = y / float(band_h - 1)
        xl = int(162 - 89 * t)   # top: 162 (sep 60), bottom: 73 (sep 190)
        xr = int(210 + 89 * t)
        m[y, xl:xl + 12] = 255
        m[y, xr:xr + 12] = 255
    m[band_h:, 150:170] = 255
    det = ForkDetector(ForkConfig(confirm_frames=1, require_divergence=False))
    assert det.process(m).evidence is True


def test_blobs_hugging_the_side_edges_are_ignored():
    det = ForkDetector(ForkConfig(confirm_frames=1))
    m = np.zeros((240, 320), np.uint8)
    m[:, 0:4] = 255
    m[:, 316:320] = 255
    cv2.rectangle(m, (150, 0), (170, 239), 255, -1)
    for _ in range(5):
        result = det.process(m)
    assert result.evidence is False and result.detected is False


def test_three_blobs_pick_the_two_heaviest_separated_branches():
    det = ForkDetector(ForkConfig(confirm_frames=1))
    m = fork_mask()
    # A tiny speck between the branches must not confuse the pair choice.
    cv2.circle(m, (160, 40), 2, 255, -1)
    result = det.process(m)
    assert result.detected
    left = next(b for b in result.branches if b.side == "left")
    right = next(b for b in result.branches if b.side == "right")
    assert left.centroid[0] < 100 and right.centroid[0] > 220


# ---------------------------------------------------------------------------
# Debounce / latching
# ---------------------------------------------------------------------------
def test_fork_needs_consecutive_confirm_frames_before_latching():
    det = ForkDetector(ForkConfig(confirm_frames=3))
    mask = fork_mask()
    r1 = det.process(mask)
    r2 = det.process(mask)
    assert r1.state == FORK_STATE_CONFIRMING and r1.detected is False
    assert r2.state == FORK_STATE_CONFIRMING and r2.detected is False
    assert det.fork_count == 0
    r3 = det.process(mask)
    assert r3.state == FORK_STATE_ACTIVE and r3.detected is True
    assert det.fork_count == 1


def test_single_glitch_frame_does_not_latch_a_fork():
    det = ForkDetector(ForkConfig(confirm_frames=3))
    mask = fork_mask()
    line = straight_mask()
    det.process(mask); det.process(mask)
    det.process(line)                     # evidence interrupted -> counter reset
    det.process(mask); det.process(mask)
    assert det.active is False and det.fork_count == 0


def test_fork_latch_survives_short_evidence_dropout_then_releases():
    det = ForkDetector(ForkConfig(confirm_frames=1, clear_frames=3, default_side="left",
                                  aruco_enabled=False, color_marker_enabled=False))
    mask = fork_mask()
    line = straight_mask()
    det.process(mask)
    assert det.active and det.decision == "left"
    # Two frames without evidence: still latched (decision held).
    for _ in range(2):
        r = det.process(line)
        assert r.detected is True and r.decision == "left"
        assert r.steering_override is not None
    # Third empty frame releases the latch.
    r = det.process(line)
    assert r.detected is False and r.decision is None and r.steering_override is None
    # A new fork zone is counted as fork #2.
    for _ in range(1):
        det.process(mask)
    assert det.fork_count == 2


def test_decision_is_latched_and_not_chattered_by_changing_evidence():
    det = ForkDetector(ForkConfig(confirm_frames=1, marker_wait_frames=0))
    mask = fork_mask()
    det.process(mask)  # latches, default left
    assert det.decision == "left"
    # Even with the branches swapped, the latched decision does not change.
    swapped = fork_mask(top_left_x=140, top_right_x=180)
    r = det.process(swapped)
    assert det.decision == "left" and r.decision == "left"
    r2 = det.process(swapped)
    assert r2.decision == "left"


# ---------------------------------------------------------------------------
# Branch selection: route, selector, default
# ---------------------------------------------------------------------------
def test_route_selects_planned_side_per_fork_zone():
    det = ForkDetector(ForkConfig(confirm_frames=1, clear_frames=1,
                                  route=("right", "left")))
    mask = fork_mask()
    line = straight_mask()
    r1 = det.process(mask)
    assert r1.decision == "right" and r1.decision_source == "route"
    det.process(line)  # release fork #1
    assert det.active is False
    r2 = det.process(mask)
    assert r2.decision == "left" and r2.decision_source == "route"
    assert det.fork_count == 2


def test_route_entries_are_normalized():
    det = ForkDetector(ForkConfig(confirm_frames=1, route=(" R ",)))
    assert det.process(fork_mask()).decision == "right"


def test_selector_callback_can_override_markers():
    calls = []

    def selector(frame, result):
        calls.append(result.fork_count)
        return "right"

    det = ForkDetector(ForkConfig(confirm_frames=1, selector=selector, default_side="left"))
    r = det.process(fork_mask(), frame=np.zeros((240, 320, 3), np.uint8))
    assert r.decision == "right" and r.decision_source == "selector"
    assert calls == [1]


def test_selector_callback_exception_falls_back_to_default():
    def broken(frame, result):
        raise RuntimeError("boom")

    det = ForkDetector(ForkConfig(confirm_frames=1, selector=broken, marker_wait_frames=0))
    r = det.process(fork_mask(), frame=np.zeros((240, 320, 3), np.uint8))
    assert r.decision == "left" and r.decision_source == "default"


def test_default_side_waits_marker_wait_frames_with_a_frame():
    det = ForkDetector(ForkConfig(confirm_frames=1, default_side="right",
                                  marker_wait_frames=3, aruco_enabled=False))
    mask = fork_mask()
    frame = np.zeros((240, 320, 3), np.uint8)  # no marker anywhere
    r0 = det.process(mask, frame=frame)      # latch frame: active_frames = 0
    r1 = det.process(mask, frame=frame)      # active_frames = 1
    r2 = det.process(mask, frame=frame)      # active_frames = 2
    assert r0.decision is None and r1.decision is None and r2.decision is None
    assert r0.steering_override is None
    r3 = det.process(mask, frame=frame)      # active_frames = 3 >= marker_wait_frames
    assert r3.decision == "right" and r3.decision_source == "default"
    assert r3.steering_override is not None and r3.steering_override > 0


# ---------------------------------------------------------------------------
# Branch selection: colour markers
# ---------------------------------------------------------------------------
def test_color_marker_on_left_picks_left_branch():
    frame = generate_fork_frame(0.0, 320, 240, marker="left")
    det = ForkDetector(ForkConfig(confirm_frames=1))
    mask = fork_mask()
    for _ in range(3):
        r = det.process(mask, frame=frame)
    assert r.decision == "left" and r.decision_source == "marker"


def test_color_marker_on_right_picks_right_branch():
    frame = generate_fork_frame(0.0, 320, 240, marker="right")
    det = ForkDetector(ForkConfig(confirm_frames=1))
    mask = fork_mask()
    for _ in range(3):
        r = det.process(mask, frame=frame)
    assert r.decision == "right" and r.decision_source == "marker"
    assert r.steering_override is not None and r.steering_override > 0


def test_color_marker_over_the_line_does_not_hide_the_fork():
    """A marker printed on the tape must not break fork detection."""
    frame = generate_fork_frame(0.0, 320, 240, marker="left")
    prep = LinePreprocessor(LineFollowerConfig())
    mask = prep.create_mask(frame)
    det = ForkDetector(ForkConfig(confirm_frames=1))
    for _ in range(3):
        r = det.process(mask, frame=frame)
    assert r.detected is True and r.decision == "left"


def test_red_marker_preset_with_hue_wraparound():
    frame = np.full((240, 320, 3), 210, dtype=np.uint8)
    cv2.circle(frame, (56, 50), 12, (0, 0, 230), -1)  # pure red in BGR, left side
    cfg = ForkConfig(confirm_frames=1)
    cfg.marker_hsv_lower, cfg.marker_hsv_upper = MARKER_COLOR_PRESETS["red"]
    assert len(cfg.marker_hsv_ranges()) == 2  # red wraps around hue 0/179
    det = ForkDetector(cfg)
    for _ in range(3):
        r = det.process(fork_mask(), frame=frame)
    assert r.decision == "left" and r.decision_source == "marker"


def test_color_marker_far_from_both_branches_is_ignored():
    frame = np.full((240, 320, 3), 210, dtype=np.uint8)
    cv2.circle(frame, (4, 4), 10, (0, 220, 0), -1)  # green in the extreme corner
    det = ForkDetector(ForkConfig(confirm_frames=1, marker_wait_frames=0))
    mask = fork_mask()
    r = None
    for _ in range(3):
        r = det.process(mask, frame=frame)
    assert r.decision_source == "default"


# ---------------------------------------------------------------------------
# Branch selection: ArUco / AprilTag markers
# ---------------------------------------------------------------------------
def test_aruco_marker_id_selects_mapped_branch():
    frame = aruco_frame(1)  # id 1 -> "right" in the default map
    prep = LinePreprocessor(LineFollowerConfig())
    mask = prep.create_mask(frame)
    det = ForkDetector(ForkConfig(confirm_frames=1))
    for _ in range(3):
        r = det.process(mask, frame=frame)
    assert r.detected is True
    assert r.decision == "right" and r.decision_source == "aruco"


def test_aruco_marker_id_zero_selects_left_and_can_be_remapped():
    frame = aruco_frame(0)  # id 0 -> "left" by default
    prep = LinePreprocessor(LineFollowerConfig())
    mask = prep.create_mask(frame)
    det = ForkDetector(ForkConfig(confirm_frames=1, aruco_side_map={0: "right"}))
    for _ in range(3):
        r = det.process(mask, frame=frame)
    assert r.decision == "right" and r.decision_source == "aruco"


def test_aruco_can_be_disabled():
    frame = aruco_frame(1)
    prep = LinePreprocessor(LineFollowerConfig())
    mask = prep.create_mask(frame)
    det = ForkDetector(ForkConfig(confirm_frames=1, aruco_enabled=False,
                                  color_marker_enabled=False, marker_wait_frames=0,
                                  default_side="left"))
    for _ in range(3):
        r = det.process(mask, frame=frame)
    assert r.decision == "left" and r.decision_source == "default"


def test_unknown_aruco_id_is_ignored():
    frame = aruco_frame(7)  # not in the default {0: left, 1: right} map
    prep = LinePreprocessor(LineFollowerConfig())
    mask = prep.create_mask(frame)
    det = ForkDetector(ForkConfig(confirm_frames=1, color_marker_enabled=False,
                                  marker_wait_frames=0, default_side="left"))
    for _ in range(3):
        r = det.process(mask, frame=frame)
    assert r.decision == "left" and r.decision_source == "default"


# ---------------------------------------------------------------------------
# Steering override
# ---------------------------------------------------------------------------
def test_steering_override_points_to_the_chosen_branch():
    cfg = ForkConfig(confirm_frames=1, aruco_enabled=False, color_marker_enabled=False,
                     route=("left", "right"))
    left_det = ForkDetector(cfg)
    r_left = left_det.process(fork_mask())
    assert r_left.decision == "left"
    assert r_left.steering_override == pytest.approx(-1.0)  # branch far left -> clamp

    right_det = ForkDetector(
        ForkConfig(confirm_frames=1, aruco_enabled=False, color_marker_enabled=False,
                   route=("right",))
    )
    r_right = right_det.process(fork_mask())
    assert r_right.decision == "right"
    assert r_right.steering_override == pytest.approx(1.0)


def test_steering_override_is_signed_to_the_branch_side():
    det = ForkDetector(ForkConfig(confirm_frames=1, route=("left",)))
    r = det.process(fork_mask())
    assert r.steering_override is not None and r.steering_override < 0
    det2 = ForkDetector(ForkConfig(confirm_frames=1, route=("right",)))
    r2 = det2.process(fork_mask())
    assert r2.steering_override is not None and r2.steering_override > 0


def test_steering_override_is_none_before_decision_when_waiting_for_marker():
    det = ForkDetector(ForkConfig(confirm_frames=1, marker_wait_frames=5,
                                  aruco_enabled=False))
    frame = np.zeros((240, 320, 3), np.uint8)
    r = det.process(fork_mask(), frame=frame)
    assert r.detected is True and r.decision is None and r.steering_override is None


# ---------------------------------------------------------------------------
# Preprocessing integration + synthetic fork frames
# ---------------------------------------------------------------------------
def test_generate_fork_frame_is_a_detectable_fork_through_the_preprocessor():
    frame = generate_fork_frame(0.0, 640, 480, marker="left")
    assert frame.shape == (480, 640, 3)
    det = ForkDetector(ForkConfig(confirm_frames=1), LineFollowerConfig())
    r = None
    for _ in range(3):
        r, _ = det.process_frame(frame, draw_debug=False)
    assert r.detected is True
    assert r.decision == "left" and r.decision_source == "marker"
    assert r.steering_override is not None and r.steering_override < 0


def test_process_frame_with_debug_returns_annotated_copy():
    frame = generate_fork_frame(0.0, 320, 240, marker="right")
    det = ForkDetector(ForkConfig(confirm_frames=1), LineFollowerConfig())
    r, vis = det.process_frame(frame, draw_debug=True)
    assert vis is not None and vis.shape == frame.shape
    assert not np.array_equal(vis, frame)  # something was drawn
    assert r.detected is True


def test_plain_synthetic_line_is_not_detected_as_a_fork():
    det = ForkDetector(ForkConfig(), LineFollowerConfig())
    for i in range(4):
        frame = generate_synthetic_frame(i * 0.1, 320, 240)
        r, _ = det.process_frame(frame, draw_debug=False)
        assert r.detected is False


def test_disabled_detector_never_flags_a_fork():
    det = ForkDetector(ForkConfig(enabled=False))
    for _ in range(5):
        r = det.process(fork_mask())
        assert r.detected is False and r.state == "idle" and r.evidence is False


def test_reduced_frame_mask_annotate_uses_y_offset():
    frame = generate_fork_frame(0.0, 320, 240, marker="left")
    mask = np.zeros((120, 320), np.uint8)  # bottom half only, like the follower ROI
    det = ForkDetector(ForkConfig(confirm_frames=1))
    r = det.process(mask, frame=frame, debug_vis=frame.copy())
    assert r.y_offset == 120
    assert r.frame_height == 120


def test_detector_reset_clears_state_and_counter():
    det = ForkDetector(ForkConfig(confirm_frames=1, default_side="left"))
    det.process(fork_mask())
    assert det.active and det.fork_count == 1
    det.reset()
    assert det.active is False and det.fork_count == 0 and det.decision is None
    det.process(fork_mask())
    assert det.fork_count == 1


def test_result_dataclass_defaults():
    r = ForkResult()
    assert r.detected is False and r.state == FORK_STATE_IDLE
    assert r.decision is None and r.steering_override is None and r.branches == []


# ---------------------------------------------------------------------------
# App / CLI integration
# ---------------------------------------------------------------------------
def test_app_uses_fork_override_for_motor_command():
    cfg = AppConfig(debug=False, show_display=False)
    cfg.fork.confirm_frames = 1
    cfg.fork.route = ("left",)
    gpio = GPIOInterface(cfg.gpio, backend=MockGPIO(cfg.gpio))

    from subedar_vision.app import RobotApp as _RobotApp
    from subedar_vision.camera.base import FrameSource
    from subedar_vision.display import Display

    class FrameCam(FrameSource):
        """Repeats one frame forever (like a real camera looking at a fork)."""

        def __init__(self, frame):
            self._frame = frame

        @property
        def backend_name(self):
            return "stub"

        def start(self):
            return self

        def read(self):
            return True, self._frame

        def stop(self):
            pass

    class QuitOnSecondFrame(Display):
        """Returns -1 for the first frame, then 'q' so the loop processes 2 frames."""

        def __init__(self):
            super().__init__(enabled=False)
            self.calls = 0

        def show(self, frame, window="Robot Vision"):
            self.calls += 1
            return ord("q") if self.calls >= 2 else -1

    frame = generate_fork_frame(0.0, 320, 240, marker="right")
    app = _RobotApp(cfg, camera=FrameCam(frame), gpio=gpio, display=QuitOnSecondFrame())
    assert app.run() == 0
    assert gpio.last_command == "S"
    commands = [log for log in gpio.backend.command_log if log[0] == "write"]
    # route=("left",) wins over the right-hand marker -> the LEFT motor pin was raised
    assert any(entry[1] == cfg.gpio.pin_left and entry[2] == 1 for entry in commands)
    assert not any(entry[1] == cfg.gpio.pin_right and entry[2] == 1 for entry in commands)


def test_app_fork_detector_is_optional_and_injectable():
    cfg = AppConfig(debug=False, show_display=False)
    app = RobotApp(cfg)
    assert app.create_fork_detector() is not None

    disabled = AppConfig(debug=False, show_display=False)
    disabled.fork.enabled = False
    assert RobotApp(disabled).create_fork_detector() is None

    custom = ForkDetector(ForkConfig(enabled=False))
    injected = RobotApp(cfg, fork_detector=custom)
    assert injected.create_fork_detector() is custom


def test_cli_fork_flags_map_to_config():
    args = build_parser().parse_args([
        "--no-fork", "--fork-route", "left,right", "--fork-default-side", "right",
        "--fork-marker-color", "blue", "--fork-aruco-dict", "DICT_5X5_50",
        "--fork-aruco-map", "3:left 4:right", "--demo-scene", "fork",
        "--demo-marker", "none",
    ])
    cfg = config_from_args(args)
    assert cfg.fork.enabled is False
    assert cfg.fork.route == ("left", "right")
    assert cfg.fork.default_side == "right"
    assert (cfg.fork.marker_hsv_lower, cfg.fork.marker_hsv_upper) == MARKER_COLOR_PRESETS["blue"]
    assert cfg.fork.aruco_dictionary == "DICT_5X5_50" and cfg.fork.aruco_enabled is True
    assert cfg.fork.aruco_side_map == {3: "left", 4: "right"}
    assert cfg.camera.synthetic_scene == "fork"
    assert cfg.camera.synthetic_fork_marker is None


def test_cli_aruco_dict_none_disables_aruco():
    cfg = config_from_args(build_parser().parse_args(["--fork-aruco-dict", "none"]))
    assert cfg.fork.aruco_enabled is False


def test_cli_invalid_fork_arguments_raise_value_error():
    with pytest.raises(ValueError):
        config_from_args(build_parser().parse_args(["--fork-route", "up"]))
    with pytest.raises(ValueError):
        config_from_args(build_parser().parse_args(["--fork-marker-color", "magenta"]))
    with pytest.raises(ValueError):
        config_from_args(build_parser().parse_args(["--fork-aruco-map", "0:middle"]))
    with pytest.raises(ValueError):
        config_from_args(build_parser().parse_args(["--fork-aruco-map", "left"]))


def test_cli_help_lists_fork_options():
    text = build_parser().format_help()
    for flag in ("--no-fork", "--fork-route", "--fork-default-side",
                 "--fork-marker-color", "--fork-aruco-dict", "--fork-aruco-map",
                 "--demo-scene", "--demo-marker"):
        assert flag in text


def test_app_config_has_independent_fork_config():
    a, b = AppConfig(), AppConfig()
    a.fork.default_side = "right"
    a.fork.route = ("left",)
    assert b.fork.default_side == "left" and b.fork.route == ()
