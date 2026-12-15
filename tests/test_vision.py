import math

import cv2
import numpy as np
import pytest

from subedar_vision.config import LineFollowerConfig
from subedar_vision.vision import (
    PIDController,
    RobustLineFollower,
    TrackingState,
    generate_synthetic_frame,
)
from subedar_vision.vision.preprocessing import LinePreprocessor
from subedar_vision.vision.steering import ControlOutput, SteeringController
from subedar_vision.vision.tracking import SliceTracker


def solid_frame_with_line(x_center, width=640, height=480, line_w=60, dark=True):
    """Uniform floor with a vertical line of the given centre x."""
    if dark:
        frame = np.full((height, width, 3), 215, dtype=np.uint8)
        color = (25, 25, 25)
    else:
        frame = np.full((height, width, 3), 30, dtype=np.uint8)
        color = (240, 240, 240)
    x1 = max(0, x_center - line_w // 2)
    x2 = min(width - 1, x_center + line_w // 2)
    cv2.rectangle(frame, (x1, 0), (x2, height - 1), color, -1)
    return frame


def slanted_frame(top_x, bottom_x, width=640, height=480, line_w=50):
    """Slanted line from bottom_x at the bottom to top_x at the top."""
    frame = np.full((height, width, 3), 215, dtype=np.uint8)
    for y in range(height):
        t = y / max(1, height - 1)  # 0 at top, 1 at bottom
        x = int(top_x + (bottom_x - top_x) * t)
        cv2.line(frame, (x - line_w // 2, y), (x + line_w // 2, y), (25, 25, 25), 1)
    return frame


# ---------------------------------------------------------------------------
# PID
# ---------------------------------------------------------------------------
def test_pid_proportional_and_clamping():
    pid = PIDController(kp=2.0, ki=0.0, kd=0.0)
    assert pid.update(0.1, 0.1) == pytest.approx(0.2)
    assert pid.update(10.0, 0.1) == pytest.approx(1.0)    # clamped high
    assert pid.update(-10.0, 0.1) == pytest.approx(-1.0)  # clamped low


def test_pid_integral_limits_and_freeze():
    pid = PIDController(kp=0.0, ki=1.0, kd=0.0, integral_limit=0.5)
    for _ in range(100):
        pid.update(1.0, 0.1)
    assert pid.integral == pytest.approx(0.5)
    frozen_value = pid.integral
    pid.update(1.0, 0.1, freeze_integral=True)
    assert pid.integral == pytest.approx(frozen_value)


def test_pid_derivative_and_reset():
    pid = PIDController(kp=0.0, ki=0.0, kd=1.0)
    assert pid.update(1.0, 0.5) == 0.0  # no prev error -> no derivative term
    # (error - prev) / dt = (0 - 1) / 0.5 = -2 -> clamped -1
    assert pid.update(0.0, 0.5) == pytest.approx(-1.0)
    pid.reset()
    assert pid.integral == 0.0 and pid.prev_error is None


def test_pid_ignores_zero_dt():
    pid = PIDController(kp=1.0, ki=0.0, kd=0.0)
    assert math.isfinite(pid.update(0.5, 0.0))


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------
def test_dark_line_preprocess_finds_line_mask():
    cfg = LineFollowerConfig()
    prep = LinePreprocessor(cfg)
    frame = solid_frame_with_line(320)
    mask = prep.create_mask(frame)
    assert mask.shape == frame.shape[:2]
    assert mask.dtype == np.uint8
    # centre of the frame is on the line
    assert mask[240, 320] == 255
    # far left/right is floor
    assert mask[240, 20] == 0
    assert mask[240, 620] == 0


def test_empty_floor_gives_empty_mask():
    cfg = LineFollowerConfig()
    prep = LinePreprocessor(cfg)
    floor = np.full((480, 640, 3), 200, dtype=np.uint8)
    mask = prep.create_mask(floor)
    assert mask.max() == 0


def test_light_line_mode():
    cfg = LineFollowerConfig(track_mode="light_line")
    prep = LinePreprocessor(cfg)
    frame = solid_frame_with_line(320, dark=False)
    mask = prep.create_mask(frame)
    assert mask[240, 320] == 255
    assert mask[240, 20] == 0


def test_color_hsv_mode():
    cfg = LineFollowerConfig(
        track_mode="color_hsv", color_lower=(35, 80, 80), color_upper=(85, 255, 255)
    )
    prep = LinePreprocessor(cfg)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:] = (40, 40, 40)
    cv2.rectangle(frame, (120, 0), (200, 240), (0, 255, 0), -1)  # pure green in BGR
    mask = prep.create_mask(frame)
    assert mask[120, 160] == 255
    assert mask[120, 10] == 0


def test_threshold_methods_all_return_binary_masks():
    frame = solid_frame_with_line(300)
    for method in ("normalized_otsu", "adaptive", "otsu"):
        cfg = LineFollowerConfig(thresh_method=method)
        mask = LinePreprocessor(cfg).create_mask(frame)
        assert mask.shape == frame.shape[:2]
        assert set(np.unique(mask)).issubset({0, 255})
        assert mask[240, 300] == 255


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------
def test_tracker_finds_centroids_in_all_slices():
    cfg = LineFollowerConfig()
    state = TrackingState.for_slices(cfg.num_slices)
    tracker = SliceTracker(cfg, state)
    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.rectangle(mask, (280, 0), (360, 480), 255, -1)  # vertical band, centre x=320
    centroids = tracker.extract(mask)
    assert len(centroids) == 6
    for c in centroids:
        assert c is not None
        assert c[0] == pytest.approx(320, abs=2)
    assert all(p is not None for p in state.prev_x)


def test_tracker_rejects_large_horizontal_jump():
    cfg = LineFollowerConfig()
    state = TrackingState.for_slices(cfg.num_slices)
    tracker = SliceTracker(cfg, state)
    mask_left = np.zeros((480, 640), dtype=np.uint8)
    cv2.rectangle(mask_left, (60, 0), (140, 480), 255, -1)
    tracker.extract(mask_left)

    mask_right = np.zeros((480, 640), dtype=np.uint8)
    cv2.rectangle(mask_right, (520, 0), (600, 480), 255, -1)
    centroids = tracker.extract(mask_right)
    assert all(c is None for c in centroids)  # jump > max_x_jump_ratio * width
    assert all(m == 1 for m in state.missed_frames)


def test_tracker_resets_spatial_lock_after_misses():
    cfg = LineFollowerConfig(max_missed_before_reset=3)
    state = TrackingState.for_slices(cfg.num_slices)
    tracker = SliceTracker(cfg, state)
    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.rectangle(mask, (280, 0), (360, 480), 255, -1)
    tracker.extract(mask)

    empty = np.zeros((480, 640), dtype=np.uint8)
    for _ in range(2):
        tracker.extract(empty)
    assert state.prev_x[0] is not None
    tracker.extract(empty)
    assert state.prev_x[0] is None


def test_tracker_ignores_tiny_contours():
    cfg = LineFollowerConfig()
    state = TrackingState.for_slices(cfg.num_slices)
    tracker = SliceTracker(cfg, state)
    mask = np.zeros((480, 640), dtype=np.uint8)
    mask[230:232, 318:322] = 255  # 4 px speck, below min_area_ratio
    centroids = tracker.extract(mask)
    assert all(c is None for c in centroids)


def test_tracker_handles_too_small_frames():
    cfg = LineFollowerConfig(num_slices=6)
    state = TrackingState.for_slices(cfg.num_slices)
    tracker = SliceTracker(cfg, state)
    mask = np.zeros((4, 10), dtype=np.uint8)  # slice height == 0
    assert tracker.extract(mask) == [None] * 6


def test_tracker_draws_debug_roi():
    cfg = LineFollowerConfig()
    state = TrackingState.for_slices(cfg.num_slices)
    tracker = SliceTracker(cfg, state)
    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.rectangle(mask, (280, 0), (360, 480), 255, -1)
    debug_roi = np.zeros((480, 640, 3), dtype=np.uint8)
    tracker.extract(mask, debug_roi=debug_roi)
    assert debug_roi.sum() > 0


# ---------------------------------------------------------------------------
# Steering controller
# ---------------------------------------------------------------------------
def test_steering_centre_is_zero():
    cfg = LineFollowerConfig()
    state = TrackingState.for_slices(cfg.num_slices)
    ctrl = SteeringController(cfg, state)

    centred = [(320.0, 440.0)] * 6
    out = ctrl.compute(centred, 640, 0.03)
    assert isinstance(out, ControlOutput)
    assert out.steering == pytest.approx(0.0, abs=1e-6)
    assert out.line_error_px == pytest.approx(0.0, abs=1e-6)
    assert out.lateral_error == pytest.approx(0.0, abs=1e-6)
    assert state.in_recovery is False


def test_steering_right_positive_left_negative():
    cfg = LineFollowerConfig()
    state = TrackingState.for_slices(cfg.num_slices)
    ctrl = SteeringController(cfg, state)

    right = [(420.0, 440.0)] + [(420.0, y) for y in (360, 280, 200, 120, 40)]
    out_r = ctrl.compute(right, 640, 0.03)
    assert out_r.line_error_px == pytest.approx(100.0)
    assert out_r.steering > 0  # line is to the right -> steer right

    state.reset(cfg.num_slices)
    ctrl.reset()
    left = [(220.0, 440.0)] + [(220.0, y) for y in (360, 280, 200, 120, 40)]
    out_l = ctrl.compute(left, 640, 0.03)
    assert out_l.line_error_px == pytest.approx(-100.0)
    assert out_l.steering < 0


def test_heading_error_uses_upper_rois():
    cfg = LineFollowerConfig()
    state = TrackingState.for_slices(cfg.num_slices)
    ctrl = SteeringController(cfg, state)

    # bottom centroid centred, upper centroids far to the right -> positive heading
    pts = [(320.0, 440.0)] + [(470.0, 360 - i * 70) for i in range(5)]
    out = ctrl.compute(pts, 640, 0.03)
    assert out.lateral_error == pytest.approx(0.0, abs=1e-6)
    assert out.heading_error > 0.0
    assert out.combined_error == pytest.approx(
        cfg.weight_lateral * out.lateral_error + cfg.weight_heading * out.heading_error
    )


def test_recovery_holds_last_turn_direction():
    cfg = LineFollowerConfig()
    state = TrackingState.for_slices(cfg.num_slices)
    ctrl = SteeringController(cfg, state)

    right = [(420.0, 440.0)] * 6
    out_r = ctrl.compute(right, 640, 0.03)
    assert out_r.steering > 0
    assert state.last_turn_direction == 1.0

    # line lost: bottom centroid None
    lost = [None] * 6
    out = ctrl.compute(lost, 640, 0.03)
    assert state.in_recovery is True
    assert out.steering > 0  # holds the turn
    assert out.steering >= cfg.recovery_steer_strength - 1e-6
    assert out.combined_error == 0.0

    # no previous turn direction -> steering is 0
    state.reset(cfg.num_slices)
    ctrl.reset()
    out0 = ctrl.compute(lost, 640, 0.03)
    assert out0.steering == 0.0
    assert state.in_recovery is True


# ---------------------------------------------------------------------------
# Full follower
# ---------------------------------------------------------------------------
def test_follower_process_frame_centred_line_is_neutral():
    follower = RobustLineFollower(LineFollowerConfig())
    frame = solid_frame_with_line(320)
    steering, err_px, vis, mask = follower.process_frame(frame, 0.03, draw_debug=True)
    assert abs(steering) < 0.1
    assert abs(err_px) < 5
    assert vis is not None and vis.shape == frame.shape
    assert vis is not frame  # annotated copy
    assert mask is not None and mask.shape == frame.shape[:2]


def test_follower_process_frame_without_debug():
    follower = RobustLineFollower(LineFollowerConfig())
    frame = solid_frame_with_line(320)
    steering, err_px, vis, mask = follower.process_frame(frame, 0.03, draw_debug=False)
    assert vis is None
    assert mask is not None


def test_follower_steers_towards_offset_line():
    follower = RobustLineFollower(LineFollowerConfig())
    frame = solid_frame_with_line(450)  # line to the right
    steering, err_px, _, _ = follower.process_frame(frame, 0.03, draw_debug=False)
    assert err_px == pytest.approx(130, abs=10)
    assert steering > 0.1


def test_follower_follows_slanted_line_direction():
    follower = RobustLineFollower(LineFollowerConfig())
    frame = slanted_frame(top_x=420, bottom_x=340)  # curving to the right ahead
    steering, err_px, _, _ = follower.process_frame(frame, 0.03, draw_debug=False)
    assert steering > 0.0


def test_follower_lost_line_enters_recovery():
    follower = RobustLineFollower(LineFollowerConfig())
    floor = np.full((480, 640, 3), 200, dtype=np.uint8)
    steering, err_px, _, _ = follower.process_frame(floor, 0.03, draw_debug=False)
    assert follower.state.in_recovery is True
    assert steering == 0.0
    assert err_px == 0.0


def test_follower_run_sequence_on_synthetic_frames_tracks_line():
    follower = RobustLineFollower(LineFollowerConfig())
    steering_values = []
    for i in range(20):
        frame = generate_synthetic_frame(i * 0.05)
        steering, err_px, _, _ = follower.process_frame(frame, 0.033, draw_debug=False)
        assert -1.0 <= steering <= 1.0
        steering_values.append(steering)
    # the synthetic line waves left/right -> steering should be non-trivial and bounded
    assert max(abs(s) for s in steering_values) > 0.05
    assert follower.state.in_recovery is False


def test_follower_compat_attributes_and_reset():
    follower = RobustLineFollower(LineFollowerConfig())
    assert follower.pid is follower.steering_controller.pid
    assert follower.open_kernel is not None and follower.close_kernel is not None
    assert follower.bg_kernel is not None
    frame = solid_frame_with_line(420)
    follower.process_frame(frame, 0.03, draw_debug=False)
    follower.reset()
    assert follower.pid.integral == 0.0
    assert follower.state.prev_x == [None] * 6
    assert follower.state.in_recovery is False


def test_follower_legacy_step_methods():
    follower = RobustLineFollower(LineFollowerConfig())
    frame = solid_frame_with_line(320)
    mask = follower.morphological_cleanup(follower.preprocess(frame))
    centroids = follower.extract_slice_centroids(mask)
    steering, err_px, e_lat, e_head, combined = follower.compute_control(centroids, 640, 0.03)
    assert len(centroids) == 6
    assert -1 <= steering <= 1
    assert abs(e_lat) < 0.05 and abs(e_head) < 0.05


def test_synthetic_frame_shape_and_motion():
    f1 = generate_synthetic_frame(0.0, width=320, height=240)
    f2 = generate_synthetic_frame(0.5, width=320, height=240)
    assert f1.shape == (240, 320, 3)
    assert f1.dtype == np.uint8
    assert not np.array_equal(f1, f2)
