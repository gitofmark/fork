# Subedar Vision

Modular monocular vision, line-following and motor-control framework for a humanoid robot.

Runs from the **same code base** on:

| Platform | Camera | GPIO |
|---|---|---|
| **Raspberry Pi** (Pi 3/4/5, Pi Zero 2 W) | Picamera2 → GStreamer → OpenCV | `lgpio` (Pi 4 & Pi 5) → mock |
| **Windows** | OpenCV webcam / video file | mock (simulation, logged) |
| **Linux desktop / SSH / CI** | OpenCV webcam / video file | mock — **no GPIO hardware needed** |

Every backend is probed at start-up: the first working one is selected, and
anything unavailable simply falls back (camera → clear error with install
hints; GPIO → simulation mode). You can also force a backend explicitly.

---

## Install

```bash
# Windows / macOS / Linux desktop (x86_64)
pip install .

# or, for development
pip install -e ".[dev]"

# Raspberry Pi (install OpenCV, Picamera2, lgpio from the distro first)
sudo apt install -y python3-opencv python3-picamera2 python3-lgpio gstreamer1.0-libcamera
pip install . --no-deps
pip install numpy
```

The package declares its own dependencies (`numpy`, `opencv-python` on
desktop platforms) and exposes a console script `subedar-vision`
(`python -m subedar_vision` also works). On Raspberry Pi (aarch64/armv7l)
OpenCV is intentionally **not** pulled from pip because the pip wheels have no
GStreamer/libcamera support — use `sudo apt install python3-opencv`.

---

## Quick start

```bash
# 1. See what was detected (platform, OpenCV, GPIO/camera backends)
subedar-vision --info

# 2. Run the safe demo — synthetic moving line, mock GPIO, no camera needed
subedar-vision --demo --no-display --duration 5

# 3. Run with a webcam (Windows / Linux)
subedar-vision --gpio-backend mock --no-display

# 4. Fork-zone demo: synthetic Y-fork with a green marker on the left branch
subedar-vision --demo --demo-scene fork --no-display --duration 5

# 5. Fork zone with a planned route (first fork left, second fork right)
subedar-vision --fork-route left,right --fork-default-side left

# 6. On the Raspberry Pi (real camera + real motors)
subedar-vision --servo-angle 165
```

Or in Python:

```python
from subedar_vision import AppConfig
from subedar_vision.app import RobotApp

cfg = AppConfig()
cfg.gpio.backend = "auto"        # auto | mock | lgpio
cfg.camera.backend = "auto"      # auto | opencv | gstreamer | picamera2 | synthetic
cfg.line_follower.track_mode = "dark_line"

# Fork zones (enabled by default): planned route, or markers, or a default side
cfg.fork.route = ("left", "right")   # branch per fork zone, in order (optional)
cfg.fork.default_side = "left"       # used when no marker is found
cfg.fork.aruco_side_map = {0: "left", 1: "right"}  # ArUco/AprilTag id -> branch

RobotApp(cfg).run()
```

### Import it in your own script

Everything you need is importable straight from `subedar_vision`:

```python
from subedar_vision import (
    AppConfig, RobotApp,
    CameraConfig, GPIOConfig, LineFollowerConfig, ControlConfig, ForkConfig,
    MonocularCamera, create_frame_source,
    GPIOInterface, MockGPIO, create_gpio,
    RobustLineFollower, ForkDetector,
    MotorCommandMapper, PIDController,
)

# Your own loop, using the pieces you want:
cam = MonocularCamera(CameraConfig(source=0))
gpio = GPIOInterface(GPIOConfig(backend="mock"))   # real pins on a Pi via lgpio
follower = RobustLineFollower(LineFollowerConfig())
fork = ForkDetector(ForkConfig(marker_wait_frames=10), LineFollowerConfig())
mapper = MotorCommandMapper(ControlConfig())

cam.start(); gpio.setup()
try:
    while True:
        ok, frame = cam.read()
        if not ok:
            continue
        steering, err_px, vis, mask = follower.process_frame(frame, dt=0.03)
        fr = fork.process(mask, frame=frame, debug_vis=vis)   # fork zones
        if fr.steering_override is not None:
            steering = fr.steering_override
        gpio.send_command(mapper.decide(steering, follower.state.in_recovery, 0.0).command)
finally:
    gpio.cleanup(); cam.stop()
```

Or let `RobotApp` run the loop for you:

```python
from subedar_vision import AppConfig, RobotApp

cfg = AppConfig()
cfg.camera.source = 0
cfg.gpio.backend = "mock"
cfg.fork.route = ("left", "right")
RobotApp(cfg).run()
```

### Environment overrides

| Variable | Effect |
|---|---|
| `SUBEDAR_GPIO_BACKEND` | Force `mock` or `lgpio` |
| `SUBEDAR_CAMERA_BACKEND` | Force `opencv`, `gstreamer`, `picamera2` or `synthetic` |
| `SUBEDAR_GPIOCHIP` / `RPI_LGPIO_CHIP` | Pick the `/dev/gpiochipN` device (default: auto-detect by sysfs label) |
| `SUBEDAR_DEBUG` | `0` disables the debug log file |
| `SUBEDAR_LOG_DIR` | Log directory (default `logs`) |

---

## Architecture

```text
src/subedar_vision/
├── config.py            # dataclass configuration (Camera/GPIO/LineFollower/Control/App)
├── platform_info.py     # OS + Raspberry Pi model detection (Pi 5 aware)
├── debug_logger.py      # timestamped console + optional file logging
├── display.py           # cv2.imshow wrapper that tolerates headless OpenCV
├── control.py           # steering -> motor command (F/R/L/S) with hysteresis
├── app.py               # RobotApp: camera -> follower -> mapper -> GPIO loop
├── cli.py               # `subedar-vision` command line
├── camera/
│   ├── base.py          # FrameSource interface (start/read/stop)
│   ├── grabbers.py      # OpenCV / GStreamer / Picamera2 / Synthetic grabbers + selection
│   └── monocular.py     # MonocularCamera: threaded, always returns latest frame
├── gpio/
│   ├── base.py          # GPIOBackend interface + GPIOInterface (motor interlock, servo)
│   ├── mock.py          # MockGPIO: simulation for Windows/Linux/macOS
│   ├── lgpio_backend.py # lgpio: /dev/gpiochip (Pi 4 & Pi 5, any Linux SBC)
│   └── factory.py       # backend probing + automatic fallback
└── vision/
    ├── pid.py           # PID controller
    ├── state.py         # TrackingState (spatial locks, turn memory)
    ├── preprocessing.py # Step 1-2: illumination-invariant mask + morphology
    ├── tracking.py      # Step 3-4: 6-slice ROI centroids + temporal/spatial filters
    ├── steering.py      # Step 5: dual-error PID + sharp-turn recovery
    ├── hud.py           # debug overlay
    ├── synthetic.py     # synthetic line + fork scene generators
    ├── fork.py          # fork detection + branch selection (ForkDetector)
    └── line_follower.py # RobustLineFollower facade (v1-compatible API)
```

### Data flow

```text
FrameSource (camera) ──> RobustLineFollower ──> ForkDetector ──> MotorCommandMapper ──> GPIOInterface
                         │                        │              │
                         ├─ LinePreprocessor       ├─ fork confirm └─ steering / fork override
                         ├─ SliceTracker           └─ branch choice    -> F / R / L / S
                         └─ SteeringController         (marker/route)
```

---

## Module reference

### `subedar_vision.config`

`AppConfig` bundles `CameraConfig`, `GPIOConfig`, `LineFollowerConfig` and
`ControlConfig`. Every value shown below is the default.

| `CameraConfig` | | | `GPIOConfig` | |
|---|---|---|---|---|
| `source` | `0` | | `backend` | `"auto"` |
| `width` / `height` | `640` / `480` | | `pin_forward` | `17` (physical 11) |
| `fps` | `30` | | `pin_right` | `22` (physical 15) |
| `backend` | `"auto"` | | `pin_left` | `23` (physical 16) |
| `gstreamer_pipeline` | `None` (built from size/fps) | | `pin_stop` | `27` (physical 13) |
| | | | `pin_servo` | `18` (physical 12) |
| | | | `servo_min_us` / `servo_max_us` | `500` / `2500` |

`LineFollowerConfig` keeps the v1 tuning defaults: `track_mode="dark_line"`,
`thresh_method="normalized_otsu"`, `num_slices=6`, `kp=0.85`, `ki=0.05`,
`kd=0.12`, `weight_lateral=0.60`, `weight_heading=0.40`, etc.

`ForkConfig` (defaults): `enabled=True`, `route=()`, `default_side="left"`,
`aruco_dictionary="DICT_4X4_50"`, `aruco_side_map={0: "left", 1: "right"}`,
green HSV marker range, `confirm_frames=3`, `clear_frames=10`,
`marker_wait_frames=10` — see the fork section below for the rest.

`ControlConfig`: `steer_threshold=0.30` (enter L/R),
`steer_release_threshold=0.18` (return to F, hysteresis), `lost_timeout_s=2.0`
(stop after the line has been lost this long; `<= 0` disables).

### `subedar_vision.camera`

* `MonocularCamera(config=None, *, source=None, width=None, height=None, backend=None, grabber=None)`
  — threaded capture; `start()`, `read() -> (bool, frame)`, `stop()`, context manager.
  Backends: `Picamera2Grabber` (Pi, `RGB888` → OpenCV BGR), `GStreamerGrabber`
  (`libcamerasrc` pipeline, only if OpenCV has GStreamer), `OpenCVGrabber`
  (webcam/video/stream), `SyntheticGrabber` (demo feed).
* `camera_backend_candidates(config)` — the ordered backend list for this machine.
* `create_frame_source(config)` — returns a configured `MonocularCamera`.

### `subedar_vision.gpio`

* `GPIOInterface(config=None, backend=None)` — high level API:
  * `setup()`, `cleanup()`, context manager
  * `send_command('F' | 'R' | 'L' | 'S')` — case-insensitive; pulls **all**
    motor pins LOW before raising the requested pin (two pins are never HIGH
    together); repeated identical commands are a no-op
  * `set_servo_angle(deg)` — drives pin 18, clamped 0–180, pulse 500–2500 µs
    (`angle/180*2000+500`)
  * `stop_servo()`, `last_command`, `last_angle`, `pin_levels()`
* Pin functions: **pin 18 = servo** (pulse), **pins 17/22/23/27 = plain
  HIGH/LOW** (F/R/L/S).
* Backends: `MockGPIO` (records pin state; used on Windows and any Linux
  without GPIO hardware) and `LGPIOBackend` (Pi 4/Pi 5 + generic
  `/dev/gpiochip`; auto-detects `gpiochip0`/`gpiochip4` via sysfs labels
  `pinctrl-rp1`, `pinctrl-bcm2711`, `pinctrl-bcm2835`).
* `create_backend(config)` probes backends in order and falls back to mock.

> **Linux without GPIO**: on a desktop/SSH Linux box `gpio_backend_candidates`
> returns `["mock"]`; on a Pi it returns `["lgpio", "mock"]`, so if
> the hardware libraries are missing or permissions are wrong the robot keeps
> running in simulation instead of crashing.

### `subedar_vision.vision`

`RobustLineFollower(config)` — same 6-ROI algorithm and API as v1:

* `process_frame(frame, dt, draw_debug=True) -> (steering, line_error_px, debug_vis, clean_mask)`
* `preprocess(roi_bgr)`, `morphological_cleanup(mask)`,
  `extract_slice_centroids(mask, debug_roi=None)`,
  `compute_control(centroids, roi_w, dt)`, `reset()`
* `generate_synthetic_frame(t, width, height)` for tests/demo.

### `subedar_vision.vision.fork` — fork detection & branch selection

For Robofest **Fork Zones** (Task 2 "AI-based path selection"): the black path
splits into two branches and only one is correct. `ForkDetector` works on the
binary line mask produced by the follower, so it needs no extra camera stream.

```python
from subedar_vision import ForkDetector, ForkConfig, LineFollowerConfig
from subedar_vision import RobustLineFollower
from subedar_vision.vision.synthetic import generate_fork_frame

follower = RobustLineFollower(LineFollowerConfig())
fork = ForkDetector(ForkConfig(route=("left", "right")), LineFollowerConfig())

frame = generate_fork_frame(0.0, 640, 480, marker="left")   # or camera.read()
steering, err_px, vis, mask = follower.process_frame(frame, dt=0.033)
result = fork.process(mask, frame=frame, debug_vis=vis)
if result.steering_override is not None:     # negative = left, positive = right
    steering = result.steering_override
# result.detected / result.decision / result.decision_source / result.fork_count
```

Or one call per frame (it runs the preprocessor itself):

```python
result, vis = fork.process_frame(frame, draw_debug=True)
```

**How it stays robust** (all thresholds live in `ForkConfig`):

| Stage | Rule | Config |
|---|---|---|
| Scan | top 65 % of the mask is cut into 8 horizontal slices | `scan_band_ratio`, `scan_slices` |
| Evidence | a slice must hold **two** valid blobs separated by ≥ 10 % of the width; blobs hugging the side edges are ignored; ≥ 2 evidence slices | `min_evidence_slices`, `min_separation_ratio`, `min_branch_area_ratio/max_branch_area_ratio`, `edge_margin_ratio` |
| Stem | the region **below** the scan band must contain exactly one line blob (rejects two parallel lanes) | `require_stem` |
| Divergence | branch separation must **grow** towards the top of the image (rejects converging lane/arena borders) | `require_divergence`, `min_divergence_ratio` |
| Debounce | the fork is latched only after 3 consecutive evidence frames; the latch is released after 10 frames without evidence | `confirm_frames`, `clear_frames` |

**Branch selection** — once latched, the branch is locked (no chatter) in this
priority order:

1. `route` — planned side per fork, e.g. `("left", "right")` (`--fork-route left,right`)
2. `selector(frame, result) -> "left" | "right" | None` — your own callback
3. **ArUco / AprilTag** marker — `aruco_dictionary` (default `DICT_4X4_50`) and
   `aruco_side_map` (default `{0: "left", 1: "right"}`). Tags are removed from
   the mask before the geometry pass, so a printed tag cannot fake a branch.
4. **Colour marker** beside the correct branch — HSV range from
   `--fork-marker-color green|red|blue|yellow|orange|purple` or
   `marker_hsv_lower/upper`. The largest blob is matched to the nearest branch
   (2D distance); a stray blob far from both is ignored.
5. `default_side` — after waiting `marker_wait_frames` frames (default 10) for a
   marker.

While the fork is active, `result.steering_override` points at the chosen
branch (`branch_steer_gain` × normalised horizontal error, clamped to
`[-1, 1]`); `RobotApp` uses it in place of the follower steering, so the motor
mapper turns towards the branch. `fork_count` increments per fork zone, giving
`route` its per-fork progress. `reset()` clears the detector (and route progress).

`ForkResult` fields: `detected`, `state` (`"idle" | "confirming" | "active"`),
`branches` (`[ForkBranch(side, centroid, area, slices)]`), `decision`,
`decision_source` (`"route" | "selector" | "aruco" | "marker" | "default"`),
`steering_override`, `fork_count`, `evidence`, `evidence_slices`,
`frame_width/frame_height`, `y_offset`.

CLI: `--no-fork` disables it; `--fork-route`, `--fork-default-side`,
`--fork-marker-color`, `--fork-aruco-dict`, `--fork-aruco-map 0:left,1:right`,
and for demos `--demo-scene fork --demo-marker left|right|none`.

### `subedar_vision.control`

`MotorCommandMapper(config).decide(steering, line_lost, now_s)` →
`MotorDecision(command, steering, line_lost, stop_reason)`.

### `subedar_vision.debug_logger`

`logger` (console handler ready on import), `setup_logger(log_dir, debug, force)`.
`debug=True` writes `logs/debug_YYYY-MM-DD_HH-MM-SS.log`; `debug=False` prints
to the terminal only and creates no file.

### `subedar_vision.platform_info`

`get_platform_info()` → `PlatformInfo(system, machine, is_windows, is_linux,
is_raspberry_pi, pi_model, is_pi5, ...)`; `is_pi5_model(model)`.

### Legacy v1 compatibility

`src/subedar_vision_bridge.py` registers `config`, `camera_module`,
`gpio_interface`, `debug_logger` and `line_follower` module names so old
scripts keep working:

```python
import subedar_vision_bridge  # noqa: F401
from gpio_interface import GPIOInterface
```

---

## Raspberry Pi notes

* **Pi 5 GPIO** uses the RP1 controller: `RPi.GPIO` and `pigpio` are not used
  at all — the package drives GPIO through `lgpio`, which works on Pi 4 and
  Pi 5 alike. Install: `sudo apt install python3-lgpio`.
* `lgpio` needs access to `/dev/gpiochip*`: add your user to the `gpio` group
  (`sudo usermod -aG gpio $USER`, then log out/in) or run with `sudo`.
* **Camera**: `sudo apt install python3-picamera2 gstreamer1.0-libcamera`.
  `subedar-vision --info` shows which backends are available.
* Headless (SSH, Pi Lite): use `--no-display` or just let the display wrapper
  disable itself automatically.

## Running tests

```bash
pip install -e ".[dev]"
pytest -q
```

The test-suite mocks OpenCV camera objects, `lgpio` and `picamera2`, so it
runs on any OS without hardware.
