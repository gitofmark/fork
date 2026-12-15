"""Robot application: vision loop, command dispatch and graceful shutdown."""
from __future__ import annotations

import time
from typing import Optional, Tuple

from .camera import MonocularCamera, create_frame_source
from .config import AppConfig
from .control import MotorCommandMapper, MotorDecision
from .debug_logger import logger, setup_logger
from .display import Display
from .gpio import GPIOInterface

# NOTE: the vision pipeline needs OpenCV, which is imported lazily by
# ``create_follower`` so that ``--info`` / ``--help`` work even when OpenCV
# is not installed yet (the error then contains install instructions).


class RobotApp:
    """Wire camera + line follower + motor control together and run the loop.

    All components can be injected (dependency injection) for testing::

        app = RobotApp(config, camera=my_cam, gpio=my_gpio)
        app.run()

    Lifecycle resources (camera, GPIO, display) are opened inside :meth:`run`,
    so construction has no side effects. A raw
    :class:`~subedar_vision.camera.grabbers.FrameGrabber` passed as ``camera``
    is automatically wrapped in a :class:`MonocularCamera`.

    When ``config.fork.enabled`` is True (default) a
    :class:`~subedar_vision.vision.fork.ForkDetector` runs after the line
    follower on every frame; while a fork is being handled its steering
    override replaces the follower's steering for the motor command.
    """

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        *,
        camera=None,
        gpio: Optional[GPIOInterface] = None,
        display: Optional[Display] = None,
        follower=None,
        mapper: Optional[MotorCommandMapper] = None,
        fork_detector=None,
    ):
        self.config = config or AppConfig()
        self._camera = camera
        self._gpio = gpio
        self._display = display
        self._follower = follower
        self._mapper = mapper
        self._fork_detector = fork_detector

    # ------------------------------------------------------------------
    # Component factory (overridable in tests)
    # ------------------------------------------------------------------
    def create_camera(self):
        if self._camera is not None:
            return self._wrap_camera(self._camera)
        backend = str(self.config.camera.backend or "auto").strip().lower()
        if self.config.demo or backend in ("synthetic", "demo", "sim", "simulation"):
            from .camera.grabbers import SyntheticGrabber

            return MonocularCamera(
                self.config.camera, grabber=SyntheticGrabber(self.config.camera)
            )
        return create_frame_source(self.config.camera)

    def _wrap_camera(self, camera):
        """Wrap a raw grabber (open/read/close) in a MonocularCamera if needed."""
        if callable(getattr(camera, "start", None)) and callable(getattr(camera, "read", None)):
            return camera
        if callable(getattr(camera, "open", None)) and callable(getattr(camera, "read", None)):
            return MonocularCamera(self.config.camera, grabber=camera)
        return camera

    def create_gpio(self) -> GPIOInterface:
        if self._gpio is not None:
            return self._gpio
        return GPIOInterface(self.config.gpio)

    def create_follower(self):
        if self._follower is None:
            from .vision.line_follower import RobustLineFollower

            self._follower = RobustLineFollower(self.config.line_follower)
        return self._follower

    def create_mapper(self) -> MotorCommandMapper:
        if self._mapper is None:
            self._mapper = MotorCommandMapper(self.config.control)
        return self._mapper

    def create_fork_detector(self):
        """Return the fork detector, or None when fork handling is disabled."""
        if self._fork_detector is not None:
            return self._fork_detector
        if not self.config.fork.enabled:
            return None
        from .vision.fork import ForkDetector

        self._fork_detector = ForkDetector(self.config.fork, self.config.line_follower)
        return self._fork_detector

    # ------------------------------------------------------------------
    # Core loop
    # ------------------------------------------------------------------
    def run(self) -> int:
        """Run the robot loop until quit / duration elapsed / Ctrl+C.

        Returns a process exit code (0 on clean shutdown, 1 on error).
        """
        cfg = self.config
        setup_logger(log_dir=cfg.log_dir, debug=cfg.debug)
        logger.info("Robot system starting...")

        display = self._display if self._display is not None else Display(cfg.show_display)
        camera = None
        gpio = None
        frames = 0
        exit_code = 0
        loop_start = time.perf_counter()
        prev_time = loop_start
        last_frame_id = None

        try:
            follower = self.create_follower()
            mapper = self.create_mapper()
            fork_detector = self.create_fork_detector()

            camera = self.create_camera()
            gpio = self.create_gpio()
            gpio.setup()
            camera.start()

            if cfg.initial_servo_angle is not None:
                gpio.set_servo_angle(cfg.initial_servo_angle)

            while True:
                if (
                    cfg.run_duration_s is not None
                    and (time.perf_counter() - loop_start) >= cfg.run_duration_s
                ):
                    logger.info("Run duration reached; stopping.")
                    break

                # The camera runs asynchronously at its own fps; skip frames we
                # have already processed so the loop does not spin on one frame.
                frame_id = getattr(camera, "frame_id", None)
                if isinstance(frame_id, int):
                    if frame_id == last_frame_id:
                        time.sleep(0.002)
                        continue
                    last_frame_id = frame_id

                ret, frame = camera.read()
                if not ret or frame is None:
                    time.sleep(0.005)
                    continue

                now = time.perf_counter()
                dt = max(now - prev_time, 1e-6)
                prev_time = now

                steering, line_err_px, debug_vis, clean_mask = follower.process_frame(
                    frame, dt, draw_debug=cfg.show_display
                )

                # Fork zones: a confirmed fork overrides the steering until the
                # chosen branch has been passed.
                fork_result = None
                if fork_detector is not None and clean_mask is not None:
                    fork_result = fork_detector.process(
                        clean_mask, frame=frame, debug_vis=debug_vis
                    )

                if fork_result is not None and fork_result.steering_override is not None:
                    decision = mapper.decide(
                        fork_result.steering_override, False, now
                    )
                else:
                    decision = mapper.decide(steering, follower.state.in_recovery, now)
                gpio.send_command(decision.command)

                if frames % 30 == 0:
                    extra = ""
                    if fork_result is not None and fork_result.state != "idle":
                        extra = (
                            f" fork={fork_result.state}#{fork_result.fork_count}"
                            f" decision={fork_result.decision}"
                        )
                    logger.debug(
                        f"frame={frames} steer={steering:+.2f} err={line_err_px:+.1f}px "
                        f"cmd={decision.command}{extra}"
                    )
                frames += 1

                output = debug_vis if debug_vis is not None else frame
                key = display.show(output, "Robot Vision")
                if cfg.show_mask and clean_mask is not None:
                    mask_key = display.show(clean_mask, "Clean Solid Line Mask")
                    key = key if key != -1 else mask_key

                if key == ord("q"):
                    logger.info("Quit key pressed.")
                    break
                if key == 27:  # ESC
                    logger.info("ESC pressed.")
                    break

        except KeyboardInterrupt:
            logger.info("Stopped by user (Ctrl+C).")
        except ImportError as exc:
            # Missing OpenCV / camera library: the message contains install hints
            logger.error(str(exc))
            exit_code = 1
        except Exception:
            logger.exception("Fatal error in main loop.")
            exit_code = 1
        finally:
            try:
                if gpio is not None:
                    gpio.cleanup()
            except Exception:
                logger.exception("Error during GPIO cleanup.")
            try:
                if camera is not None:
                    camera.stop()
            except Exception:
                logger.exception("Error while stopping camera.")
            display.close()
            logger.info(f"Robot system shutdown complete ({frames} frames processed).")

        return exit_code


def process_frame(frame) -> Tuple[object, str]:
    """Legacy hook kept for compatibility; default behaviour is stop."""
    return frame, "S"


__all__ = ["RobotApp", "process_frame", "MotorDecision"]
