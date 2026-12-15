"""Fork detection and branch selection for path-decision zones.

Robofest "Fork Zone" / Task 2 (AI Based Path Selection): the black path splits
into two branches and only one is correct. :class:`ForkDetector` adds three
steps on top of the line follower:

1. **Detect** - the binary line mask is scanned in horizontal slices inside the
   top ``scan_band_ratio`` of the frame. A slice is *fork evidence* when it
   holds two valid line blobs separated by at least ``min_separation_ratio``
   of the frame width. A fork is confirmed when

   * at least ``min_evidence_slices`` slices show two branches,
   * the region below the scan band holds a single stem (``require_stem``),
   * the branches spread apart towards the top of the image
     (``require_divergence``) - parallel lane/arena border lines converge in
     perspective and are rejected,
   * this repeats for ``confirm_frames`` consecutive frames (debounce).

2. **Select** - once confirmed, the branch is locked from, in priority order:
   the planned ``route``, a custom ``selector`` callback, an ArUco/AprilTag
   marker (``aruco_side_map``), a colour marker (HSV range), or
   ``default_side`` after ``marker_wait_frames`` frames. Markers printed on
   the floor are masked out of the line mask before the geometry is analysed,
   so a black-and-white tag is not mistaken for a line branch.

3. **Act** - ``steering_override`` points the follower at the chosen branch
   centroid until the fork is passed. The decision is latched (no chatter) and
   the latch is released after ``clear_frames`` frames without fork evidence,
   ready for the next fork zone.

Standalone use::

    from subedar_vision import ForkConfig, ForkDetector

    detector = ForkDetector(ForkConfig(route=("left", "right")))
    result, vis = detector.process_frame(frame, draw_debug=True)
    if result.steering_override is not None:
        steering = result.steering_override   # negative = left, positive = right
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, NamedTuple, Optional, Sequence, Set, Tuple

from ..opencv import get_cv2

cv2 = get_cv2()
import numpy as np

from ..config import ForkConfig, LineFollowerConfig
from ..debug_logger import logger

Point = Tuple[float, float]

VALID_SIDES = ("left", "right")
FORK_STATE_IDLE = "idle"
FORK_STATE_CONFIRMING = "confirming"
FORK_STATE_ACTIVE = "active"
_SIDE_ALIASES = {
    "left": "left",
    "l": "left",
    "lt": "left",
    "right": "right",
    "r": "right",
    "rt": "right",
}


def normalize_side(side: object) -> Optional[str]:
    """Return ``"left"`` / ``"right"`` for a side name or alias, else ``None``."""
    if side is None:
        return None
    return _SIDE_ALIASES.get(str(side).strip().lower())


@dataclass
class ForkBranch:
    """One detected branch of a fork (centroid in mask coordinates)."""

    side: str                      # "left" | "right"
    centroid: Point                # (x, y) averaged over the evidence slices
    area: float = 0.0              # summed blob area over the evidence slices
    slices: int = 0                # number of slices that contributed


@dataclass
class ForkResult:
    """Per-frame output of :meth:`ForkDetector.process`."""

    detected: bool = False          # True while a confirmed fork is being handled
    state: str = "idle"             # "idle" | "confirming" | "active"
    branches: List[ForkBranch] = field(default_factory=list)
    decision: Optional[str] = None          # "left" | "right" | None
    decision_source: Optional[str] = None   # "route" | "selector" | "aruco" | "marker" | "default"
    steering_override: Optional[float] = None  # [-1, +1]; negative = left, positive = right
    fork_count: int = 0             # forks seen so far (1-based at the first fork)
    evidence: bool = False          # raw fork evidence on this frame
    evidence_slices: int = 0        # slices showing two separated branches
    frame_width: int = 0
    frame_height: int = 0
    y_offset: int = 0               # frame row where the mask starts (0 for a full-frame mask)


class _Analysis(NamedTuple):
    evidence: bool
    branches: List[ForkBranch]
    evidence_slices: int
    stem_ok: bool
    divergence_ok: bool


class ForkDetector:
    """Detects line forks and picks the branch to follow.

    Call :meth:`process` with the binary line mask produced by the follower
    (``RobustLineFollower.process_frame`` returns it as ``clean_mask``) and the
    original BGR frame for marker detection. :meth:`process_frame` runs the
    preprocessor itself when you only have a camera frame.
    """

    def __init__(
        self,
        config: Optional[ForkConfig] = None,
        line_config: Optional[LineFollowerConfig] = None,
    ):
        self.cfg = config or ForkConfig()
        self.line_cfg = line_config or LineFollowerConfig()
        self._preprocessor = None
        self._aruco_state = None
        self.fork_count = 0
        self._active = False
        self._evidence_frames = 0
        self._clear_frames = 0
        self._active_frames = 0
        self._decision: Optional[str] = None
        self._decision_source: Optional[str] = None
        self._last_override: Optional[float] = None

    # ------------------------------------------------------------------
    # State accessors
    # ------------------------------------------------------------------
    @property
    def active(self) -> bool:
        """True while a confirmed fork is being handled."""
        return self._active

    @property
    def state(self) -> str:
        if self._active:
            return FORK_STATE_ACTIVE
        return FORK_STATE_CONFIRMING if self._evidence_frames > 0 else FORK_STATE_IDLE

    @property
    def decision(self) -> Optional[str]:
        return self._decision

    @property
    def decision_source(self) -> Optional[str]:
        return self._decision_source

    def reset(self, keep_count: bool = False) -> None:
        """Forget the current fork (and, by default, the fork counter/route progress)."""
        self._active = False
        self._evidence_frames = 0
        self._clear_frames = 0
        self._active_frames = 0
        self._decision = None
        self._decision_source = None
        self._last_override = None
        if not keep_count:
            self.fork_count = 0

    # ------------------------------------------------------------------
    # Public processing API
    # ------------------------------------------------------------------
    def process(
        self,
        mask: np.ndarray,
        frame: Optional[np.ndarray] = None,
        debug_vis: Optional[np.ndarray] = None,
    ) -> ForkResult:
        """Analyse one frame's line mask (and optional BGR frame for markers)."""
        cfg = self.cfg
        if mask is None or mask.size == 0:
            return ForkResult()
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        mh, mw = mask.shape[:2]

        if not cfg.enabled:
            self.reset(keep_count=True)
            result = ForkResult(frame_width=mw, frame_height=mh, fork_count=self.fork_count)
            if debug_vis is not None:
                self.annotate(debug_vis, result)
            return result

        y_offset = 0
        if frame is not None and frame.shape[0] > mh:
            y_offset = int(frame.shape[0]) - int(mh)

        # Pass 1: geometry on the raw line mask.
        analysis = self._analyze_mask(mask)

        # Markers are only searched when a fork could be involved (keeps the
        # idle path cheap): pending evidence or an already latched fork.
        aruco_side: Optional[str] = None
        color_blobs: List[Tuple[float, float, float, np.ndarray]] = []
        if frame is not None and (
            analysis.evidence or self._active or self._evidence_frames > 0
        ):
            work_mask, aruco_sides, color_blobs = self._prepare_markers(mask, frame)
            if work_mask is not None:
                # Re-analyse with the printed markers removed from the line mask.
                analysis = self._analyze_mask(work_mask)
            if len(aruco_sides) == 1:
                aruco_side = next(iter(aruco_sides))

        evidence = bool(analysis.evidence and (self._active or not self._is_blocked(analysis)))

        # --- Debounced state machine -----------------------------------
        if self._active:
            if evidence:
                self._clear_frames = 0
            else:
                self._clear_frames += 1
                if self._clear_frames >= max(1, int(cfg.clear_frames)):
                    self._release()
            if self._active:
                self._active_frames += 1
        else:
            if evidence:
                self._evidence_frames += 1
                if self._evidence_frames >= max(1, int(cfg.confirm_frames)):
                    self._latch()
            else:
                self._evidence_frames = 0
                self._clear_frames = 0

        # --- Build the result ------------------------------------------
        result = ForkResult(
            detected=self._active,
            state=self.state,
            branches=list(analysis.branches),
            decision=self._decision,
            decision_source=self._decision_source,
            fork_count=self.fork_count,
            evidence=evidence,
            evidence_slices=analysis.evidence_slices,
            frame_width=mw,
            frame_height=mh,
            y_offset=y_offset,
        )

        # --- Branch selection (latched while the fork is active) --------
        if self._active:
            if self._decision is None:
                self._update_decision(frame, analysis.branches, mw, aruco_side, color_blobs, result)
                result.decision = self._decision
                result.decision_source = self._decision_source

            if self._decision is not None:
                branch = next(
                    (b for b in analysis.branches if b.side == self._decision), None
                )
                if branch is not None:
                    err = (branch.centroid[0] - mw / 2.0) / max(mw / 2.0, 1.0)
                    gain = float(cfg.branch_steer_gain)
                    self._last_override = max(-1.0, min(1.0, gain * err))
                # Hold the last override while the fork is active even if the
                # chosen branch is momentarily out of view.
                result.steering_override = self._last_override

        if debug_vis is not None:
            self.annotate(debug_vis, result)
        return result

    def process_frame(
        self, frame: np.ndarray, draw_debug: bool = False
    ) -> Tuple[ForkResult, Optional[np.ndarray]]:
        """Convenience wrapper: preprocess a BGR *frame* and run :meth:`process`.

        Returns ``(result, debug_vis)`` where ``debug_vis`` is an annotated copy
        of the frame when ``draw_debug`` is True (else ``None``).
        """
        if self._preprocessor is None:
            from .preprocessing import LinePreprocessor

            self._preprocessor = LinePreprocessor(self.line_cfg)
        mask = self._preprocessor.create_mask(frame)
        vis = frame.copy() if draw_debug else None
        result = self.process(mask, frame=frame, debug_vis=vis)
        return result, vis

    # ------------------------------------------------------------------
    # State machine helpers
    # ------------------------------------------------------------------
    def _is_blocked(self, analysis: _Analysis) -> bool:
        """Extra acceptance checks applied before latching a new fork."""
        cfg = self.cfg
        if cfg.require_stem and not analysis.stem_ok:
            return True
        if cfg.require_divergence and not analysis.divergence_ok:
            return True
        return False

    def _latch(self) -> None:
        self._active = True
        self._evidence_frames = 0
        self._clear_frames = 0
        self._active_frames = 0
        self.fork_count += 1
        self._decision = None
        self._decision_source = None
        self._last_override = None
        logger.info(f"Fork #{self.fork_count} detected; selecting a branch...")

    def _release(self) -> None:
        logger.info(
            f"Fork #{self.fork_count} passed "
            f"(decision={self._decision}, source={self._decision_source})."
        )
        self._active = False
        self._evidence_frames = 0
        self._clear_frames = 0
        self._active_frames = 0
        self._decision = None
        self._decision_source = None
        self._last_override = None

    def _decide(self, side: str, source: str) -> None:
        self._decision = side
        self._decision_source = source
        logger.info(f"Fork #{self.fork_count}: taking the {side.upper()} branch ({source}).")

    def _update_decision(
        self,
        frame: Optional[np.ndarray],
        branches: Sequence[ForkBranch],
        width: int,
        aruco_side: Optional[str],
        color_blobs: List[Tuple[float, float, float, np.ndarray]],
        result: ForkResult,
    ) -> None:
        """Choose the branch once per fork (priority: route, selector, markers, default)."""
        cfg = self.cfg

        # 1. Planned route (one side per fork, in order).
        if 1 <= self.fork_count <= len(cfg.route):
            side = normalize_side(cfg.route[self.fork_count - 1])
            if side is not None:
                self._decide(side, "route")
                return

        # 2. Custom selector callback: selector(frame, result) -> "left" | "right" | None
        if cfg.selector is not None and frame is not None:
            try:
                side = normalize_side(cfg.selector(frame, result))
            except Exception:
                logger.exception("Fork selector callback failed; ignoring it.")
                side = None
            if side is not None:
                self._decide(side, "selector")
                return

        # 3. ArUco / AprilTag marker.
        if aruco_side is not None:
            self._decide(aruco_side, "aruco")
            return

        # 4. Colour marker placed next to the correct branch.
        if color_blobs:
            side = self._color_marker_side(color_blobs, branches, width, result.y_offset)
            if side is not None:
                self._decide(side, "marker")
                return

        # 5. Fallback to the configured default side (after waiting for a marker).
        wait = max(0, int(cfg.marker_wait_frames))
        if frame is None or self._active_frames >= wait:
            side = normalize_side(cfg.default_side)
            if side is not None:
                self._decide(side, "default")
                return
        # No decision yet: log the wait state occasionally for debugging.
        if self._active_frames == 0 and frame is not None:
            logger.debug(
                "Fork detected; waiting up to %d frames for a branch marker...", wait
            )

    # ------------------------------------------------------------------
    # Geometry: fork detection on the binary line mask
    # ------------------------------------------------------------------
    def _analyze_mask(self, mask: np.ndarray) -> _Analysis:
        cfg = self.cfg
        h, w = mask.shape[:2]
        n = max(1, int(cfg.scan_slices))
        band_h = int(h * float(cfg.scan_band_ratio))
        band_h = min(h, max(band_h, n))
        slice_h = max(1, band_h // n)
        slice_area = float(w * slice_h)
        min_area = slice_area * float(cfg.min_branch_area_ratio)
        max_area = slice_area * float(cfg.max_branch_area_ratio)
        edge_margin = w * float(cfg.edge_margin_ratio)
        min_sep = w * float(cfg.min_separation_ratio)

        band = mask[:band_h, :]

        left_pts: List[Point] = []
        right_pts: List[Point] = []
        left_area = 0.0
        right_area = 0.0
        # (slice index bottom-up, separation in px)
        separations: List[Tuple[int, float]] = []

        for idx in range(n):
            # Slice 0 is the bottom of the scan band (closest to the robot).
            y2 = band_h - idx * slice_h
            y1 = max(0, y2 - slice_h)
            if y2 <= y1:
                continue
            contours, _ = cv2.findContours(
                band[y1:y2, :], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            blobs: List[Tuple[float, float, float]] = []
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < min_area or area > max_area:
                    continue
                m = cv2.moments(cnt)
                if m["m00"] <= 1e-6:
                    continue
                cx = float(m["m10"] / m["m00"])
                if cx < edge_margin or cx > w - edge_margin:
                    continue
                cy = y1 + float(m["m01"] / m["m00"])
                blobs.append((cx, cy, area))
            if len(blobs) < 2:
                continue

            # Pick the pair of blobs with the largest combined area that is
            # still separated horizontally (robust against specks).
            best_pair = None
            best_score = -1.0
            for i in range(len(blobs)):
                for j in range(i + 1, len(blobs)):
                    a, b = blobs[i], blobs[j]
                    sep = abs(a[0] - b[0])
                    if sep < min_sep:
                        continue
                    score = a[2] + b[2]
                    if score > best_score:
                        best_score = score
                        best_pair = (a, b, sep)
            if best_pair is None:
                continue

            a, b, sep = best_pair
            lo, hi = (a, b) if a[0] <= b[0] else (b, a)
            left_pts.append((lo[0], lo[1]))
            right_pts.append((hi[0], hi[1]))
            left_area += lo[2]
            right_area += hi[2]
            separations.append((idx, sep))

        evidence_slices = len(separations)
        branches: List[ForkBranch] = []
        if evidence_slices > 0:
            lx = sum(p[0] for p in left_pts) / evidence_slices
            ly = sum(p[1] for p in left_pts) / evidence_slices
            rx = sum(p[0] for p in right_pts) / evidence_slices
            ry = sum(p[1] for p in right_pts) / evidence_slices
            branches = [
                ForkBranch("left", (lx, ly), left_area, evidence_slices),
                ForkBranch("right", (rx, ry), right_area, evidence_slices),
            ]

        stem_ok = self._stem_ok(mask, band_h)
        divergence_ok = self._branches_diverge(separations)
        evidence = evidence_slices >= max(1, int(cfg.min_evidence_slices))
        return _Analysis(evidence, branches, evidence_slices, stem_ok, divergence_ok)

    def _stem_ok(self, mask: np.ndarray, band_h: int) -> bool:
        """True when the region below the scan band holds exactly one line blob."""
        cfg = self.cfg
        h, w = mask.shape[:2]
        stem_h = h - band_h
        if stem_h <= 0:
            return True  # no region to verify (scan band covers the frame)
        min_area = float(w * stem_h) * float(cfg.min_branch_area_ratio)
        edge_margin = w * float(cfg.edge_margin_ratio)
        contours, _ = cv2.findContours(
            mask[band_h:, :], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        count = 0
        for cnt in contours:
            if float(cv2.contourArea(cnt)) < min_area:
                continue
            m = cv2.moments(cnt)
            if m["m00"] <= 1e-6:
                continue
            cx = float(m["m10"] / m["m00"])
            if cx < edge_margin or cx > w - edge_margin:
                continue
            count += 1
        return count == 1

    def _branches_diverge(self, separations: Sequence[Tuple[int, float]]) -> bool:
        """True when the branch separation grows towards the top of the image."""
        cfg = self.cfg
        if not cfg.require_divergence:
            return True
        if len(separations) < 2:
            return False
        ordered = [sep for _, sep in sorted(separations, key=lambda s: s[0])]
        k = len(ordered)
        low = ordered[: max(1, k // 2)]
        high = ordered[min(k - 1, (k + 1) // 2) :]
        sep_low = sum(low) / len(low)
        sep_high = sum(high) / len(high)
        tolerance = 1.0 + max(0.0, float(cfg.min_divergence_ratio))
        return sep_high >= sep_low * tolerance

    # ------------------------------------------------------------------
    # Markers: ArUco/AprilTag + colour
    # ------------------------------------------------------------------
    def _aruco(self):
        """Return ``(detector_or_None, dictionary_or_None)`` (cached)."""
        if self._aruco_state is None:
            detector = None
            dictionary = None
            aruco = getattr(cv2, "aruco", None)
            if aruco is not None and self.cfg.aruco_dictionary:
                dict_name = str(self.cfg.aruco_dictionary).strip().upper()
                dict_id = getattr(aruco, dict_name, None)
                if dict_id is not None:
                    try:
                        dictionary = aruco.getPredefinedDictionary(int(dict_id))
                    except Exception:
                        logger.exception("Could not build the ArUco dictionary.")
                        dictionary = None
                    if dictionary is not None and hasattr(aruco, "ArucoDetector"):
                        try:
                            detector = aruco.ArucoDetector(dictionary, aruco.DetectorParameters())
                        except Exception:
                            detector = None
            self._aruco_state = (detector, dictionary)
        return self._aruco_state

    def _detect_aruco(self, frame: np.ndarray) -> List[Tuple[int, Point, np.ndarray]]:
        """Return ``[(id, (cx, cy), corners) ...]`` for markers in *frame*."""
        detector, dictionary = self._aruco()
        if dictionary is None:
            return []
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if detector is not None:
                corners, ids, _ = detector.detectMarkers(gray)
            else:
                corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary)
        except Exception:
            logger.exception("ArUco marker detection failed.")
            return []
        if ids is None or corners is None:
            return []
        out: List[Tuple[int, Point, np.ndarray]] = []
        for i, marker_id in enumerate(np.asarray(ids).reshape(-1)):
            if i >= len(corners):
                break
            pts = np.asarray(corners[i], dtype=np.float32).reshape(-1, 2)
            if pts.shape[0] < 4:
                continue
            cx = float(pts[:, 0].mean())
            cy = float(pts[:, 1].mean())
            out.append((int(marker_id), (cx, cy), pts))
        return out

    def _detect_color_markers(
        self, frame: np.ndarray
    ) -> List[Tuple[float, float, float, np.ndarray]]:
        """Return ``[(cx, cy, area, contour) ...]`` (frame coords, largest first)."""
        cfg = self.cfg
        fh, fw = frame.shape[:2]
        region_h = max(1, min(fh, int(fh * float(cfg.marker_search_ratio))))
        region = frame[:region_h]
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        ranges = cfg.marker_hsv_ranges()
        mask = cv2.inRange(
            hsv, np.array(ranges[0][0], dtype=np.uint8), np.array(ranges[0][1], dtype=np.uint8)
        )
        if len(ranges) > 1:  # hue wraps around 0/179 (e.g. red markers)
            for lo, hi in ranges[1:]:
                mask = cv2.bitwise_or(
                    mask,
                    cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8)),
                )

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = float(fw * region_h) * float(cfg.marker_min_area_ratio)
        blobs: List[Tuple[float, float, float, np.ndarray]] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue
            m = cv2.moments(cnt)
            if m["m00"] <= 1e-6:
                continue
            blobs.append((float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"]), area, cnt))
        blobs.sort(key=lambda b: b[2], reverse=True)
        return blobs

    def _prepare_markers(
        self, mask: np.ndarray, frame: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Set[str], List[Tuple[float, float, float, np.ndarray]]]:
        """Find markers and remove them from a copy of the line mask.

        Returns ``(work_mask_or_None, aruco_sides, color_blobs)``.
        """
        cfg = self.cfg
        mh, mw = mask.shape[:2]
        fh, fw = frame.shape[:2]
        sx = (mw / float(fw)) if fw else 1.0
        sy = (mh / float(fh)) if fh else 1.0
        y_off = fh - mh if fh > mh else 0

        def to_mask(pts: np.ndarray) -> np.ndarray:
            out = np.empty_like(pts, dtype=np.float32)
            out[:, 0] = pts[:, 0] * sx
            out[:, 1] = (pts[:, 1] - y_off) * sy
            return out

        work_mask: Optional[np.ndarray] = None
        aruco_sides: Set[str] = set()

        if cfg.aruco_enabled:
            for marker_id, _center, corners in self._detect_aruco(frame):
                side = cfg.aruco_side_map.get(marker_id)
                if side is None:
                    side = cfg.aruco_side_map.get(str(marker_id))
                side_norm = normalize_side(side)
                if side_norm is None:
                    continue
                aruco_sides.add(side_norm)
                # Remove the tag (plus quiet zone) from the line mask.
                pts = to_mask(corners)
                center = pts.mean(axis=0)
                pts = center + (pts - center) * 1.3
                if work_mask is None:
                    work_mask = mask.copy()
                cv2.fillConvexPoly(work_mask, np.round(pts).astype(np.int32), 0)

        color_blobs: List[Tuple[float, float, float, np.ndarray]] = []
        if cfg.color_marker_enabled:
            color_blobs = self._detect_color_markers(frame)
            if color_blobs:
                for _cx, _cy, _area, cnt in color_blobs:
                    pts = to_mask(cnt.reshape(-1, 2).astype(np.float32))
                    if pts.shape[0] < 3:
                        continue
                    if work_mask is None:
                        work_mask = mask.copy()
                    poly = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
                    # Fill the blob and a small halo so a marker drawn over the
                    # tape does not leave a hollow outline in the line mask.
                    cv2.drawContours(work_mask, [poly], -1, 0, thickness=cv2.FILLED)
                    cv2.drawContours(work_mask, [poly], -1, 0, thickness=7)

        return work_mask, aruco_sides, color_blobs

    def _color_marker_side(
        self,
        color_blobs: List[Tuple[float, float, float, np.ndarray]],
        branches: Sequence[ForkBranch],
        width: int,
        y_offset: int = 0,
    ) -> Optional[str]:
        """Assign the largest colour blob to the nearest branch (2D distance)."""
        cfg = self.cfg
        cx, cy = color_blobs[0][0], color_blobs[0][1]
        if branches:
            max_dist = width * float(cfg.marker_max_distance_ratio)
            best: Optional[Tuple[float, str]] = None
            for branch in branches:
                bx = branch.centroid[0]
                by = branch.centroid[1] + y_offset  # branch coords -> frame coords
                dist = ((bx - cx) ** 2 + (by - cy) ** 2) ** 0.5
                if dist <= max_dist and (best is None or dist < best[0]):
                    best = (dist, branch.side)
            if best is None:
                return None
            return best[1]
        return "left" if cx < width / 2.0 else "right"

    # ------------------------------------------------------------------
    # Debug overlay
    # ------------------------------------------------------------------
    def annotate(self, vis: np.ndarray, result: Optional[ForkResult]) -> None:
        """Draw the scan band, branch markers and decision banner on *vis*."""
        if vis is None or result is None:
            return
        h, w = vis.shape[:2]
        y_off = int(result.y_offset)
        if result.frame_height > 0:
            band_y = min(h - 1, int(result.frame_height * float(self.cfg.scan_band_ratio)) + y_off)
            if result.evidence or result.state != "idle" or result.branches:
                cv2.line(vis, (0, band_y), (w, band_y), (0, 165, 255), 1)

        for branch in result.branches:
            bx = int(round(branch.centroid[0]))
            by = int(round(branch.centroid[1])) + y_off
            if result.decision == branch.side:
                color = (0, 255, 0)
            elif result.decision is not None:
                color = (0, 0, 255)
            else:
                color = (0, 255, 255)
            cv2.circle(vis, (bx, by), 10, color, 2)
            label = "L" if branch.side == "left" else "R"
            cv2.putText(
                vis, label, (bx - 6, by + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
            )

        if result.state == "idle" and not result.branches and result.decision is None:
            return
        if result.decision:
            text = f"FORK #{result.fork_count}: {result.decision.upper()} ({result.decision_source})"
            color = (0, 255, 0)
        elif result.state == "active":
            text = f"FORK #{result.fork_count}: choosing..."
            color = (0, 255, 255)
        else:
            text = f"FORK? evidence={result.evidence_slices}/{self.cfg.min_evidence_slices}"
            color = (0, 255, 255)

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        x = max(8, w - tw - 12)
        y = 88
        cv2.rectangle(vis, (x - 6, y - th - 6), (min(w - 2, x + tw + 6), y + 6), (25, 25, 25), -1)
        cv2.putText(vis, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


__all__ = [
    "FORK_STATE_ACTIVE",
    "FORK_STATE_CONFIRMING",
    "FORK_STATE_IDLE",
    "ForkBranch",
    "ForkConfig",
    "ForkDetector",
    "ForkResult",
    "VALID_SIDES",
    "normalize_side",
]
