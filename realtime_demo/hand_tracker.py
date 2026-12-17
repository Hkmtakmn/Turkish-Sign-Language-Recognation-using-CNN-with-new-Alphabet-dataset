"""MediaPipe hand detection used by the real-time demo.

The hand landmarker model refuses to open paths that contain non-ASCII
characters on Windows (the repository lives under a Turkish user folder), so
the model is copied to an ASCII temporary path before it is loaded.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

# MediaPipe is chatty on stderr; keep the demo console readable.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSET = REPO_ROOT / "models" / "hand_landmarker.task"

# Dim webcams and dark clothing can hide a hand from MediaPipe even after a
# linear brightness stretch.  A gamma lift opens the shadows while keeping
# bright background windows from saturating.
SHADOW_GAMMA = 0.5
_SHADOW_LUT = np.clip(
    ((np.arange(256, dtype=np.float32) / 255.0) ** SHADOW_GAMMA) * 255.0,
    0.0,
    255.0,
).astype(np.uint8)


# Mean luminance of the dataset images; the same target as
# webcam_demo.normalize_illumination (kept local to avoid a circular import).
DATASET_MEAN_LUMINANCE = 92.4


def stretch_brightness(
    roi_rgb: np.ndarray, target: float = DATASET_MEAN_LUMINANCE
) -> np.ndarray:
    """Linear brightness stretch used before hand detection on dim frames."""
    if roi_rgb.size == 0:
        return roi_rgb
    mean = float(cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY).mean())
    if mean < 8.0 or mean > 247.0:
        return roi_rgb
    factor = min(3.0, max(0.5, target / mean))
    if abs(factor - 1.0) < 0.03:
        return roi_rgb
    return np.clip(roi_rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def lift_shadows(roi_rgb: np.ndarray) -> np.ndarray:
    """Gamma-brighten the dark parts of an RGB crop (lookup table, cheap)."""
    return cv2.LUT(roi_rgb, _SHADOW_LUT)


def percentile_stretch(
    roi_rgb: np.ndarray, low: float = 2.0, high: float = 98.0
) -> np.ndarray:
    """Stretch the 2nd-98th luminance percentiles to the full 0-255 range.

    A few dim O/R frames are still missed after the linear stretch and gamma
    lift because the hand and the background have similar brightness.  A
    percentile stretch widens the contrast between them and recovered 4/6
    previously missed live frames at 256 px without a single hand-free false
    positive.
    """
    if roi_rgb.size == 0:
        return roi_rgb
    gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
    lo, hi = np.percentile(gray, [low, high])
    if hi - lo < 8.0:
        return roi_rgb
    scale = 255.0 / float(hi - lo)
    out = (roi_rgb.astype(np.float32) - float(lo)) * scale
    return np.clip(out, 0, 255).astype(np.uint8)


def boost_saturation(roi_rgb: np.ndarray, factor: float = 1.4) -> np.ndarray:
    """Boost colour saturation so skin separates from a dim background.

    The landmarker sometimes misses a hand in a dark frame whose luminance is
    fine but whose colour is muted.  A mild saturation boost at 160 px
    recovered the remaining dim O/R live frames with zero hand-free false
    positives.
    """
    if roi_rgb.size == 0:
        return roi_rgb
    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0.0, 255.0)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


# Landmark indices used to recognise the TİD letter B.  The letter is made
# with two "O" hands side by side: thumb tip and index tip touch, the other
# three fingers are curled.  This is the shape shown in the official MEB
# dictionary and in every B image of the dataset.
THUMB_TIP = 4
INDEX_TIP = 8
CURL_JOINTS = ((10, 12), (14, 16), (18, 20))  # (PIP, tip) for middle/ring/pinky

# A thumb-index gap up to 35% of the hand box is still an O hand in practice.
# The curled-finger count is only required on one of the two hands: MediaPipe
# often reports the other hand's fingers as straight when the knuckles face
# the camera, which is exactly how dataset B is photographed.
O_HAND_RATIO = 0.35


def _hand_shape(landmarks) -> tuple[float, int]:
    """Return (thumb-index gap / hand size, number of curled fingers)."""
    points = np.array([[point.x, point.y] for point in landmarks], dtype=np.float32)
    width = float(points[:, 0].max() - points[:, 0].min())
    height = float(points[:, 1].max() - points[:, 1].min())
    size = max(width, height, 1e-6)
    gap = float(np.linalg.norm(points[THUMB_TIP] - points[INDEX_TIP]) / size)
    wrist = points[0]
    curled = sum(
        1
        for pip, tip in CURL_JOINTS
        if np.linalg.norm(points[tip] - wrist) <= np.linalg.norm(points[pip] - wrist)
    )
    return gap, curled


@dataclass
class HandInfo:
    count: int = 0
    largest_fraction: float = 0.0
    second_fraction: float = 0.0
    center_distance: float = 99.0
    center_offset: float = 0.0
    vertical_distance: float = 99.0
    o_gaps: tuple[float, ...] = ()
    curled_counts: tuple[int, ...] = ()
    boxes: tuple[tuple[float, float, float, float], ...] = ()

    @property
    def both_close(self) -> bool:
        """True when two similarly sized, nearby hands are signing together."""
        return (
            self.count >= 2
            and self.center_distance <= 2.0
            and self.second_fraction >= 0.5 * self.largest_fraction
        )

    @property
    def both_o_hands(self) -> bool:
        """True for the two-handed TİD B: two nearby O hands side by side."""
        return (
            self.both_close
            and len(self.o_gaps) >= 2
            and len(self.curled_counts) >= 2
            and self.o_gaps[0] <= O_HAND_RATIO
            and self.o_gaps[1] <= O_HAND_RATIO
            and max(self.curled_counts[0], self.curled_counts[1]) >= 1
            # B is signed with the hands next to each other, not one above
            # the other.  A generous limit keeps tilted wrists working.
            and self.vertical_distance <= 0.75
        )

    @property
    def any_visible(self) -> bool:
        return self.count > 0


def _is_ascii(path: Path) -> bool:
    try:
        str(path).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def ascii_asset_path(asset: Path) -> Path:
    """Return a copy of *asset* whose full path is ASCII-only."""
    asset = Path(asset)
    if _is_ascii(asset):
        return asset

    candidates = [
        Path(tempfile.gettempdir()) / "tsl_hand_landmarker.task",
        Path(r"C:\Windows\Temp") / "tsl_hand_landmarker.task",
    ]
    target = next((path for path in candidates if _is_ascii(path)), candidates[0])
    try:
        if (
            not target.exists()
            or target.stat().st_size != asset.stat().st_size
            or target.stat().st_mtime < asset.stat().st_mtime
        ):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset, target)
        return target
    except OSError:
        return asset


class HandTracker:
    """Thin wrapper around MediaPipe's HandLandmarker (IMAGE mode)."""

    def __init__(
        self,
        asset: Path = DEFAULT_ASSET,
        *,
        max_side: int = 192,
        fallback_side: int = 160,
        min_detection_confidence: float = 0.20,
        robust_fallbacks: bool = True,
    ):
        self.enabled = False
        self.error: str | None = None
        self.max_side = int(max_side)
        self.fallback_side = min(self.max_side, int(fallback_side))
        self.robust_fallbacks = bool(robust_fallbacks)
        self._landmarker = None
        self._mp = None

        if not Path(asset).exists():
            self.error = f"hand model not found: {asset}"
            return

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(ascii_asset_path(Path(asset)))
                ),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_detection_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._mp = mp
            self.enabled = True
        except Exception as exc:  # pragma: no cover - depends on local install
            self.error = f"{type(exc).__name__}: {exc}"

    def _detect_at(self, roi_rgb: np.ndarray, side: int) -> HandInfo:
        empty = HandInfo()
        if not self.enabled or self._landmarker is None or self._mp is None:
            return empty
        if roi_rgb.size == 0:
            return empty

        height, width = roi_rgb.shape[:2]
        longest = max(height, width)
        if longest > side:
            scale = side / longest
            small = np.ascontiguousarray(
                cv2.resize(
                    roi_rgb,
                    (max(1, int(width * scale)), max(1, int(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            )
        else:
            small = np.ascontiguousarray(roi_rgb)

        try:
            image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB, data=small
            )
            result = self._landmarker.detect(image)
        except Exception as exc:  # pragma: no cover
            self.error = f"{type(exc).__name__}: {exc}"
            return empty

        hands = result.hand_landmarks
        if not hands:
            return empty

        boxes: list[tuple[float, float, float, float]] = []
        centers: list[tuple[float, float]] = []
        sizes: list[float] = []
        o_gaps: list[float] = []
        curled_counts: list[int] = []
        for landmarks in hands:
            xs = [point.x for point in landmarks]
            ys = [point.y for point in landmarks]
            x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
            y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
            boxes.append((x1, y1, x2, y2))
            centers.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))
            sizes.append(max(x2 - x1, y2 - y1))
            gap, curled = _hand_shape(landmarks)
            o_gaps.append(gap)
            curled_counts.append(curled)

        order = np.argsort(sizes)[::-1]
        boxes = [boxes[i] for i in order]
        centers = [centers[i] for i in order]
        sizes = [sizes[i] for i in order]
        o_gaps = [o_gaps[i] for i in order]
        curled_counts = [curled_counts[i] for i in order]

        distance = 99.0
        vertical = 99.0
        if len(centers) >= 2:
            mean_size = max(1e-6, (sizes[0] + sizes[1]) / 2.0)
            distance = float(
                np.hypot(
                    centers[0][0] - centers[1][0],
                    centers[0][1] - centers[1][1],
                )
                / mean_size
            )
            vertical = float(abs(centers[0][1] - centers[1][1]) / mean_size)
        center_offset = float(
            min(np.hypot(cx - 0.5, cy - 0.5) for cx, cy in centers)
        )

        return HandInfo(
            count=len(hands),
            largest_fraction=float(sizes[0]),
            second_fraction=float(sizes[1]) if len(sizes) > 1 else 0.0,
            center_distance=distance,
            center_offset=center_offset,
            vertical_distance=vertical,
            o_gaps=tuple(o_gaps),
            curled_counts=tuple(curled_counts),
            boxes=tuple(boxes),
        )

    def detect(self, roi_rgb: np.ndarray) -> HandInfo:
        """Detect hands in an RGB square crop and measure their size.

        ``largest_fraction`` is the longest side of the hand landmark box
        divided by the crop side, i.e. directly comparable with the guide box
        shown in the preview.  If the first pass finds nothing, a smaller
        image is tried: the landmarker is more sensitive to small or slightly
        blurry hands at a lower resolution.

        If the raw crop still shows no hand, enhanced copies are tried at the
        lower resolution: linear brightness stretch (normal, horizontal flip)
        and gamma-lifted shadows (normal, horizontal flip).  Measured on the
        user's dim live captures, raw detection found 0/10 A frames and 0/10 B
        frames; the fallbacks found 10/10 A frames and 9/10 B frames, while
        10/10 hand-free frames stayed at zero.  Flips only change the
        detector's view; sizes, distances and O-hand geometry are
        flip-invariant.

        Two further passes recover the last dim O/R/B frames: a saturation
        boost at 160 px and a 2-98 percentile contrast stretch at 256 px.
        Together they lifted live detection from 214/220 to 220/220 frames on
        the collected captures while all 10 hand-free frames stayed at zero.
        """
        info = self._detect_at(roi_rgb, self.max_side)
        if info.count == 0 and self.fallback_side < self.max_side:
            info = self._detect_at(roi_rgb, self.fallback_side)
        if info.count > 0 or not self.robust_fallbacks or not self.enabled:
            return info

        stretched = stretch_brightness(roi_rgb)
        lifted = lift_shadows(roi_rgb)
        candidates = (
            stretched,
            cv2.flip(stretched, 1),
            lifted,
            cv2.flip(lifted, 1),
        )
        for candidate in candidates:
            info = self._detect_at(
                np.ascontiguousarray(candidate), self.fallback_side
            )
            if info.count > 0:
                return info

        saturated = boost_saturation(roi_rgb)
        for candidate in (saturated, cv2.flip(saturated, 1)):
            info = self._detect_at(
                np.ascontiguousarray(candidate), self.fallback_side
            )
            if info.count > 0:
                return info

        contrasted = percentile_stretch(roi_rgb)
        for candidate in (contrasted, cv2.flip(contrasted, 1)):
            info = self._detect_at(np.ascontiguousarray(candidate), 256)
            if info.count > 0:
                return info
        return info
