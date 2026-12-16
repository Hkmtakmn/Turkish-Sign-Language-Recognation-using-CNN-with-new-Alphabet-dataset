"""Real-time Turkish Sign Language alphabet recognition with a webcam.

Usage (from the repository root):

    python realtime_demo\\webcam_demo.py
    python realtime_demo\\webcam_demo.py --camera 1 --roi 0.85
    python realtime_demo\\webcam_demo.py --image path\\to\\hand.jpg

Controls in the webcam window:
    q / ESC : quit
    s       : save the current frame to results/
    b       : save 10 frames of the current sign (for B diagnostics)
    c       : toggle the "what the model sees" preview
    h       : show the alphabet / B reference sheet
    + / -   : zoom the classified region in / out

The webcam loop runs at the camera frame rate.  Neural-network inference is
done in a background thread every ``--interval`` seconds (0.25 s by default),
so a weak CPU can keep a smooth preview instead of freezing for 1-2 seconds
per frame.

Accuracy tips:
* Keep the upper body / arms visible, like the training photos.  Do not fill
  the whole frame with only the palm.
* The green box is the region that is classified.  The dashed inner box shows
  the approximate hand size seen in the dataset (about 46% of the box).  Match
  your hand to the dashed box; if it is much smaller, move closer or press +
  a few times to zoom in.
* Predictions are made on the unmirrored camera frame.  The preview mirrors it
  only for a natural "selfie" view; use --no-mirror to disable that.
* TİD B is two-handed: both hands make an O shape (thumb tip and index tip
  touch) and are held side by side.  A one-handed flat B is a different sign
  and is not in this dataset.  The small "B referans" thumbnail in the corner
  and the h key show the expected shape.
* The classifier normalises the ROI brightness to the training-set mean, so a
  dim webcam no longer turns B into another letter.  Hand detection retries on
  the brightened ROI if the raw frame is too dark.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.dataset import find_class_root, load_model_info  # noqa: E402

try:
    from hand_tracker import HandInfo, HandTracker  # noqa: E402
except ImportError:  # when imported as realtime_demo.webcam_demo
    from realtime_demo.hand_tracker import HandInfo, HandTracker  # noqa: E402

# A tiny 64x64 model does not benefit from OpenCV's multi-threaded pool, and on
# a 2-core laptop those worker threads compete with TensorFlow and the UI.
cv2.setNumThreads(1)

WINDOW_NAME = "TSL Alfabe Tanima"
REFERENCE_WINDOW = "TSL Alfabesi - B: iki O eli yan yana"
# WINDOW_NORMAL alone can collapse to a tiny strip on scaled Windows
# displays (e.g. 1920x1080 at 125%).  OpenCV sizes are in logical units, so
# these give a readable preview (800x600) and a full reference sheet.
PREVIEW_WINDOW_SIZE = (800, 600)
REFERENCE_WINDOW_SIZE = (520, 622)

# Zoom levels, relative to the green ROI.  The dataset hand occupies roughly
# 46% of the frame.  These wide crops keep the arm/body context that the model
# was trained on; tight crops of only the hand are confidently wrong on some
# letters (e.g. U looks like I).  Users who sit farther away can press + to
# shrink the ROI instead of relying on aggressive crops.
SCALES = (1.0, 0.85, 0.70)
# Small translations handle a hand that is not perfectly centred.  The value
# is a fraction of the ROI side; 3/64 is about 4.7%, which stays inside the
# 10% margin around the 0.90 ROI.
SHIFT_RATIO = 3.0 / 64.0
GUIDE_RATIO = 0.46

# Mean luminance of the training images.  Webcams are often much darker; a
# linear brightness correction back to this mean restored ~99% validation
# accuracy on images darkened to 50% (the raw model dropped to ~63%).
DATASET_MEAN_LUMINANCE = 92.4

# How many hands each letter uses.  This was checked visually on the dataset:
# B, A, D, F, G, H, K, M, N, R, S, T and Z are two-handed; C, C-cedilla, E,
# I, L, O, P, U and V are one-handed.  The hand detector misses occluded
# hands, so these counts only softly re-weight ambiguous frames.
HAND_COUNTS = {
    "A": 2,
    "B": 2,
    "C": 1,
    "Ç": 1,
    "D": 2,
    "E": 1,
    "F": 2,
    "G": 2,
    "H": 2,
    "I": 1,
    "K": 2,
    "L": 1,
    "M": 2,
    "N": 2,
    "O": 1,
    "P": 1,
    "R": 2,
    "S": 2,
    "T": 2,
    "U": 1,
    "V": 1,
    "Z": 2,
}
MIN_HAND_FRACTION = 0.16
MAX_HAND_FRACTION = 0.95
MAX_HAND_OFFSET = 0.38

_FONT_CACHE: dict[int, ImageFont.ImageFont] = {}
_FONT_CANDIDATES = [
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf",
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "segoeui.ttf",
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "calibri.ttf",
]


@dataclass
class Prediction:
    serial: int
    frame_index: int
    letter: str
    confidence: float
    main_text: str
    main_color: tuple[int, int, int]
    top3: list[tuple[str, float]]
    preview: np.ndarray | None
    preview_scale: float
    inference_fps: float
    latency_ms: float
    uncertain: bool
    hand_count: int | None = None
    sub_text: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time TSL alphabet recognition demo"
    )
    parser.add_argument("--model", default="models/tsl_cnn.keras")
    parser.add_argument("--info", default="models/model_info.json")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--width", type=int, default=640, help="Requested camera width (default 640)."
    )
    parser.add_argument(
        "--height", type=int, default=480, help="Requested camera height (default 480)."
    )
    parser.add_argument(
        "--roi",
        type=float,
        default=0.90,
        help="Classified central square as a fraction of the shorter frame side "
        "(default 0.90; smaller values zoom in).",
    )
    parser.add_argument(
        "--roi-y",
        type=float,
        default=0.0,
        help="Shift the ROI vertically by this fraction of the frame height "
        "(positive = down, default 0).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.25,
        help="Seconds between two inference runs (default 0.25 = 4/s).",
    )
    parser.add_argument(
        "--ema",
        type=float,
        default=0.55,
        help="Temporal smoothing factor, 0-1 (default 0.55; larger = faster).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.35,
        help="Below this confidence the demo shows 'Kararsız' (default 0.35).",
    )
    parser.add_argument(
        "--min-margin",
        type=float,
        default=0.10,
        help="Required lead over the second letter before a prediction is "
        "accepted (default 0.10).  Raise it if similar letters are confused.",
    )
    parser.add_argument(
        "--confirm",
        type=int,
        default=2,
        help="Consecutive agreeing inferences needed before showing a new "
        "letter (default 2).",
    )
    parser.add_argument(
        "--hand-model",
        default="models/hand_landmarker.task",
        help="MediaPipe hand landmarker used to reject empty frames.",
    )
    parser.add_argument(
        "--no-hand-gate",
        action="store_true",
        help="Disable hand detection (letters can then appear on empty frames).",
    )
    parser.add_argument(
        "--no-auto-brightness",
        action="store_true",
        help="Do not normalise the ROI brightness to the training-set mean.",
    )
    parser.add_argument(
        "--no-b-guide",
        action="store_true",
        help="Hide the small B reference thumbnail in the corner.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="TensorFlow intra-op threads (1-4, default 1; leaves CPU for the UI).",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Do not mirror the preview.  Classification is always unmirrored.",
    )
    parser.add_argument(
        "--no-guide",
        action="store_true",
        help="Hide the dashed inner 'ideal hand size' guide.",
    )
    parser.add_argument("--image", help="Classify a single image instead of the webcam.")
    parser.add_argument("--image-ensemble", action="store_true",
                        help="Use the webcam multi-scale ensemble in image mode too.")
    parser.add_argument("--save", help="Output path in image mode.")
    parser.add_argument("--video", help="Read frames from a video file instead of a camera.")
    parser.add_argument("--record", help="Write the annotated preview to a video file.")
    parser.add_argument("--log-csv", help="Write every prediction to a CSV file.")
    parser.add_argument("--no-window", action="store_true",
                        help="Do not open an OpenCV window (benchmark/recording).")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Stop after N frames (0 = unlimited).")
    parser.add_argument("--fast", action="store_true",
                        help="Do not throttle video files to real time.")
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def get_font(size: int) -> ImageFont.ImageFont:
    if size not in _FONT_CACHE:
        font = None
        for candidate in _FONT_CANDIDATES:
            try:
                font = ImageFont.truetype(str(candidate), size)
                break
            except OSError:
                continue
        _FONT_CACHE[size] = font or ImageFont.load_default()
    return _FONT_CACHE[size]


def confidence_color(confidence: float) -> tuple[int, int, int]:
    if confidence >= 0.70:
        return (0, 220, 0)
    if confidence >= 0.45:
        return (255, 200, 0)
    return (255, 60, 60)


def center_square(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    side = min(height, width)
    x1 = (width - side) // 2
    y1 = (height - side) // 2
    return frame[y1 : y1 + side, x1 : x1 + side]


def roi_square(
    frame: np.ndarray, ratio: float, offset_y: float = 0.0
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Return a central square ROI and its (x1, y1, x2, y2) box."""
    height, width = frame.shape[:2]
    side = max(32, int(min(height, width) * ratio))
    side = min(side, min(height, width))
    x1 = (width - side) // 2
    center_y = height / 2 + offset_y * height
    y1 = int(round(center_y - side / 2))
    y1 = max(0, min(height - side, y1))
    return frame[y1 : y1 + side, x1 : x1 + side], (x1, y1, x1 + side, y1 + side)


def normalize_illumination(
    roi_rgb: np.ndarray, target: float = DATASET_MEAN_LUMINANCE
) -> np.ndarray:
    """Scale brightness so the ROI matches the training-set mean.

    The CNN was trained without colour/brightness augmentation.  A dark webcam
    frame makes it confuse especially B and N; linear scaling (not gamma)
    restores the original contrast and was measured to recover the clean
    validation accuracy even at 50% brightness.
    """
    if roi_rgb.size == 0:
        return roi_rgb
    mean = float(cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY).mean())
    if mean < 8.0 or mean > 247.0:
        return roi_rgb
    factor = min(3.0, max(0.5, target / mean))
    if abs(factor - 1.0) < 0.03:
        return roi_rgb
    return np.clip(roi_rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def inset_box(box: tuple[int, int, int, int], ratio: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    side = int(round((x2 - x1) * ratio))
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    h = side // 2
    return (cx - h, cy - h, cx + h, cy + h)


def top_k(probabilities: np.ndarray, classes: list[str], k: int = 3):
    order = np.argsort(probabilities)[::-1][:k]
    return [(classes[i], float(probabilities[i])) for i in order]


def imread_unicode(path: Path) -> np.ndarray:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise FileNotFoundError(f"Could not read image: {path}") from exc
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unsupported or corrupted image: {path}")
    return image


def imwrite_unicode(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extension = path.suffix or ".jpg"
    success, buffer = cv2.imencode(extension, image)
    if not success:
        raise RuntimeError(f"Could not encode image for: {path}")
    buffer.tofile(str(path))


def load_b_reference() -> np.ndarray | None:
    """Return an example image of the dataset B sign.

    The packaged asset is used first so the guide also works when the dataset
    is not downloaded.  The dataset is the fallback for a fresh checkout.
    """
    asset = REPO_ROOT / "assets" / "b_reference.png"
    if asset.exists():
        try:
            return imread_unicode(asset)
        except (OSError, ValueError):
            pass
    try:
        root = find_class_root(REPO_ROOT / "dataset")
    except FileNotFoundError:
        return None
    files = sorted((root / "B").glob("*.png")) if (root / "B").is_dir() else []
    if not files:
        return None
    try:
        return imread_unicode(files[0])
    except (OSError, ValueError):
        return None


def build_reference_sheet(classes: list[str]) -> np.ndarray | None:
    """Build a labelled contact sheet from one dataset image per letter.

    The large panel at the top removes the most common mistake: the TİD B is
    *two* O hands side by side, not a one-handed flat hand.  Users who make a
    different B get another letter back.
    """
    try:
        root = find_class_root(REPO_ROOT / "dataset")
    except FileNotFoundError:
        return None

    cell = 112
    label_height = 24
    columns = 6
    rows = (len(classes) + columns - 1) // columns
    panel_height = 212
    footer_height = 48
    canvas = np.full(
        (
            panel_height + rows * (cell + label_height) + footer_height,
            columns * cell,
            3,
        ),
        28,
        np.uint8,
    )

    b_reference = load_b_reference()
    if b_reference is not None:
        side = min(b_reference.shape[:2])
        thumb = cv2.resize(
            b_reference[:side, :side],
            (panel_height - 16, panel_height - 16),
            interpolation=cv2.INTER_AREA,
        )
        canvas[8 : 8 + thumb.shape[0], 8 : 8 + thumb.shape[1]] = thumb
        cv2.rectangle(
            canvas,
            (7, 7),
            (8 + thumb.shape[1], 8 + thumb.shape[0]),
            (0, 220, 255),
            2,
        )

    for index, name in enumerate(classes):
        directory = root / name
        files = sorted(directory.glob("*.png")) if directory.is_dir() else []
        if not files:
            continue
        path = files[len(files) // 2]
        image = imread_unicode(path)
        image = cv2.resize(image, (cell, cell), interpolation=cv2.INTER_AREA)
        row, col = divmod(index, columns)
        y = panel_height + row * (cell + label_height)
        x = col * cell
        canvas[y : y + cell, x : x + cell] = image
        if name == "B":
            cv2.rectangle(
                canvas, (x + 1, y + 1), (x + cell - 2, y + cell - 2), (0, 220, 255), 2
            )

    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    label_font = get_font(16)
    title_font = get_font(25)
    body_font = get_font(17)
    for index, name in enumerate(classes):
        row, col = divmod(index, columns)
        y = panel_height + row * (cell + label_height)
        x = col * cell
        draw.text((x + 4, y + cell + 2), name, font=label_font, fill=(235, 235, 235))

    text_x = panel_height + 8
    draw.text(
        (text_x, 12),
        "B — iki elle yapılır",
        font=title_font,
        fill=(0, 220, 255),
    )
    lines = [
        "Başparmak ve işaret parmağı birleşik (O eli).",
        "İki el yan yana; parmak sırtları kameraya dönük.",
        "Tek elli düz B bu veri setinde yoktur.",
        "Diğer harfler aşağıda; B turuncu çerçeveli.",
        "İki elli harfler: A B D F G H K M N R S T Z",
    ]
    for line_index, line in enumerate(lines):
        draw.text(
            (text_x, 52 + line_index * 28),
            line,
            font=body_font,
            fill=(225, 225, 225) if line_index != 2 else (255, 190, 80),
        )

    footer_y = panel_height + rows * (cell + label_height) + 4
    draw.text(
        (6, footer_y),
        "Veri seti: 30 gönüllü, 27.064 görsel. B sınıfı: 1.510 görsel.",
        font=body_font,
        fill=(200, 200, 200),
    )
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def draw_dashed_rect(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash: int = 9,
) -> None:
    x1, y1, x2, y2 = box
    for x in range(x1, x2, dash * 2):
        cv2.line(frame, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(frame, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(frame, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(frame, (x2, y), (x2, min(y + dash, y2)), color, thickness)


def mirror_box(box: tuple[int, int, int, int], width: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (width - x2, y1, width - x1, y2)


_OVERLAY_KEY: tuple | None = None
_OVERLAY_ARRAY: np.ndarray | None = None
_OVERLAY_BOXES: list[tuple[int, int, int, int]] = []


def _merge_boxes(
    boxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        result: list[tuple[int, int, int, int]] = []
        for x1, y1, x2, y2 in merged:
            for index, (ox1, oy1, ox2, oy2) in enumerate(result):
                if not (x2 <= ox1 or ox2 <= x1 or y2 <= oy1 or oy2 <= y1):
                    result[index] = (
                        min(x1, ox1),
                        min(y1, oy1),
                        max(x2, ox2),
                        max(y2, oy2),
                    )
                    changed = True
                    break
            else:
                result.append((x1, y1, x2, y2))
        merged = result
    return merged


def _text_overlay(
    width: int,
    height: int,
    *,
    main_text: str,
    main_color: tuple[int, int, int],
    sub_text: str | None,
    top3: list[tuple[str, float]],
    help_text: str | None,
    inset_label: str | None,
    inset_x: int,
    inset_y: int,
    inset_size: int,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Render (and cache) the text layer as an RGBA image.

    Re-rendering TrueType text with strokes takes ~25 ms on this CPU.  The
    text changes only a few times per second, so the layer is cached and only
    the small text bounding boxes are alpha-composited onto each camera frame.
    """
    global _OVERLAY_KEY, _OVERLAY_ARRAY, _OVERLAY_BOXES

    key = (
        width,
        height,
        main_text,
        main_color,
        sub_text,
        tuple((name, round(probability, 3)) for name, probability in top3),
        help_text,
        inset_label,
        inset_x,
        inset_y,
        inset_size,
    )
    if key == _OVERLAY_KEY and _OVERLAY_ARRAY is not None:
        return _OVERLAY_ARRAY, _OVERLAY_BOXES

    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    boxes: list[tuple[int, int, int, int]] = []

    def add_text(
        position: tuple[int, int],
        text: str,
        *,
        font: ImageFont.ImageFont,
        fill: tuple[int, int, int],
        anchor: str | None = None,
        stroke_width: int = 2,
    ) -> None:
        draw.text(
            position,
            text,
            font=font,
            fill=fill,
            anchor=anchor,
            stroke_width=stroke_width,
            stroke_fill=(0, 0, 0),
        )
        bbox = draw.textbbox(
            position,
            text,
            font=font,
            anchor=anchor,
            stroke_width=stroke_width,
        )
        boxes.append(
            (
                max(0, bbox[0] - 2),
                max(0, bbox[1] - 2),
                min(width, bbox[2] + 2),
                min(height, bbox[3] + 2),
            )
        )

    pad = max(4, int(height * 0.02))
    main_size = max(16, min(96, int(height * 0.10)))
    small_size = max(10, min(30, int(height * 0.032)))
    tiny_size = max(9, min(24, int(height * 0.027)))

    main_y = pad + max(10, int(height * 0.05))
    add_text(
        (width // 2, main_y),
        main_text,
        font=get_font(main_size),
        fill=main_color,
        anchor="ma",
        stroke_width=3,
    )
    if sub_text:
        add_text(
            (width // 2, main_y + main_size + 2),
            sub_text,
            font=get_font(small_size),
            fill=(240, 240, 240),
            anchor="ma",
            stroke_width=2,
        )

    line_height = small_size + 4
    start_y = (
        height
        - pad
        - line_height * len(top3)
        - max(4, int(height * 0.03))
    )
    for index, (name, probability) in enumerate(top3):
        add_text(
            (pad, start_y + index * line_height),
            f"{name}: {probability * 100:.1f}%",
            font=get_font(small_size),
            fill=(255, 255, 255),
        )

    if inset_label:
        add_text(
            (inset_x, inset_y + inset_size + 2),
            inset_label,
            font=get_font(tiny_size),
            fill=(220, 220, 220),
        )

    if help_text:
        add_text(
            (width - pad, height - pad),
            help_text,
            font=get_font(tiny_size),
            fill=(230, 230, 230),
            anchor="rd",
        )

    _OVERLAY_KEY = key
    _OVERLAY_ARRAY = np.asarray(image)
    _OVERLAY_BOXES = _merge_boxes(
        [box for box in boxes if box[2] > box[0] and box[3] > box[1]]
    )
    return _OVERLAY_ARRAY, _OVERLAY_BOXES


def annotate(
    frame: np.ndarray,
    *,
    prediction: Prediction | None,
    roi_box: tuple[int, int, int, int] | None,
    guide_box: tuple[int, int, int, int] | None,
    fps: float | None,
    mirror: bool = True,
    show_preview: bool = True,
    b_reference: np.ndarray | None = None,
    help_text: str | None = (
        "q: çıkış  s: kaydet  b: B kareleri  c: önizleme  h: alfabe  +/-: zoom"
    ),
) -> np.ndarray:
    height, width = frame.shape[:2]
    if mirror:
        frame = cv2.flip(frame, 1)

    if roi_box is not None:
        box = mirror_box(roi_box, width) if mirror else roi_box
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 210, 0), 2)
    if guide_box is not None:
        box = mirror_box(guide_box, width) if mirror else guide_box
        draw_dashed_rect(frame, box, (150, 255, 150), 1)
        cv2.putText(
            frame,
            "ideal",
            (box[0] + 4, box[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (150, 255, 150),
            1,
            cv2.LINE_AA,
        )

    pad = max(4, int(height * 0.02))
    inset_size = max(64, min(112, int(height * 0.19)))
    inset_x = width - inset_size - pad
    inset_y = pad + max(22, int(height * 0.045))
    preview_visible = (
        prediction is not None and prediction.preview is not None and show_preview
    )
    if preview_visible:
        preview = cv2.cvtColor(prediction.preview, cv2.COLOR_RGB2BGR)
        preview = cv2.resize(
            preview, (inset_size, inset_size), interpolation=cv2.INTER_NEAREST
        )
        frame[inset_y : inset_y + inset_size, inset_x : inset_x + inset_size] = preview
        cv2.rectangle(
            frame,
            (inset_x - 1, inset_y - 1),
            (inset_x + inset_size, inset_y + inset_size),
            (0, 210, 0),
            2,
        )

    if b_reference is not None:
        guide_size = max(56, min(96, int(height * 0.16)))
        guide_x = width - guide_size - pad
        guide_y = inset_y + (inset_size + 6 if preview_visible else 0)
        if guide_y + guide_size + 18 < height - pad - 18:
            source_side = min(b_reference.shape[:2])
            thumb = cv2.resize(
                b_reference[:source_side, :source_side],
                (guide_size, guide_size),
                interpolation=cv2.INTER_AREA,
            )
            frame[guide_y : guide_y + guide_size, guide_x : guide_x + guide_size] = thumb
            cv2.rectangle(
                frame,
                (guide_x - 1, guide_y - 1),
                (guide_x + guide_size, guide_y + guide_size),
                (0, 220, 255),
                2,
            )
            cv2.putText(
                frame,
                "B referans",
                (guide_x, guide_y + guide_size + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )

    if prediction is None:
        main_text = "Model hazırlanıyor..."
        main_color = (210, 210, 210)
        sub_text = None
        top3: list[tuple[str, float]] = []
    else:
        main_text = prediction.main_text
        main_color = prediction.main_color
        sub_text = prediction.sub_text
        top3 = prediction.top3

    stats = []
    if fps is not None:
        stats.append(f"{fps:.0f} FPS")
        if prediction is not None:
            if prediction.hand_count is not None:
                stats.append(f"{prediction.hand_count} el")
            stats.append(f"{prediction.inference_fps:.1f}/sn")
            stats.append(f"{prediction.latency_ms:.0f} ms")
    stats_text = "  |  ".join(stats)

    inset_label = None
    if prediction is not None and prediction.preview is not None and show_preview:
        inset_label = f"model x{prediction.preview_scale:.2f}"

    overlay, boxes = _text_overlay(
        width,
        height,
        main_text=main_text,
        main_color=main_color,
        sub_text=sub_text,
        top3=top3,
        help_text=help_text,
        inset_label=inset_label,
        inset_x=inset_x,
        inset_y=inset_y,
        inset_size=inset_size,
    )
    for bx1, by1, bx2, by2 in boxes:
        patch = overlay[by1:by2, bx1:bx2]
        if patch.size == 0:
            continue
        alpha = patch[..., 3:4].astype(np.float32) * (1.0 / 255.0)
        rgb = patch[..., :3][..., ::-1].astype(np.float32)
        frame[by1:by2, bx1:bx2] = (
            frame[by1:by2, bx1:bx2].astype(np.float32) * (1.0 - alpha)
            + rgb * alpha
        ).astype(np.uint8)

    if stats_text:
        # Draw the live FPS/latency line separately: it changes continuously and
        # would otherwise invalidate the cached text layer on every frame.
        font_scale = max(0.34, min(0.55, height / 1250.0))
        origin = (pad, pad + max(10, int(height * 0.026)))
        cv2.putText(
            frame,
            stats_text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            stats_text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return frame


class Classifier:
    """Model + multi-scale webcam preprocessing."""

    def __init__(
        self,
        model,
        classes: list[str],
        image_size: tuple[int, int],
        *,
        auto_brightness: bool = True,
    ):
        self.model = model
        self.classes = classes
        self.image_size = image_size
        self.auto_brightness = auto_brightness
        # A traced graph runs the whole forward pass in C++ and releases the
        # GIL for longer stretches.  Without this, the UI thread's Python work
        # can slow eager inference by 5x on a 2-core laptop.
        self._infer = tf.function(
            lambda batch: self.model(batch, training=False),
            input_signature=[
                tf.TensorSpec(
                    [None, image_size[0], image_size[1], 3], tf.float32
                )
            ],
        )

    def warmup(self) -> None:
        crop_count = len(SCALES) + 4
        dummy = np.full((crop_count,) + self.image_size + (3,), 114, np.float32)
        for _ in range(2):
            self.predict_batch(dummy)

    def roi_rgb_for_frame(
        self, frame_bgr: np.ndarray, roi_ratio: float, roi_offset_y: float
    ) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        roi, _ = roi_square(rgb, roi_ratio, roi_offset_y)
        # Hand detection is deliberately done on the raw ROI: MediaPipe is
        # trained on natural images and darkening/brightening can make it miss
        # a hand (observed on the H class).  Only the classifier gets the
        # brightness-normalised copy, inside crops_for_roi().
        return np.ascontiguousarray(roi)

    def crops_for_roi(self, roi_rgb: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        if self.auto_brightness:
            roi_rgb = normalize_illumination(roi_rgb)
        side = roi_rgb.shape[0]
        shift = max(1, int(round(side * SHIFT_RATIO)))
        # Shifted crops need a little extra border; the real webcam frame has a
        # 10% margin around the 0.90 ROI, so reflecting only touches that margin.
        padded = cv2.copyMakeBorder(
            roi_rgb, shift, shift, shift, shift, cv2.BORDER_REFLECT_101
        )
        configs = [(ratio, 0, 0) for ratio in SCALES]
        configs += [
            (1.0, shift, 0),
            (1.0, -shift, 0),
            (1.0, 0, shift),
            (1.0, 0, -shift),
        ]

        crops = []
        for ratio, dx, dy in configs:
            crop_side = max(8, int(round(side * ratio)))
            cx = shift + side // 2 + dx
            cy = shift + side // 2 + dy
            x1 = cx - crop_side // 2
            y1 = cy - crop_side // 2
            crop = padded[y1 : y1 + crop_side, x1 : x1 + crop_side]
            crop = cv2.resize(crop, self.image_size, interpolation=cv2.INTER_AREA)
            crops.append(crop)
        return np.stack(crops).astype(np.float32), crops

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        tensor = tf.convert_to_tensor(batch, dtype=tf.float32)
        return np.asarray(self._infer(tensor), dtype=np.float32)

    def predict_roi(
        self, roi_rgb: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        batch, crops = self.crops_for_roi(roi_rgb)
        started = time.perf_counter()
        probabilities = self.predict_batch(batch)
        latency_ms = (time.perf_counter() - started) * 1000.0

        max_probabilities = probabilities.max(axis=1)
        weights = np.square(max_probabilities)
        combined = (probabilities * weights[:, None]).sum(axis=0) / weights.sum()
        best = int(np.argmax(max_probabilities))
        best_scale = float(SCALES[best]) if best < len(SCALES) else 1.0
        return combined, crops[best], best_scale, latency_ms

    def predict_frame(
        self, frame_bgr: np.ndarray, roi_ratio: float, roi_offset_y: float
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        roi_rgb = self.roi_rgb_for_frame(frame_bgr, roi_ratio, roi_offset_y)
        return self.predict_roi(roi_rgb)


class AsyncClassifier:
    """Runs inference in a worker thread and always uses the newest frame."""

    def __init__(
        self,
        classifier: Classifier,
        classes: list[str],
        *,
        interval: float,
        ema: float,
        min_confidence: float,
        min_margin: float,
        confirm: int,
        roi_ratio: float,
        roi_offset_y: float,
        hand_tracker: HandTracker | None = None,
        verbose: bool = False,
    ):
        self.classifier = classifier
        self.classes = classes
        self.interval = max(0.0, float(interval))
        self.ema = min(1.0, max(0.01, float(ema)))
        self.min_confidence = min(1.0, max(0.0, float(min_confidence)))
        self.min_margin = min(1.0, max(0.0, float(min_margin)))
        self.confirm = max(1, int(confirm))
        self.roi_ratio = roi_ratio
        self.roi_offset_y = roi_offset_y
        self.hand_tracker = hand_tracker
        self.verbose = verbose
        self.b_index = classes.index("B") if "B" in classes else None

        self._missing_hands = 0
        self._letter_counts: dict[str, int] = {}
        self._letter_frames: dict[str, int] = {}
        self._run_letter: str | None = None
        self._run_length = 0
        self._max_run_letter: str | None = None
        self._max_run = 0

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_index = 0
        self._sequence = 0
        self._prediction: Prediction | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="tsl-inference", daemon=True
        )
        self.error: Exception | None = None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)

    def submit(self, frame: np.ndarray, frame_index: int) -> None:
        with self._lock:
            self._frame = frame.copy()
            self._frame_index = frame_index
            self._sequence += 1

    def latest(self) -> Prediction | None:
        with self._lock:
            return self._prediction

    def summary(
        self,
    ) -> tuple[dict[str, int], dict[str, int], str | None, int]:
        """Return per-letter counts, displayed frames, longest streak and letter."""
        with self._lock:
            return (
                dict(self._letter_counts),
                dict(self._letter_frames),
                self._max_run_letter,
                self._max_run,
            )

    def _adjust_for_hands(
        self, probabilities: np.ndarray, hand: HandInfo | None
    ) -> np.ndarray:
        """Soften the model output with the number of hands actually visible."""
        if hand is None or hand.count == 0:
            return probabilities
        if hand.count >= 2 and hand.both_close:
            factors = np.asarray(
                [
                    1.35 if HAND_COUNTS.get(name) == 2 else 0.70
                    for name in self.classes
                ],
                dtype=np.float32,
            )
        elif hand.count == 1:
            factors = np.asarray(
                [
                    1.05 if HAND_COUNTS.get(name) == 1 else 0.95
                    for name in self.classes
                ],
                dtype=np.float32,
            )
        else:
            return probabilities

        adjusted = probabilities * factors
        total = float(adjusted.sum())
        return adjusted / total if total > 0 else probabilities

    def _run(self) -> None:
        smoothed: np.ndarray | None = None
        candidate: str | None = None
        candidate_streak = 0
        committed: str | None = None
        committed_confidence = 0.0
        unstable = 0
        previous_signature: tuple[str, str] | None = None
        last_sequence = -1
        last_start = 0.0
        serial = 0
        inference_times: deque[float] = deque(maxlen=8)

        while not self._stop.is_set():
            now = time.perf_counter()
            if now - last_start < self.interval:
                self._stop.wait(min(0.02, self.interval - (now - last_start)))
                continue

            with self._lock:
                frame = self._frame
                frame_index = self._frame_index
                sequence = self._sequence
            if frame is None or sequence == last_sequence:
                self._stop.wait(0.02)
                continue

            last_sequence = sequence
            last_start = time.perf_counter()
            try:
                roi_rgb = self.classifier.roi_rgb_for_frame(
                    frame, self.roi_ratio, self.roi_offset_y
                )
                hand = None
                if self.hand_tracker is not None and self.hand_tracker.enabled:
                    hand = self.hand_tracker.detect(roi_rgb)
                    if (
                        hand.count == 0
                        and self.classifier.auto_brightness
                    ):
                        # Very dim webcams can hide the hand from MediaPipe.
                        # Retry on the brightened copy; the classifier already
                        # uses it, so both stages see the same image.
                        brightened = normalize_illumination(roi_rgb)
                        if brightened is not roi_rgb:
                            fallback = self.hand_tracker.detect(brightened)
                            if fallback.count > 0:
                                hand = fallback
                combined, preview, scale, latency_ms = self.classifier.predict_roi(
                    roi_rgb
                )
            except Exception as exc:  # pragma: no cover
                self.error = exc
                print(f"Inference error: {exc}", file=sys.stderr)
                return

            hand_count = hand.count if hand is not None else None
            frame_state = "ok"
            if hand is not None:
                if hand.count == 0:
                    self._missing_hands += 1
                    if self._missing_hands >= 2 or committed is None:
                        frame_state = "no_hand"
                    else:
                        # A single missed detection should not make the label
                        # flicker; hold the previous letter for one cycle.
                        frame_state = "hold"
                else:
                    self._missing_hands = 0
                    if hand.largest_fraction < MIN_HAND_FRACTION:
                        frame_state = "too_small"
                    elif hand.largest_fraction > MAX_HAND_FRACTION:
                        frame_state = "too_big"
                    elif hand.center_offset > MAX_HAND_OFFSET:
                        frame_state = "off_center"

            display_letter = "?"
            display_confidence = 0.0
            display_text = "Kararsız"
            display_color = (200, 200, 200)
            display_sub: str | None = None
            display_top3: list[tuple[str, float]] = []
            display_uncertain = True

            if frame_state == "ok":
                adjusted = self._adjust_for_hands(combined, hand)
                if (
                    hand is not None
                    and hand.both_o_hands
                    and self.b_index is not None
                ):
                    # The landmark geometry is highly specific to TİD B: two
                    # nearby O hands side by side.  It fired on 17/24 B
                    # validation images and only 2 non-B images.  Use it as a
                    # prior, not a hard override, so the CNN still decides.
                    adjusted = adjusted.copy()
                    adjusted[self.b_index] = max(
                        adjusted[self.b_index] * 4.0, 0.35
                    )
                    adjusted /= adjusted.sum()
                if smoothed is None:
                    smoothed = adjusted
                else:
                    smoothed = self.ema * adjusted + (1.0 - self.ema) * smoothed

                order = np.argsort(smoothed)[::-1]
                top1 = int(order[0])
                p1 = float(smoothed[top1])
                p2 = float(smoothed[order[1]]) if len(order) > 1 else 0.0
                acceptable = (
                    p1 >= self.min_confidence and (p1 - p2) >= self.min_margin
                )

                if acceptable:
                    new_candidate = self.classes[top1]
                    if new_candidate == candidate:
                        candidate_streak += 1
                    else:
                        candidate = new_candidate
                        candidate_streak = 1
                    if candidate_streak >= self.confirm:
                        if committed != candidate:
                            committed = candidate
                            with self._lock:
                                self._letter_counts[committed] = (
                                    self._letter_counts.get(committed, 0) + 1
                                )
                        committed_confidence = p1
                        unstable = 0
                else:
                    candidate = None
                    candidate_streak = 0
                    unstable += 1
                    if unstable >= 2:
                        committed = None
                        committed_confidence = 0.0

                display_top3 = top_k(smoothed, self.classes)
                if committed is not None:
                    display_letter = committed
                    if self.classes[top1] == committed:
                        committed_confidence = p1
                    display_confidence = committed_confidence
                    display_text = (
                        f"{display_letter}   {display_confidence * 100:.0f}%"
                    )
                    display_color = confidence_color(display_confidence)
                    display_uncertain = False
                    if hand_count is not None:
                        if (
                            HAND_COUNTS.get(display_letter) == 2
                            and hand_count < 2
                        ):
                            # Informational, not an error: joined two-hand signs
                            # such as B are sometimes detected as a single hand.
                            display_sub = "iki elle yapılır"
                        elif (
                            HAND_COUNTS.get(display_letter) == 1
                            and hand_count >= 2
                            and hand is not None
                            and hand.both_close
                        ):
                            display_sub = "tek el yeterli"
                else:
                    display_confidence = p1
                    display_text = "Kararsız"
                    display_sub = "Elinizi sabit tutun"

                if (
                    hand is not None
                    and hand.both_o_hands
                    and display_letter != "B"
                ):
                    display_sub = "B: iki O eli yan yana"

            elif frame_state == "hold" and committed is not None:
                display_letter = committed
                display_confidence = committed_confidence
                display_text = f"{display_letter}   {display_confidence * 100:.0f}%"
                display_color = confidence_color(display_confidence)
                display_uncertain = False
                if smoothed is not None:
                    display_top3 = top_k(smoothed, self.classes)
            else:
                # No hand, or a hand far outside the size range the model was
                # trained on.  Clear the temporal state so stale letters cannot
                # leak into the next sign.
                smoothed = None
                candidate = None
                candidate_streak = 0
                committed = None
                committed_confidence = 0.0
                unstable = 0
                if frame_state == "too_small":
                    display_text = "Eller çok küçük"
                    display_color = (255, 200, 0)
                    display_sub = "Yaklaşın veya + ile yakınlaştırın"
                elif frame_state == "too_big":
                    display_text = "Eller çok büyük"
                    display_color = (255, 200, 0)
                    display_sub = "Uzaklaşın veya - ile uzaklaştırın"
                elif frame_state == "off_center":
                    display_text = "Elleri ortaya alın"
                    display_color = (255, 200, 0)
                    display_sub = "Yeşil kutunun ortasındaki kesikli alana gelin"
                else:
                    display_text = "El yok"
                    display_color = (200, 200, 200)
                    display_sub = "Elleri kameraya gösterin"

            if display_letter != "?":
                with self._lock:
                    self._letter_frames[display_letter] = (
                        self._letter_frames.get(display_letter, 0) + 1
                    )
                    if display_letter == self._run_letter:
                        self._run_length += 1
                    else:
                        self._run_letter = display_letter
                        self._run_length = 1
                    if self._run_length > self._max_run:
                        self._max_run = self._run_length
                        self._max_run_letter = display_letter
            else:
                self._run_letter = None
                self._run_length = 0

            inference_times.append(last_start)
            if len(inference_times) >= 2:
                span = inference_times[-1] - inference_times[0]
                inference_fps = (len(inference_times) - 1) / span if span > 0 else 0.0
            else:
                inference_fps = 0.0

            serial += 1
            prediction = Prediction(
                serial=serial,
                frame_index=frame_index,
                letter=display_letter,
                confidence=display_confidence,
                main_text=display_text,
                main_color=display_color,
                top3=display_top3,
                preview=preview,
                preview_scale=scale,
                inference_fps=inference_fps,
                latency_ms=latency_ms,
                uncertain=display_uncertain,
                hand_count=hand_count,
                sub_text=display_sub,
            )
            with self._lock:
                self._prediction = prediction

            signature = (
                ("letter", display_letter)
                if display_letter != "?"
                else ("state", display_text)
            )
            if signature != previous_signature:
                if display_letter == "?":
                    print(f"Tahmin: {display_text.lower()}")
                else:
                    hands = f" [{hand_count} el]" if hand_count is not None else ""
                    print(
                        f"Tahmin: {display_letter}"
                        f" ({display_confidence * 100:.1f}%){hands}"
                    )
                previous_signature = signature


def load_model_and_info(args: argparse.Namespace):
    model_path = resolve(args.model)
    info_path = resolve(args.info)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Train it first: python training\\train.py"
        )
    if not info_path.exists():
        raise FileNotFoundError(
            f"Model info not found: {info_path}\n"
            "It is created automatically by training\\train.py."
        )

    info = load_model_info(info_path)
    classes = info["class_names"]
    image_size = tuple(int(v) for v in info["image_size"])
    print(f"Model yükleniyor: {model_path.name} ...")
    model = tf.keras.models.load_model(model_path, compile=False)
    output_classes = int(model.output_shape[-1])
    if output_classes != len(classes):
        raise ValueError(
            f"Model predicts {output_classes} classes but model_info.json "
            f"lists {len(classes)}. Retrain to regenerate both files."
        )
    return model, classes, image_size


def run_image(args: argparse.Namespace) -> int:
    model, classes, image_size = load_model_and_info(args)
    image_path = resolve(args.image)
    frame = imread_unicode(image_path)

    classifier = Classifier(
        model, classes, image_size, auto_brightness=not args.no_auto_brightness
    )
    classifier.warmup()
    if args.image_ensemble:
        probabilities, preview, scale, latency_ms = classifier.predict_frame(
            frame, float(np.clip(args.roi, 0.2, 1.0)), float(np.clip(args.roi_y, -0.5, 0.5))
        )
        print(f"Ensemble   : {latency_ms:.0f} ms (best scale x{scale:.2f})")
    else:
        crop = center_square(frame)
        resized = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        if not args.no_auto_brightness:
            resized = normalize_illumination(resized)
        resized = cv2.resize(resized, image_size, interpolation=cv2.INTER_AREA)
        # Batch of 2 avoids a pathological batch=1 slowdown on this CPU.
        batch = np.stack([resized, resized]).astype(np.float32)
        probabilities = classifier.predict_batch(batch)[0]
        preview = None
        scale = 1.0

    order = np.argsort(probabilities)[::-1]
    letter = classes[order[0]]
    confidence = float(probabilities[order[0]])
    print(f"Image      : {image_path}")
    print(f"Prediction : {letter} ({confidence * 100:.1f}%)")
    for index in order[:5]:
        print(f"  {classes[index]:>4}: {probabilities[index] * 100:6.2f}%")

    save_path = resolve(args.save) if args.save else REPO_ROOT / "results" / "prediction.jpg"
    display = frame.copy()
    shortest = min(display.shape[:2])
    if shortest < 384:  # upscale tiny inputs so the overlay stays readable
        scale_factor = 384 / shortest
        display = cv2.resize(
            display, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC
        )

    top3 = [(classes[i], float(probabilities[i])) for i in order[:3]]
    prediction = Prediction(
        serial=1,
        frame_index=0,
        letter=letter,
        confidence=confidence,
        main_text=f"{letter}   {confidence * 100:.0f}%",
        main_color=confidence_color(confidence),
        top3=top3,
        preview=preview,
        preview_scale=scale,
        inference_fps=0.0,
        latency_ms=0.0,
        uncertain=False,
    )
    annotated = annotate(
        display,
        prediction=prediction,
        roi_box=None,
        guide_box=None,
        fps=None,
        mirror=False,
        show_preview=False,
        help_text=None,
    )
    imwrite_unicode(save_path, annotated)
    print(f"Saved      : {save_path}")
    return 0


def open_camera(index: int):
    if sys.platform.startswith("win"):
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if capture.isOpened():
            return capture
        capture.release()
    return cv2.VideoCapture(index)


def open_source(args: argparse.Namespace):
    if args.video:
        path = resolve(args.video)
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            print(f"Could not open video: {path}", file=sys.stderr)
            return None, None
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps < 1 or fps > 240:
            fps = 30.0
        return capture, float(fps)

    capture = open_camera(int(args.camera))
    if not capture.isOpened():
        print(
            "Could not open the webcam.\n"
            "- Check that no other application (Teams, Zoom, Camera) is using it.\n"
            "- Try another index: --camera 1\n"
            "- Check Windows Settings > Privacy > Camera permissions.",
            file=sys.stderr,
        )
        return None, None
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(args.width))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(args.height))
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture, None


def run_webcam(args: argparse.Namespace) -> int:
    model, classes, image_size = load_model_and_info(args)
    classifier = Classifier(
        model, classes, image_size, auto_brightness=not args.no_auto_brightness
    )

    print("Model ısıtılıyor...")
    classifier.warmup()
    print("Model hazır. Tahminler arka planda çalışıyor.")

    capture, source_fps = open_source(args)
    if capture is None:
        return 1

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    print(f"Source: {width}x{height}" + (f" @ {source_fps:.0f} FPS" if source_fps else ""))

    roi_ratio = float(np.clip(args.roi, 0.2, 1.0))
    roi_offset_y = float(np.clip(args.roi_y, -0.5, 0.5))

    hand_tracker = None
    if args.no_hand_gate:
        print("El algılama kapalı; boş kareler filtrelenmeyecek.")
    else:
        print("El algılama hazırlanıyor...")
        hand_tracker = HandTracker(resolve(args.hand_model))
        if hand_tracker.enabled:
            print("El algılama aktif (boş kareler filtrelenir).")
        else:
            print(
                f"Uyarı: el algılama açılamadı ({hand_tracker.error}). "
                "Filtre olmadan devam ediliyor.",
                file=sys.stderr,
            )
            hand_tracker = None

    worker = AsyncClassifier(
        classifier,
        classes,
        interval=args.interval,
        ema=args.ema,
        min_confidence=args.min_confidence,
        min_margin=args.min_margin,
        confirm=args.confirm,
        roi_ratio=roi_ratio,
        roi_offset_y=roi_offset_y,
        hand_tracker=hand_tracker,
        verbose=args.no_window,
    )

    csv_file = None
    csv_writer = None
    if args.log_csv:
        csv_path = resolve(args.log_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            [
                "frame",
                "time",
                "letter",
                "confidence",
                "inference_fps",
                "latency_ms",
                "hands",
            ]
        )

    writer = None
    record_path = resolve(args.record) if args.record else None
    if record_path is not None:
        record_path.parent.mkdir(parents=True, exist_ok=True)

    b_reference = None if args.no_b_guide else load_b_reference()
    if b_reference is not None and not args.no_b_guide:
        print(
            "B referansı: iki el, başparmak+işaret O şeklinde, eller yan yana."
        )

    viewer = not args.no_window
    if viewer:
        print("Webcam started. Press q or ESC in the window to quit.")
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    worker.start()
    failed_reads = 0
    frame_index = 0
    started = time.perf_counter()
    display_fps: float | None = None
    last_frame_time = started
    last_written_serial = 0
    next_video_time = started
    last_log_time = started
    show_preview = True
    preview_sized = False
    reference_sheet: np.ndarray | None = None
    show_reference = False
    capture_dir: Path | None = None
    capture_until = 0.0
    capture_saved = 0
    last_capture_serial = -1
    exit_code = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                failed_reads += 1
                if args.video and failed_reads > 3:
                    break
                if failed_reads > 30:
                    print("Webcam stopped sending frames.", file=sys.stderr)
                    exit_code = 1
                    break
                continue
            failed_reads = 0
            frame_index += 1
            if frame.shape[1] != width or frame.shape[0] != height:
                width, height = frame.shape[1], frame.shape[0]

            worker.submit(frame, frame_index)
            prediction = worker.latest()

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - last_frame_time, 1e-6)
            display_fps = (
                instant_fps
                if display_fps is None
                else 0.9 * display_fps + 0.1 * instant_fps
            )
            last_frame_time = now

            _, roi_box = roi_square(frame, roi_ratio, roi_offset_y)
            guide_box = None if args.no_guide else inset_box(roi_box, GUIDE_RATIO)
            display = annotate(
                frame,
                prediction=prediction,
                roi_box=roi_box,
                guide_box=guide_box,
                fps=display_fps,
                mirror=not args.no_mirror,
                show_preview=show_preview,
                b_reference=b_reference,
            )

            if record_path is not None:
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                    writer = cv2.VideoWriter(
                        str(record_path),
                        fourcc,
                        source_fps or 30.0,
                        (display.shape[1], display.shape[0]),
                    )
                    if not writer.isOpened():
                        print(
                            f"Could not open video writer: {record_path}",
                            file=sys.stderr,
                        )
                        writer = None
                        record_path = None
                    else:
                        print(f"Recording: {record_path}")
                if writer is not None:
                    writer.write(display)

            if prediction is not None and prediction.serial != last_written_serial:
                last_written_serial = prediction.serial
                if csv_writer is not None:
                    csv_writer.writerow(
                        [
                            prediction.frame_index,
                            f"{time.time():.3f}",
                            prediction.letter,
                            f"{prediction.confidence:.4f}",
                            f"{prediction.inference_fps:.2f}",
                            f"{prediction.latency_ms:.1f}",
                            "" if prediction.hand_count is None else prediction.hand_count,
                        ]
                    )
                if (
                    capture_dir is not None
                    and capture_saved < 10
                    and time.time() < capture_until
                    and prediction.serial != last_capture_serial
                ):
                    last_capture_serial = prediction.serial
                    index = capture_saved
                    imwrite_unicode(capture_dir / f"frame_{index:02d}.jpg", frame)
                    _, capture_box = roi_square(frame, roi_ratio, roi_offset_y)
                    x1, y1, x2, y2 = capture_box
                    imwrite_unicode(
                        capture_dir / f"roi_{index:02d}.jpg",
                        frame[y1:y2, x1:x2],
                    )
                    with (capture_dir / "predictions.jsonl").open(
                        "a", encoding="utf-8"
                    ) as handle:
                        handle.write(
                            json.dumps(
                                {
                                    "index": index,
                                    "letter": prediction.letter,
                                    "confidence": round(prediction.confidence, 4),
                                    "hand_count": prediction.hand_count,
                                    "top3": [
                                        [name, round(float(probability), 4)]
                                        for name, probability in prediction.top3
                                    ],
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    capture_saved += 1
                    if capture_saved == 1:
                        print("B kareleri alınıyor; elinizi sabit tutun...")
                    if capture_saved >= 10:
                        print(f"B kareleri kaydedildi: {capture_dir}")
                if not viewer and now - last_log_time >= 1.0:
                    print(
                        f"frame {frame_index:4d} | display {display_fps:5.1f} FPS"
                        f" | inference {prediction.inference_fps:4.1f}/s"
                        f" | {prediction.main_text}"
                    )
                    last_log_time = now

            if viewer:
                cv2.imshow(WINDOW_NAME, display)
                if not preview_sized:
                    cv2.resizeWindow(WINDOW_NAME, *PREVIEW_WINDOW_SIZE)
                    preview_sized = True
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (ord("s"), ord("S")):
                    target = REPO_ROOT / "results" / time.strftime(
                        "webcam_%Y%m%d_%H%M%S.jpg"
                    )
                    imwrite_unicode(target, display)
                    print(f"Saved: {target}")
                if key in (ord("b"), ord("B")):
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    capture_dir = REPO_ROOT / "results" / f"b_capture_{stamp}"
                    capture_dir.mkdir(parents=True, exist_ok=True)
                    capture_until = time.time() + 3.0
                    capture_saved = 0
                    last_capture_serial = -1
                    print(
                        f"B kareleri kaydediliyor: {capture_dir} (3 saniye)."
                    )
                if key in (ord("c"), ord("C")):
                    show_preview = not show_preview
                if key in (ord("h"), ord("H")):
                    if reference_sheet is None:
                        reference_sheet = build_reference_sheet(classes)
                        if reference_sheet is None:
                            print(
                                "Referans görselleri için dataset/ klasörü gerekli.",
                                file=sys.stderr,
                            )
                    if reference_sheet is not None:
                        show_reference = not show_reference
                        if show_reference:
                            cv2.namedWindow(REFERENCE_WINDOW, cv2.WINDOW_NORMAL)
                            cv2.imshow(REFERENCE_WINDOW, reference_sheet)
                            cv2.resizeWindow(
                                REFERENCE_WINDOW, *REFERENCE_WINDOW_SIZE
                            )
                        else:
                            try:
                                cv2.destroyWindow(REFERENCE_WINDOW)
                            except cv2.error:
                                pass
                if key in (ord("+"), ord("=")):
                    roi_ratio = max(0.20, round(roi_ratio - 0.05, 2))
                    worker.roi_ratio = roi_ratio
                    print(f"ROI: {roi_ratio:.2f} (yakınlaştırıldı)")
                if key in (ord("-"), ord("_")):
                    roi_ratio = min(1.00, round(roi_ratio + 0.05, 2))
                    worker.roi_ratio = roi_ratio
                    print(f"ROI: {roi_ratio:.2f} (uzaklaştırıldı)")

            if args.max_frames and frame_index >= args.max_frames:
                break

            if args.video and not args.fast:
                next_video_time += 1.0 / (source_fps or 30.0)
                sleep_for = next_video_time - time.perf_counter()
                if sleep_for > 0:
                    time.sleep(sleep_for)
                elif sleep_for < -1.0:
                    next_video_time = time.perf_counter()

            if worker.error is not None:
                print(f"Inference stopped: {worker.error}", file=sys.stderr)
                exit_code = 1
                break
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.perf_counter() - started
        worker.stop()
        counts, frames, max_letter, max_run = worker.summary()
        if counts:
            print("Tekrar özeti (gösterilen harfler):")
            for letter, count in sorted(
                counts.items(), key=lambda item: (-item[1], -frames.get(item[0], 0))
            )[:8]:
                seconds = frames.get(letter, 0) * max(worker.interval, 0.01)
                print(f"  {letter}: {count} kez, ~{seconds:.1f} sn")
            if max_letter is not None:
                print(f"  En uzun tekrar: {max_letter} ({max_run} ardışık tahmin)")
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.close()
        capture.release()
        if viewer:
            cv2.destroyAllWindows()
        if frame_index:
            print(
                f"Stopped after {frame_index} frames in {elapsed:.1f}s"
                f" ({frame_index / max(elapsed, 1e-6):.1f} avg FPS)."
            )
    return exit_code


def configure_tf(threads: int) -> None:
    threads = max(1, min(4, int(threads)))
    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        # Threading must be configured before TensorFlow is initialized.
        pass


def main() -> int:
    args = parse_args()
    configure_tf(args.threads)
    if args.image:
        return run_image(args)
    return run_webcam(args)


if __name__ == "__main__":
    raise SystemExit(main())
