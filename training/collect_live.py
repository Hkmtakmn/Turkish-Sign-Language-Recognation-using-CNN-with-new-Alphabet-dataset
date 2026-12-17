"""Yönlendirmeli canlı webcam kaydı: her harf için etiketli kareler toplayın.

Bu araç, demoyu canlı kullanırken zor tanınan harfleri (ör. Z, E, G, H, P, S)
sizin kameranız ve el pozisyonunuzla kalibre etmek için veri toplar.  Ekranda
sırayla her harf için:

1. "HAZIR OL" ve veri setinden örnek görsel (~1.8 sn),
2. "ŞİMDİ YAP!" (~2.2 sn) — işareti yapın ve sabit tutun; kareler kaydedilir,
3. kısa "TAMAM" arası.

Kayıt ``results/live_capture_<tarih>/<HARF>/frame_XX.jpg`` olarak yazılır;
``metadata.json`` hangi klasörün hangi harfe ait olduğunu saklar.  Kayıttan
sonra ``training/calibrate_live.py`` bu karelerle modelin yalnızca son
sınıflandırma katmanlarını kalibre eder.

Kullanım (depo kökünden):

    C:\\Users\\m1er2\\venvs\\tsl-cnn\\Scripts\\python.exe training\\collect_live.py
    C:\\Users\\m1er2\\venvs\\tsl-cnn\\Scripts\\python.exe training\\collect_live.py --classes "Z,E,G,H,P,S"
    C:\\Users\\m1er2\\venvs\\tsl-cnn\\Scripts\\python.exe training\\collect_live.py --frames 8 --prep 2 --capture 2

İpuçları:
* Her harften önce ekrandaki örnek görsele bakın; işareti yeşil kutu içinde,
  mümkünse kesikli "ideal" alanı dolduracak şekilde yapın.
* İşareti "ŞİMDİ YAP!" yazısı çıkınca yapın ve süre bitene kadar sabit tutun.
* Kayıt sırasında q veya ESC ile çıkabilirsiniz (o ana kadarki kareler kalır).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.dataset import find_class_root, load_model_info  # noqa: E402

cv2.setNumThreads(1)

WINDOW = "TSL Canli Ornek Toplama"
PREVIEW_W, PREVIEW_H = 810, 660
PANEL_W, PANEL_H = 310, 660
CANVAS_W, CANVAS_H = PREVIEW_W + PANEL_W, PREVIEW_H
ROI_RATIO = 0.90
ROI_OFFSET_Y = 0.0
GUIDE_RATIO = 0.46

FONT_REGULAR = r"C:\Windows\Fonts\arial.ttf"
FONT_BOLD = r"C:\Windows\Fonts\arialbd.ttf"

_FONT_CACHE: dict[tuple[int, bool], ImageFont.ImageFont] = {}


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    key = (size, bold)
    if key not in _FONT_CACHE:
        path = FONT_BOLD if bold and Path(FONT_BOLD).exists() else FONT_REGULAR
        try:
            _FONT_CACHE[key] = ImageFont.truetype(path, size)
        except OSError:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


def safe_folder(name: str) -> str:
    return {"Ç": "C_cedilla"}.get(name, name)


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Görsel okunamadı: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError(f"Görsel kodlanamadı: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def open_camera(index: int = 0):
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def roi_box(frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    side = int(round(min(frame_w, frame_h) * ROI_RATIO))
    x1 = (frame_w - side) // 2
    y1 = int(round((frame_h - side) / 2 + ROI_OFFSET_Y * frame_h))
    return x1, y1, x1 + side, y1 + side


def right_panel(
    name: str,
    phase: str,
    frame_no: int,
    frame_total: int,
    reference: np.ndarray | None,
) -> np.ndarray:
    panel = Image.new("RGB", (PANEL_W, PANEL_H), (26, 28, 32))
    draw = ImageDraw.Draw(panel)
    draw.rectangle((0, 0, PANEL_W - 1, PANEL_H - 1), outline=(80, 84, 92), width=1)

    if phase == "startup":
        draw.text((16, 24), "KAMERA", font=font(18, True), fill=(180, 184, 192))
        draw.text((16, 48), "HAZIRLANIYOR", font=font(18, True), fill=(180, 184, 192))
        draw.text((16, 250), "Ellerinizi kameraya", font=font(15), fill=(220, 220, 220))
        draw.text((16, 274), "gösterin.", font=font(15), fill=(220, 220, 220))
        return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)

    if phase == "done":
        draw.text((16, 24), "TAMAMLANDI", font=font(19, True), fill=(70, 230, 120))
        draw.text(
            (16, 64),
            f"{frame_no}/{frame_total}",
            font=font(36, True),
            fill=(240, 240, 240),
        )
        draw.text((16, 120), "harf kaydedildi", font=font(15), fill=(210, 210, 210))
        draw.text((16, 250), "Teşekkürler!", font=font(18, True), fill=(240, 220, 90))
        return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)

    title = (
        "ŞİMDİ YAP!"
        if phase == "capture"
        else ("TAMAM" if phase == "rest" else "HAZIR OL")
    )
    title_color = (
        (80, 240, 130)
        if phase == "capture"
        else ((120, 220, 255) if phase == "rest" else (255, 210, 80))
    )
    draw.text(
        (14, 16),
        f"HARF {frame_no}/{frame_total}",
        font=font(15, True),
        fill=(160, 165, 175),
    )
    draw.text((14, 42), title, font=font(22, True), fill=title_color)
    # Harfi panelin ortasına büyük yaz.
    big_font = font(96, True)
    bbox = draw.textbbox((0, 0), name, font=big_font)
    tw = bbox[2] - bbox[0]
    draw.text(((PANEL_W - tw) / 2, 78), name, font=big_font, fill=(248, 248, 248))

    if reference is not None:
        # Önizleme aynalı (selfie) gösterildiği için örnek görseli de aynala:
        # kullanıcı ekranda gördüğü tarafı kaldırdığında işaret veri setiyle
        # aynı yönde yakalanır (sol/sağ el farkı modelde ayrıca aynalanır).
        mirrored_ref = cv2.flip(reference, 1)
        ref = Image.fromarray(
            cv2.cvtColor(
                cv2.resize(mirrored_ref, (258, 258), interpolation=cv2.INTER_CUBIC),
                cv2.COLOR_BGR2RGB,
            )
        )
        rx, ry = (PANEL_W - 258) // 2, 228
        panel.paste(ref, (rx, ry))
        draw.rectangle(
            (rx - 2, ry - 2, rx + 258, ry + 258), outline=(0, 215, 255), width=2
        )
        draw.text(
            (rx, ry + 264),
            "örnek (aynalı, veri seti)",
            font=font(13),
            fill=(175, 180, 188),
        )

    if phase == "capture":
        draw.text(
            (14, 534), "İşareti yap ve", font=font(18, True), fill=(90, 240, 140)
        )
        draw.text((14, 560), "SABİT TUT!", font=font(18, True), fill=(90, 240, 140))
    elif phase == "prep":
        draw.text((14, 534), "Birazdan bu", font=font(17), fill=(230, 220, 170))
        draw.text((14, 560), "harfi yap.", font=font(17), fill=(230, 220, 170))
        draw.text(
            (14, 606),
            "Örneğe bak, ellerin",
            font=font(13),
            fill=(170, 175, 182),
        )
        draw.text(
            (14, 624),
            "yeşil kutuda olsun.",
            font=font(13),
            fill=(170, 175, 182),
        )
    else:
        draw.text((14, 534), "Sonraki harfe", font=font(17), fill=(190, 210, 230))
        draw.text((14, 560), "geçiliyor...", font=font(17), fill=(190, 210, 230))
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)


def make_canvas(
    frame: np.ndarray,
    panel: np.ndarray,
    phase: str,
    progress: float | None,
) -> np.ndarray:
    preview = cv2.resize(frame, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_LINEAR)
    preview = cv2.flip(preview, 1)  # Demodaki gibi aynalı önizleme
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi_box(w, h)
    sx = PREVIEW_W / w
    sy = PREVIEW_H / h
    mirrored_x1 = PREVIEW_W - x2 * sx
    mirrored_x2 = PREVIEW_W - x1 * sx
    box_color = (
        (60, 230, 110)
        if phase == "capture"
        else (
            (0, 195, 255)
            if phase == "prep"
            else ((230, 190, 50) if phase == "rest" else (80, 80, 80))
        )
    )
    cv2.rectangle(
        preview,
        (int(mirrored_x1), int(y1 * sy)),
        (int(mirrored_x2), int(y2 * sy)),
        box_color,
        3,
    )
    side = (x2 - x1) * sx
    gx = int(mirrored_x1 + (PREVIEW_W - 2 * mirrored_x1) / 2)
    gy = int((y1 + y2) / 2 * sy)
    half = int(side * GUIDE_RATIO / 2)
    for x in range(gx - half, gx + half, 18):
        cv2.line(
            preview,
            (x, gy - half),
            (min(x + 9, gx + half), gy - half),
            (200, 255, 200),
            1,
        )
        cv2.line(
            preview,
            (x, gy + half),
            (min(x + 9, gx + half), gy + half),
            (200, 255, 200),
            1,
        )
    for y in range(gy - half, gy + half, 18):
        cv2.line(
            preview,
            (gx - half, y),
            (gx - half, min(y + 9, gy + half)),
            (200, 255, 200),
            1,
        )
        cv2.line(
            preview,
            (gx + half, y),
            (gx + half, min(y + 9, gy + half)),
            (200, 255, 200),
            1,
        )

    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), np.uint8)
    canvas[:, :PREVIEW_W] = preview
    canvas[:, PREVIEW_W:] = panel
    if progress is not None and phase in ("prep", "capture", "rest"):
        bar_w = int((PREVIEW_W - 24) * max(0.0, min(1.0, progress)))
        cv2.rectangle(
            canvas, (12, CANVAS_H - 16), (PREVIEW_W - 12, CANVAS_H - 6), (40, 40, 44), -1
        )
        cv2.rectangle(
            canvas, (12, CANVAS_H - 16), (12 + bar_w, CANVAS_H - 6), box_color, -1
        )
    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Her harf için yönlendirmeli canlı webcam kaydı alın."
    )
    parser.add_argument(
        "--classes",
        default="",
        help="Virgülle ayrılmış harf alt kümesi (varsayılan: tüm alfabe).",
    )
    parser.add_argument(
        "--out", default="", help="results/ altında çıktı klasörü adı (isteğe bağlı)."
    )
    parser.add_argument("--prep", type=float, default=1.8, help="Hazırlık süresi (sn).")
    parser.add_argument(
        "--capture", type=float, default=2.2, help="Kayıt süresi (sn)."
    )
    parser.add_argument("--rest", type=float, default=0.45, help="Ara süresi (sn).")
    parser.add_argument(
        "--startup", type=float, default=2.6, help="Kamera ısınma süresi (sn)."
    )
    parser.add_argument(
        "--frames", type=int, default=10, help="Harf başına kaydedilecek kare (10)."
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument(
        "--preview-png", default="", help="Yalnızca başlangıç ekranını PNG kaydet ve çık."
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    info = load_model_info(REPO_ROOT / "models" / "model_info.json")
    all_classes = [str(c) for c in info["class_names"]]
    if args.classes:
        wanted = [c.strip() for c in args.classes.split(",") if c.strip()]
        missing = [c for c in wanted if c not in all_classes]
        if missing:
            raise ValueError(f"Bilinmeyen sınıflar: {missing}")
        classes = wanted
    else:
        classes = all_classes

    root = find_class_root(REPO_ROOT / "dataset")
    references: dict[str, np.ndarray | None] = {}
    for name in classes:
        files = sorted((root / name).glob("*.png")) if (root / name).is_dir() else []
        references[name] = read_image(files[len(files) // 2]) if files else None

    stamp = time.strftime("%Y%m%d_%H%M%S")
    if args.out:
        out_dir = Path(args.out)
        if not out_dir.is_absolute():
            out_dir = REPO_ROOT / "results" / out_dir
    else:
        out_dir = REPO_ROOT / "results" / f"live_capture_{stamp}"

    cap = open_camera(args.camera)
    if not cap.isOpened():
        print("Webcam açılamadı.", file=sys.stderr)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not args.no_window:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.moveWindow(WINDOW, 0, 0)

    # Kamerayı ve otomatik pozlamayı ısıt.
    warm_end = time.monotonic() + max(0.0, args.startup)
    last_frame = None
    preview_saved = False
    window_sized = False
    while time.monotonic() < warm_end:
        ok, frame = cap.read()
        if ok and frame is not None:
            last_frame = frame
        if last_frame is None:
            continue
        if args.preview_png and not preview_saved:
            panel = right_panel(
                classes[0], "prep", 1, len(classes), references.get(classes[0])
            )
            canvas = make_canvas(last_frame, panel, "prep", 0.35)
            cv2.imencode(".png", canvas)[1].tofile(args.preview_png)
            cap.release()
            print(f"preview saved: {args.preview_png}")
            return 0
        if not args.no_window:
            panel = right_panel("", "startup", 0, len(classes), None)
            canvas = make_canvas(last_frame, panel, "startup", None)
            cv2.imshow(WINDOW, canvas)
            if not window_sized:
                cv2.resizeWindow(WINDOW, CANVAS_W, CANVAS_H)
                window_sized = True
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                cap.release()
                return 0
        else:
            time.sleep(0.02)

    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "roi_ratio": ROI_RATIO,
        "roi_offset_y": ROI_OFFSET_Y,
        "guide_ratio": GUIDE_RATIO,
        "capture_seconds": args.capture,
        "frames_per_class": args.frames,
        "classes": classes,
        "folders": {name: safe_folder(name) for name in classes},
        "saved_frames": 0,
        "completed": False,
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    captured_total = 0
    phase = "prep"
    class_index = 0
    phase_start = time.monotonic()
    next_frame_time = 0.0
    frames_saved_this_class = 0
    phase_panel = None

    def enter_class(index: int, now: float) -> None:
        nonlocal class_index, phase, phase_start, phase_panel, next_frame_time
        nonlocal frames_saved_this_class
        class_index = index
        phase = "prep"
        phase_start = now
        phase_panel = right_panel(
            classes[index], "prep", index + 1, len(classes), references[classes[index]]
        )
        frames_saved_this_class = 0
        print(
            f"[{index + 1}/{len(classes)}] {classes[index]} hazırlanıyor...", flush=True
        )

    enter_class(0, time.monotonic())
    print(f"Kayıt klasörü: {out_dir}", flush=True)
    finished_at = None

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.01)
            continue
        now = time.monotonic()

        if finished_at is not None:
            if now - finished_at >= 2.2:
                break
            panel = phase_panel
            canvas = make_canvas(frame, panel, "done", None)
        else:
            if phase == "prep":
                elapsed = now - phase_start
                if elapsed >= args.prep:
                    phase = "capture"
                    phase_start = now
                    phase_panel = right_panel(
                        classes[class_index],
                        "capture",
                        class_index + 1,
                        len(classes),
                        references[classes[class_index]],
                    )
                    frames_saved_this_class = 0
                    span = max(0.05, args.capture - 0.30)
                    next_frame_time = phase_start + min(
                        0.24, span / max(1, args.frames)
                    )
                    print(
                        f"[{class_index + 1}/{len(classes)}] "
                        f"{classes[class_index]} ŞİMDİ YAP!",
                        flush=True,
                    )
                panel = right_panel(
                    classes[class_index],
                    phase,
                    class_index + 1,
                    len(classes),
                    references[classes[class_index]],
                )
                progress = elapsed / max(args.prep, 1e-6)
            elif phase == "capture":
                elapsed = now - phase_start
                while (
                    frames_saved_this_class < args.frames
                    and now >= next_frame_time
                    and elapsed <= args.capture
                ):
                    folder = out_dir / safe_folder(classes[class_index])
                    write_image(
                        folder / f"frame_{frames_saved_this_class:02d}.jpg", frame
                    )
                    frames_saved_this_class += 1
                    captured_total += 1
                    span = max(0.05, args.capture - 0.30)
                    next_frame_time = (
                        phase_start
                        + min(0.24, span / max(1, args.frames))
                        + frames_saved_this_class * span / max(1, args.frames)
                    )
                if elapsed >= args.capture:
                    phase = "rest"
                    phase_start = now
                    phase_panel = right_panel(
                        classes[class_index],
                        "rest",
                        class_index + 1,
                        len(classes),
                        references[classes[class_index]],
                    )
                    print(
                        f"[{class_index + 1}/{len(classes)}] "
                        f"{classes[class_index]}: {frames_saved_this_class} kare",
                        flush=True,
                    )
                panel = (
                    phase_panel
                    if phase == "rest"
                    else right_panel(
                        classes[class_index],
                        "capture",
                        class_index + 1,
                        len(classes),
                        references[classes[class_index]],
                    )
                )
                progress = min(1.0, elapsed / max(args.capture, 1e-6))
            else:  # rest
                elapsed = now - phase_start
                if elapsed >= args.rest:
                    if class_index + 1 >= len(classes):
                        finished_at = now
                        phase_panel = right_panel(
                            classes[-1], "done", len(classes), len(classes), None
                        )
                    else:
                        enter_class(class_index + 1, now)
                panel = phase_panel
                progress = (
                    None
                    if finished_at is not None
                    else elapsed / max(args.rest, 1e-6)
                )
            canvas = make_canvas(frame, panel, phase, progress)

        if not args.no_window:
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                print("Kullanıcı kaydı durdurdu.", flush=True)
                break

    metadata["saved_frames"] = captured_total
    metadata["completed"] = finished_at is not None
    metadata["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    meta_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cap.release()
    if not args.no_window:
        cv2.destroyAllWindows()
    print(
        f"Bitti: {captured_total} kare, tamamlandı={finished_at is not None}, "
        f"klasör={out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
