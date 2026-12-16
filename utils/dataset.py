"""Dataset helpers shared by training, evaluation and the demo."""

from __future__ import annotations

import json
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def is_candidate_class_dir(directory: Path) -> bool:
    """True for normal class folders (skips hidden/OS metadata folders)."""
    name = directory.name
    if name.startswith(".") or name.startswith("__"):
        return False
    return has_images(directory)


def has_images(directory: Path) -> bool:
    try:
        return any(
            p.is_file() and is_image(p) and not p.name.startswith("._")
            for p in directory.iterdir()
        )
    except OSError:
        return False


def find_class_root(root: str | Path) -> Path:
    """Return the folder that directly contains one sub-folder per class.

    Handles archives that wrap everything in extra folders, e.g.
    ``TSL-DATASET/TSL-DATASET/A/image1.jpg``.
    """
    current = Path(root).expanduser().resolve()
    if not current.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {current}\n"
            "Download it with: python utils/download_dataset.py --dest dataset"
        )

    for _ in range(8):
        subdirs = [
            p
            for p in current.iterdir()
            if p.is_dir()
            and not p.name.startswith(".")
            and not p.name.startswith("__")
        ]
        class_dirs = [p for p in subdirs if is_candidate_class_dir(p)]
        if len(class_dirs) >= 2:
            return current
        if len(subdirs) == 1:
            current = subdirs[0]
            continue
        break

    raise RuntimeError(
        f"Could not find class folders inside '{root}'.\n"
        "Expected a layout such as:\n"
        "  dataset/A/*.jpg\n  dataset/B/*.jpg\n  ...\n"
        "If the archive contains train/test splits, point --data-dir at "
        "dataset/train (or dataset/test) instead."
    )


def class_names(root: str | Path) -> list[str]:
    """Sorted class names (folder names) found directly under ``root``."""
    current = Path(root)
    return sorted(
        p.name for p in current.iterdir() if p.is_dir() and is_candidate_class_dir(p)
    )


def image_counts(root: str | Path) -> dict[str, int]:
    current = Path(root)
    counts: dict[str, int] = {}
    for name in class_names(current):
        directory = current / name
        counts[name] = sum(
            1
            for p in directory.rglob("*")
            if p.is_file() and is_image(p)
        )
    return counts


def human_count(count: int) -> str:
    return f"{count:,}".replace(",", ".")


def save_model_info(
    path: str | Path,
    *,
    class_names_: list[str],
    image_size: tuple[int, int] | list[int],
    extra: dict | None = None,
) -> Path:
    payload = {
        "class_names": list(class_names_),
        "image_size": [int(image_size[0]), int(image_size[1])],
    }
    if extra:
        payload.update(extra)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return target


def load_model_info(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "class_names" not in data or "image_size" not in data:
        raise ValueError(
            f"'{path}' is not a valid model_info.json file "
            "(class_names and image_size are required)."
        )
    data["class_names"] = [str(name) for name in data["class_names"]]
    data["image_size"] = [int(v) for v in data["image_size"]]
    return data
