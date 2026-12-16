"""Download and extract the TSL alphabet dataset from Dropbox.

Usage (from the repository root):

    python utils\\download_dataset.py --dest dataset

The archive is ~190 MB and contains 27,064 images in 22 class folders.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.dataset import (  # noqa: E402
    find_class_root,
    human_count,
    image_counts,
)

DEFAULT_URL = (
    "https://www.dropbox.com/scl/fi/o8adlrw3jls6bz2sbpczr/TSL-DATASET.zip"
    "?rlkey=gpzkccmuzpndty0jgj03xpeuf&st=921j2s0r&dl=1"
)
CHUNK_SIZE = 1 << 20  # 1 MiB


def format_bytes(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def download(url: str, target: Path, retries: int = 5) -> Path:
    """Download with HTTP resume support and automatic retries."""
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading: {url}")

    for attempt in range(1, max(1, retries) + 1):
        existing = target.stat().st_size if target.exists() else 0
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0 Safari/537.36"
            )
        }
        if existing:
            headers["Range"] = f"bytes={existing}-"
            print(f"Resuming at {format_bytes(existing)} (attempt {attempt})")

        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                if existing and response.status == 206:
                    mode = "ab"
                    downloaded = existing
                    total = existing + int(response.headers.get("Content-Length") or 0)
                else:
                    mode = "wb"
                    downloaded = 0
                    total = int(response.headers.get("Content-Length") or 0)

                started = time.perf_counter()
                last_report = 0.0
                with target.open(mode) as output:
                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        output.write(chunk)
                        downloaded += len(chunk)
                        now = time.perf_counter()
                        if now - last_report >= 0.5:
                            last_report = now
                            speed = (downloaded - existing) / max(
                                now - started, 1e-6
                            )
                            if total:
                                percent = downloaded / total * 100
                                print(
                                    f"\r  {percent:5.1f}%  {format_bytes(downloaded)}"
                                    f" / {format_bytes(total)}  "
                                    f"({format_bytes(speed)}/s)",
                                    end="",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"\r  {format_bytes(downloaded)} "
                                    f"({format_bytes(speed)}/s)",
                                    end="",
                                    flush=True,
                                )

            print()
            size = target.stat().st_size
            if total and size != total:
                raise IOError(f"Incomplete download: {size} of {total} bytes")
            print(f"Saved: {target} ({format_bytes(size)})")
            return target
        except Exception as exc:
            print()
            if attempt >= retries:
                raise
            wait = min(10, 2 * attempt)
            print(f"Download interrupted ({exc}). Retrying in {wait}s...")
            time.sleep(wait)

    return target


def decoded_name(member: zipfile.ZipInfo) -> str:
    """Recover UTF-8 file names stored without the UTF-8 flag."""
    name = member.filename
    if not (member.flag_bits & 0x800):
        try:
            name = name.encode("cp437").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return name.replace("\\", "/")


def is_metadata(name: str) -> bool:
    """Skip macOS resource forks and other archive clutter."""
    parts = name.split("/")
    return (
        "__MACOSX" in parts
        or any(part.startswith("._") for part in parts)
        or name.endswith(".DS_Store")
    )


def extract_safely(archive_path: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        total = len(members)
        print(f"Extracting {total:,} entries to: {destination}".replace(",", "."))
        extracted = 0
        for member in members:
            name = decoded_name(member)
            if is_metadata(name):
                continue

            target = (destination / name).resolve()
            if target != destination and destination not in target.parents:
                raise RuntimeError(f"Unsafe path in archive: {name}")

            if name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)

            extracted += 1
            if extracted % 5000 == 0:
                print(f"\r  {extracted:,} files".replace(",", "."), end="", flush=True)
        print(f"\r  {extracted:,} files extracted".replace(",", "."))


def normalize_turkish_class_names(root: Path) -> list[tuple[str, str]]:
    """The archive stores Turkish letters ASCII-safe (e.g. C_ for Ç)."""
    mapping = {
        "C_": "Ç",
        "G_": "Ğ",
        "I_": "İ",
        "O_": "Ö",
        "S_": "Ş",
        "U_": "Ü",
    }
    renamed: list[tuple[str, str]] = []
    for old, new in mapping.items():
        source = root / old
        target = root / new
        if source.is_dir() and not target.exists():
            source.rename(target)
            renamed.append((old, new))
    return renamed


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the TSL alphabet dataset")
    parser.add_argument("--dest", default="dataset", help="Extraction folder")
    parser.add_argument("--url", default=DEFAULT_URL, help="Dataset ZIP URL")
    parser.add_argument("--zip", dest="zip_path", help="Keep/use the ZIP at this path")
    parser.add_argument("--keep-zip", action="store_true", help="Do not delete the ZIP")
    parser.add_argument("--force", action="store_true", help="Extract into a non-empty folder")
    parser.add_argument("--retries", type=int, default=5, help="Download retry count")
    args = parser.parse_args()

    destination = Path(args.dest).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()) and not args.force:
        print(
            f"Folder '{destination}' already exists and is not empty.\n"
            "Use --force to extract anyway or choose another --dest.",
            file=sys.stderr,
        )
        return 1

    zip_path = (
        Path(args.zip_path).expanduser().resolve()
        if args.zip_path
        else destination.parent / "TSL-DATASET.zip"
    )
    if zip_path.exists():
        print(f"Using existing archive: {zip_path}")
    else:
        download(args.url, zip_path, retries=max(1, args.retries))

    extract_safely(zip_path, destination)
    if not args.keep_zip:
        zip_path.unlink(missing_ok=True)
        print(f"Removed archive: {zip_path}")

    try:
        root = find_class_root(destination)
    except Exception as exc:
        print(f"\n[warning] Could not detect the class folders: {exc}", file=sys.stderr)
        return 0

    renamed = normalize_turkish_class_names(root)
    for old, new in renamed:
        print(f"Renamed class folder: {old} -> {new}")

    counts = image_counts(root)
    total = sum(counts.values())
    print("=" * 60)
    print(f"Class root : {root}")
    print(f"Classes    : {len(counts)}")
    print(f"Images     : {human_count(total)}")
    for name, count in counts.items():
        print(f"  {name:>4}: {human_count(count)}")
    print("=" * 60)
    print("Next step: python training\\train.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
