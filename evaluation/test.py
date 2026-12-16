"""Evaluate a trained TSL CNN on a dataset folder.

Examples (from the repository root):

    # Held-out validation split (same seed as training)
    python evaluation\\test.py

    # Separate test folder with one sub-folder per class
    python evaluation\\test.py --data-dir dataset_test --split 0

Outputs: console report plus results/classification_report.txt,
results/metrics.json and results/confusion_matrix.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.dataset import (  # noqa: E402
    class_names as list_class_names,
    find_class_root,
    load_model_info,
)

DEFAULT_MODEL = "models/tsl_cnn.keras"
DEFAULT_INFO = "models/model_info.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the TSL alphabet CNN")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--info", default=DEFAULT_INFO)
    parser.add_argument("--data-dir", dest="data_dir", default="dataset")
    parser.add_argument(
        "--split",
        type=float,
        default=0.2,
        help="Validation split to evaluate; use 0 to evaluate the whole folder.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=128)
    parser.add_argument("--results-dir", dest="results_dir", default="results")
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def plot_confusion_matrix(matrix: np.ndarray, classes: list[str], target: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
    except Exception as exc:  # pragma: no cover
        print(f"[warning] Could not plot confusion matrix: {exc}")
        return False

    fig, ax = plt.subplots(figsize=(13, 12))
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=classes)
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d", xticks_rotation=45)
    ax.set_title("Confusion matrix (validation set)")
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return True


def main() -> int:
    args = parse_args()
    model_path = resolve(args.model)
    info_path = resolve(args.info)
    results_dir = resolve(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Run training first: python training\\train.py"
        )
    if not info_path.exists():
        raise FileNotFoundError(
            f"Model info not found: {info_path}\n"
            "It is created automatically by training\\train.py."
        )

    info = load_model_info(info_path)
    classes = info["class_names"]
    image_size = tuple(int(v) for v in info["image_size"])

    data_root = find_class_root(resolve(args.data_dir))
    found_classes = list_class_names(data_root)
    if set(found_classes) != set(classes):
        print("[warning] Dataset classes differ from the trained classes.")
        print(f"  trained : {classes}")
        print(f"  found   : {found_classes}")

    print(f"Model     : {model_path}")
    print(f"Data root : {data_root}")

    common = dict(
        directory=str(data_root),
        labels="inferred",
        label_mode="categorical",
        class_names=classes,
        color_mode="rgb",
        batch_size=int(args.batch_size),
        image_size=image_size,
        seed=int(args.seed),
    )
    if args.split and 0.0 < args.split < 1.0:
        ds = tf.keras.utils.image_dataset_from_directory(
            validation_split=float(args.split), subset="validation", **common
        )
    else:
        ds = tf.keras.utils.image_dataset_from_directory(shuffle=False, **common)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    model = tf.keras.models.load_model(model_path, compile=False)

    # Predictions and labels must be collected in the SAME pass over the
    # dataset: the shuffled validation split may reorder between iterations.
    probability_batches = []
    label_batches = []
    for images, labels in ds:
        probability_batches.append(np.asarray(model(images, training=False)))
        label_batches.append(labels.numpy())

    probabilities = np.concatenate(probability_batches, axis=0)
    y_pred = np.argmax(probabilities, axis=1)

    y_true_onehot = np.concatenate(label_batches, axis=0)
    y_true = np.argmax(y_true_onehot, axis=1)

    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
    )

    accuracy = float(accuracy_score(y_true, y_pred))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        digits=4,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))

    print("=" * 70)
    print(f"Accuracy: {accuracy:.4f}  ({len(y_true)} images)")
    print("=" * 70)
    print(report)

    (results_dir / "classification_report.txt").write_text(
        f"Accuracy: {accuracy:.6f}\nImages: {len(y_true)}\n\n{report}",
        encoding="utf-8",
    )
    metrics = {
        "accuracy": accuracy,
        "num_images": int(len(y_true)),
        "class_names": classes,
        "per_class_accuracy": {
            name: float(matrix[i, i] / max(1, matrix[i].sum()))
            for i, name in enumerate(classes)
        },
        "most_confused_pairs": [
            {"true": classes[i], "predicted": classes[j], "count": int(matrix[i, j])}
            for i, j in sorted(
                (
                    (i, j)
                    for i in range(len(classes))
                    for j in range(len(classes))
                    if i != j and matrix[i, j] > 0
                ),
                key=lambda pair: -matrix[pair[0], pair[1]],
            )[:10]
        ],
    }
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if plot_confusion_matrix(matrix, classes, results_dir / "confusion_matrix.png"):
        print(f"Confusion matrix : {results_dir / 'confusion_matrix.png'}")
    print(f"Report           : {results_dir / 'classification_report.txt'}")
    print(f"Metrics          : {results_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
