"""Train the TSL alphabet CNN.

Usage (from the repository root):

    C:\\Users\\m1er2\\venvs\\tsl-cnn\\Scripts\\python.exe training\\train.py
    C:\\Users\\m1er2\\venvs\\tsl-cnn\\Scripts\\python.exe training\\train.py --epochs 10 --batch-size 64

All settings live in ``training/config.yaml``; command line flags override them.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.cnn_model import build_model  # noqa: E402
from utils.dataset import (  # noqa: E402
    class_names as list_class_names,
    find_class_root,
    human_count,
    image_counts,
    save_model_info,
)

DEFAULTS = {
    "data_dir": "dataset",
    "image_size": 64,
    "batch_size": 128,
    "epochs": 100,
    "learning_rate": 0.002,
    "optimizer": "adam",
    "loss": "kl_divergence",
    "validation_split": 0.2,
    "seed": 42,
    "early_stopping_patience": 12,
    "dropout": 0.0,
    "augmentation": False,
    "dense_units": [512, 256, 128, 64],
    "model_path": "models/tsl_cnn.keras",
    "info_path": "models/model_info.json",
    "results_dir": "results",
    "monitor": "val_accuracy",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the TSL alphabet CNN")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--data-dir", dest="data_dir")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", dest="batch_size", type=int)
    parser.add_argument("--learning-rate", dest="learning_rate", type=float)
    parser.add_argument("--loss")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--validation-split", dest="validation_split", type=float)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--model-path", dest="model_path")
    parser.add_argument("--info-path", dest="info_path")
    parser.add_argument("--results-dir", dest="results_dir")
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(args: argparse.Namespace) -> dict:
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    merged = {**DEFAULTS, **config}
    for key in (
        "data_dir",
        "epochs",
        "batch_size",
        "learning_rate",
        "loss",
        "seed",
        "validation_split",
        "dropout",
        "model_path",
        "info_path",
        "results_dir",
    ):
        value = getattr(args, key, None)
        if value is not None:
            merged[key] = value
    return merged


def make_datasets(cfg: dict, data_root: Path, classes: list[str], image_size: tuple[int, int]):
    split = float(cfg["validation_split"])
    if not 0.0 < split < 1.0:
        raise ValueError("validation_split must be between 0 and 1 (exclusive)")

    common = dict(
        directory=str(data_root),
        labels="inferred",
        label_mode="categorical",
        class_names=classes,
        color_mode="rgb",
        batch_size=int(cfg["batch_size"]),
        image_size=image_size,
        seed=int(cfg["seed"]),
    )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        validation_split=split, subset="training", **common
    )
    # NOTE: Keras requires shuffle=True when validation_split is used.
    val_ds = tf.keras.utils.image_dataset_from_directory(
        validation_split=split, subset="validation", **common
    )

    if cfg.get("augmentation"):
        augmentation = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.05),
                tf.keras.layers.RandomZoom(0.1),
            ],
            name="augmentation",
        )
        train_ds = train_ds.map(
            lambda images, labels: (augmentation(images, training=True), labels),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds


def plot_history(history, results_dir: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"[warning] Could not import matplotlib: {exc}")
        return None

    hist = history.history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(hist.get("accuracy", []), label="train")
    axes[0].plot(hist.get("val_accuracy", []), label="validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(hist.get("loss", []), label="train")
    axes[1].plot(hist.get("val_loss", []), label="validation")
    axes[1].set_title("Loss (KL divergence)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    target = results_dir / "training_curves.png"
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def main() -> int:
    args = parse_args()
    cfg = load_config(args)

    data_root = find_class_root(resolve(cfg["data_dir"]))
    classes = list_class_names(data_root)
    if len(classes) < 2:
        raise RuntimeError(f"Found fewer than 2 classes in '{data_root}'")

    counts = image_counts(data_root)
    total = sum(counts.values())
    image_size = (int(cfg["image_size"]), int(cfg["image_size"]))
    model_path = resolve(cfg["model_path"])
    info_path = resolve(cfg["info_path"])
    results_dir = resolve(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.parent.mkdir(parents=True, exist_ok=True)

    tf.keras.utils.set_random_seed(int(cfg["seed"]))

    print("=" * 70)
    print("Turkish Sign Language Alphabet Recognition - CNN training")
    print("=" * 70)
    print(f"Data root     : {data_root}")
    print(f"Classes ({len(classes)}) : {', '.join(classes)}")
    print(f"Images        : {human_count(total)}")
    print(f"Image size    : {image_size[0]}x{image_size[1]} RGB")
    print(f"Batch size    : {cfg['batch_size']}")
    print(f"Epochs        : {cfg['epochs']} (early stopping patience "
          f"{cfg['early_stopping_patience']})")
    print(f"Loss          : {cfg['loss']}")
    print(f"Learning rate : {cfg['learning_rate']}")
    print("=" * 70)

    train_ds, val_ds = make_datasets(cfg, data_root, classes, image_size)

    model = build_model(
        num_classes=len(classes),
        input_shape=(image_size[0], image_size[1], 3),
        dense_units=tuple(int(u) for u in cfg["dense_units"]),
        dropout=float(cfg["dropout"]),
        learning_rate=float(cfg["learning_rate"]),
        loss=str(cfg["loss"]),
    )
    model.summary()

    monitor = cfg.get("monitor", "val_accuracy")
    mode = "max" if "accuracy" in monitor else "min"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor=monitor,
            mode=mode,
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            mode=mode,
            patience=int(cfg["early_stopping_patience"]),
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.TerminateOnNaN(),
        tf.keras.callbacks.CSVLogger(str(results_dir / "training_log.csv")),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(cfg["epochs"]),
        callbacks=callbacks,
        shuffle=False,  # tf.data.Dataset is already shuffled
        verbose=2,
    )

    # EarlyStopping restored the best weights; persist the final model.
    model.save(model_path)
    curves = plot_history(history, results_dir)

    final_metrics = model.evaluate(val_ds, return_dict=True, verbose=0)
    print("-" * 70)
    for name, value in final_metrics.items():
        print(f"{name:>20}: {value:.4f}")

    dense_units = [int(u) for u in cfg["dense_units"]]
    save_model_info(
        info_path,
        class_names_=classes,
        image_size=image_size,
        extra={
            "architecture": "TSL-CNN (Temel & Vural, VISAPP 2023)",
            "dense_units": dense_units,
            "loss": cfg["loss"],
            "learning_rate": float(cfg["learning_rate"]),
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "validation_metrics": {
                key: float(value) for key, value in final_metrics.items()
            },
            "training_images": int(total),
        },
    )

    summary = {
        "data_root": str(data_root),
        "class_names": classes,
        "image_counts": counts,
        "total_images": int(total),
        "batch_size": int(cfg["batch_size"]),
        "epochs_requested": int(cfg["epochs"]),
        "epochs_run": len(history.history.get("loss", [])),
        "best_val_accuracy": float(
            max(history.history.get("val_accuracy", [float("nan")]))
        ),
        "final_validation_metrics": {
            key: float(value) for key, value in final_metrics.items()
        },
        "model_path": str(model_path),
        "model_info_path": str(info_path),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    (results_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("-" * 70)
    print(f"Model saved      : {model_path}")
    print(f"Model info saved : {info_path}")
    if curves:
        print(f"Curves saved     : {curves}")
    print(f"Summary saved    : {results_dir / 'training_summary.json'}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
