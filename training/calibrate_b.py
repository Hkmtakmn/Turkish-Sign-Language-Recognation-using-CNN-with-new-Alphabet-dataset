"""B kalibrasyonu: veri setindeki B'yi webcam B karelerinizle birlikte öğrenin.

Veri setindeki B görüntülerinin tamamında iki O eli yan yana, O'lar aşağıda
(bilekler yukarıda) ve eller birbirine değecek şekildedir.  Webcam karşısında
kullanıcılar B'yi çoğu zaman O'lar yukarıda, eller aşağıdan gelecek şekilde
yapar.  Model bu yüzden B'yi E/A/H gibi başka harflerle karıştırır.

Bu betik yalnızca son sınıflandırma katmanlarını (fc2 ... classification)
eğitir; evrişim katmanları ve fc1 özellikleri dondurulur.  Eğitim verisi:

* veri setinden tüm sınıfların bir kısmı (22 sınıfın doğruluğu korunur),
  diğer sınıflar ayrıca küçültülüp çerçeve içine yerleştirilmiş varyantlarıyla
  da verilir (demo ROI'sinde el her zaman kareyi doldurmaz; bu varyantlar
  olmadan küçültülmüş E/H gibi harfler B'ye kayabiliyor),
* veri setindeki B görüntüleri + dikey aynaları (B her iki yönde öğrenilir),
* demoda ``b`` tuşuyla kaydettiğiniz B kareleri (ayna/180 dönüş varyantları,
  demoyla aynı 7 kırpma özellikleri).

Kullanıcı kaydı olmasa bile veri setindeki B'nin dikey aynasıyla kalibrasyon
yapılır; kayıtlar ``results/b_capture_*`` klasörlerinden otomatik bulunur.

Kullanım (depo kökünden):

    C:\\Users\\m1er2\\venvs\\tsl-cnn\\Scripts\\python.exe training\\calibrate_b.py
    C:\\Users\\m1er2\\venvs\\tsl-cnn\\Scripts\\python.exe training\\calibrate_b.py --captures results\\b_capture_20261216_131500
    C:\\Users\\m1er2\\venvs\\tsl-cnn\\Scripts\\python.exe training\\calibrate_b.py --epochs 35 --user-weight 2 --other-pad 1

İlk çalıştırmada ``models/tsl_cnn.keras`` dosyası ``models/tsl_cnn.base.keras``
olarak yedeklenir; sonraki kalibrasyonlar bu temel modelden başlar ve demo
varsayılan model olarak kalibre edilmiş dosyayı kullanır.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from realtime_demo.webcam_demo import (  # noqa: E402
    Classifier,
    normalize_illumination,
)
from utils.dataset import find_class_root, load_model_info  # noqa: E402

HEAD_LAYER_NAMES = (
    "fc2",
    "fc2_relu",
    "fc3",
    "fc3_relu",
    "fc4",
    "fc4_relu",
    "fc_bn",
    "classification",
)
BATCH_SIZE = 128
HEAD_BATCH_SIZE = 64
CROPS_PER_FRAME = 7  # 3 ölçek + 4 kaydırma (Classifier.crops_for_roi ile aynı)
PADDED_TRAIN_SCALE = 0.74  # veri seti görseli kare içine küçültülmüş hali
PADDED_TRAIN_FILL = 72  # webcam arka planına benzer nötr koyu gri


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Veri setindeki B'yi dikey ayna ve isteğe bağlı webcam B "
            "kareleriyle kalibre edin."
        )
    )
    parser.add_argument(
        "--model",
        default="models/tsl_cnn.keras",
        help="Temel eğitilmiş model (varsayılan: models/tsl_cnn.keras).",
    )
    parser.add_argument(
        "--info",
        default="models/model_info.json",
        help="Sınıf listesi ve görüntü boyutu (varsayılan: models/model_info.json).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Kalibre modelin yolu (varsayılan: --model ile aynı dosya).",
    )
    parser.add_argument(
        "--backup",
        default="models/tsl_cnn.base.keras",
        help="İlk kalibrasyonda temel modelin yedekleneceği dosya.",
    )
    parser.add_argument(
        "--captures",
        nargs="*",
        default=None,
        help=(
            "B kayıt klasörleri (varsayılan: results/b_capture_* klasörlerinin "
            "tümü; boş bırakmak için --captures seçeneğini değersiz verin)."
        ),
    )
    parser.add_argument(
        "--data-dir", default="dataset", help="Veri seti kökü (varsayılan: dataset)."
    )
    parser.add_argument(
        "--epochs", type=int, default=35, help="Başlık eğitimi turu (varsayılan: 35)."
    )
    parser.add_argument(
        "--user-weight",
        type=int,
        default=2,
        help="Kullanıcı B karelerinin kayıp ağırlığı (varsayılan: 2).",
    )
    parser.add_argument(
        "--b-train",
        type=int,
        default=400,
        help="Eğitimde kullanılacak veri seti B görseli sayısı (varsayılan: 400).",
    )
    parser.add_argument(
        "--other-train",
        type=int,
        default=120,
        help="Diğer her sınıftan eğitimde kullanılacak görsel sayısı (varsayılan: 120).",
    )
    parser.add_argument(
        "--other-pad",
        type=int,
        default=1,
        help=(
            "Diğer sınıfların kırpılmış/çerçeveli (0.74 ölçek) eğitim "
            "varyantının kopya sayısı (varsayılan: 1; 0 kapatır)."
        ),
    )
    parser.add_argument(
        "--val-b", type=int, default=100, help="B doğrulama görseli sayısı."
    )
    parser.add_argument(
        "--val-other", type=int, default=20, help="Diğer sınıflardan doğrulama sayısı."
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=5e-4,
        help="Başlık öğrenme oranı (varsayılan: 5e-4).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--report",
        default="results/b_calibration.json",
        help="Kalibrasyon raporunun yazılacağı JSON dosyası.",
    )
    return parser.parse_args()


def resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Görüntü okunamadı: {path}")
    return image


def roi_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("roi_*.jpg")) + sorted(folder.glob("roi_*.png"))


def discover_captures(requested: list[str] | None) -> list[Path]:
    if requested is not None:
        if not requested:
            return []
        folders = [resolve(item) for item in requested]
        captures: list[Path] = []
        for folder in folders:
            if not folder.is_dir():
                raise FileNotFoundError(f"Kayıt klasörü bulunamadı: {folder}")
            if not roi_files(folder):
                raise FileNotFoundError(
                    f"'{folder}' içinde roi_*.jpg karesi yok. "
                    "Demoda B yaparken 'b' tuşuna basıp kayıt alın."
                )
            captures.append(folder)
        return captures

    results = REPO_ROOT / "results"
    if not results.is_dir():
        return []
    return [
        folder
        for folder in sorted(p for p in results.glob("b_capture_*") if p.is_dir())
        if roi_files(folder)
    ]


def capture_rois(folder: Path) -> list[np.ndarray]:
    return [read_image(path) for path in roi_files(folder)]


def augment_b_frame(image: np.ndarray) -> list[np.ndarray]:
    """B için geçerli varyantlar: yatay/dikey ayna ve 180 derece dönüş."""
    return [
        image,
        cv2.flip(image, 1),
        cv2.flip(image, 0),
        cv2.rotate(image, cv2.ROTATE_180),
    ]


def make_preparer(image_size: tuple[int, int]):
    def prepare(bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = normalize_illumination(rgb)
        if rgb.shape[1] != image_size[1] or rgb.shape[0] != image_size[0]:
            rgb = cv2.resize(rgb, image_size, interpolation=cv2.INTER_AREA)
        return rgb.astype(np.float32)

    return prepare


def padded_training_variant(
    bgr: np.ndarray,
    image_size: tuple[int, int],
    *,
    scale: float = PADDED_TRAIN_SCALE,
    fill: int = PADDED_TRAIN_FILL,
) -> np.ndarray:
    """Tight veri seti karesini nötr arka plan üzerinde webcam ROI'si gibi küçült.

    Sınıflandırıcı 7 kırpmada 1.0 ölçeğinde tüm ROI'yi de görüyor.  Demo
    ROI'sinde el kareyi her zaman doldurmadığından, yalnızca sıkı kırpılmış
    görsellerle eğitilen başlık küçültülmüş E/H gibi harfleri B'ye
    kaydırabiliyor.  Bu varyant diğer sınıfları da aynı çerçeve/ölçek
    düzeninde öğretir.
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = image_size
    side = max(8, int(round(min(height, width) * scale)))
    small = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((height, width, 3), fill, np.uint8)
    off_y = (height - side) // 2
    off_x = (width - side) // 2
    canvas[off_y : off_y + side, off_x : off_x + side] = small
    return normalize_illumination(canvas).astype(np.float32)


def predict_batches(model, inputs: np.ndarray, batch_size: int = BATCH_SIZE) -> np.ndarray:
    outputs: list[np.ndarray] = []
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start : start + batch_size]
        outputs.append(np.asarray(model(batch, training=False)))
    return np.concatenate(outputs, axis=0)


def crop_batch(classifier: Classifier, bgr: np.ndarray) -> np.ndarray:
    """Demo sınıflandırıcısının gördüğü 7 kırpma (parlaklık normalleştirilmiş)."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    batch, _ = classifier.crops_for_roi(rgb)
    return batch


def feature_blocks(model, crop_batches: list[np.ndarray]) -> np.ndarray:
    """Return (N, crops, features) fc1_relu activations for crop batches."""
    if not crop_batches:
        dim = int(model.output.shape[-1])
        return np.zeros((0, CROPS_PER_FRAME, dim), dtype=np.float32)
    features = predict_batches(model, np.concatenate(crop_batches).astype(np.float32))
    return features.reshape((len(crop_batches), CROPS_PER_FRAME, -1))


def build_dataset_features(
    root: Path,
    *,
    classes: list[str],
    prepare,
    classifier: Classifier,
    feature_model,
    args: argparse.Namespace,
) -> dict:
    """Prepare replay/validation feature sets without leaking train/val images."""
    b_index = classes.index("B")
    class_files = {
        name: sorted(
            list((root / name).glob("*.png")) + list((root / name).glob("*.jpg"))
        )
        for name in classes
    }
    missing = [name for name, files in class_files.items() if not files]
    if missing:
        raise FileNotFoundError(
            f"Veri setinde görseli olmayan sınıflar: {', '.join(missing)}"
        )

    train_images: list[np.ndarray] = []
    train_labels: list[int] = []
    train_pad_images: list[np.ndarray] = []
    train_pad_labels: list[int] = []
    val_images: list[np.ndarray] = []
    val_labels: list[int] = []
    val_roles: list[str] = []

    # Eğitim ve doğrulama görselleri birbirinden bağımsız seçilir; doğrulama
    # kümesi eğitim örnek sayısından etkilenmez.
    rng_val = np.random.default_rng(int(args.seed) + 1000)
    rng_train = np.random.default_rng(int(args.seed) + 2000)

    def split_sample(
        files: list[Path], train_count: int, val_count: int
    ) -> tuple[list[Path], list[Path]]:
        val_count = min(max(0, int(val_count)), len(files))
        val_indices = set(
            int(index)
            for index in rng_val.choice(len(files), size=val_count, replace=False)
        )
        remaining = [index for index in range(len(files)) if index not in val_indices]
        train_count = min(max(0, int(train_count)), len(remaining))
        train_indices = rng_train.choice(
            remaining, size=train_count, replace=False
        )
        return (
            [files[int(index)] for index in sorted(train_indices)],
            [files[index] for index in sorted(val_indices)],
        )

    train_b, val_b = split_sample(class_files["B"], args.b_train, args.val_b)
    # Veri setindeki B'nin dikey aynası, webcam'de eller aşağıdan gelirken
    # oluşan "O'lar yukarıda" görünümünü temsil eder.  Her iki yön de B'dir.
    for path in train_b:
        image = read_image(path)
        train_images.extend([image, cv2.flip(image, 0)])
        train_labels.extend([b_index, b_index])
    for path in val_b:
        image = read_image(path)
        val_images.extend([image, cv2.flip(image, 0)])
        val_labels.extend([b_index, b_index])
        val_roles.extend(["B", "B-flip"])

    for name in classes:
        if name == "B":
            continue
        label = classes.index(name)
        train_paths, val_paths = split_sample(
            class_files[name], args.other_train, args.val_other
        )
        for path in train_paths:
            image = read_image(path)
            train_images.append(image)
            train_labels.append(label)
            if int(args.other_pad) > 0:
                train_pad_images.append(
                    padded_training_variant(image, classifier.image_size)
                )
                train_pad_labels.append(label)
        for path in val_paths:
            val_images.append(read_image(path))
            val_labels.append(label)
            val_roles.append(name)

    print(
        f"Veri seti özellikleri çıkarılıyor: {len(train_images)} eğitim, "
        f"{len(train_pad_images)} çerçeveli varyant, "
        f"{len(val_images)} doğrulama görseli ...",
        flush=True,
    )
    train_features = predict_batches(
        feature_model, np.stack([prepare(image) for image in train_images])
    )
    if train_pad_images:
        train_pad_features = predict_batches(
            feature_model, np.stack(train_pad_images)
        )
    else:
        feature_dim = int(feature_model.output.shape[-1])
        train_pad_features = np.zeros((0, feature_dim), dtype=np.float32)
    val_features = predict_batches(
        feature_model, np.stack([prepare(image) for image in val_images])
    )

    # Demo 7 kırpmanın güven ağırlıklı birleşimini kullanır; doğrulamayı da
    # aynı ön işlemeyle ölç ki rapor canlı davranışı yansıtsın.
    print(
        f"Doğrulama görsellerinin 7 kırpma özellikleri çıkarılıyor "
        f"({len(val_images) * CROPS_PER_FRAME} kırpma) ...",
        flush=True,
    )
    val_crop_features = feature_blocks(
        feature_model,
        [crop_batch(classifier, image) for image in val_images],
    )

    return {
        "train_features": train_features,
        "train_labels": np.asarray(train_labels, dtype=np.int64),
        "train_pad_features": train_pad_features,
        "train_pad_labels": np.asarray(train_pad_labels, dtype=np.int64),
        "val_features": val_features,
        "val_crop_features": val_crop_features,
        "val_labels": np.asarray(val_labels, dtype=np.int64),
        "val_roles": np.asarray(val_roles),
    }


def build_user_features(
    capture_frames: dict[Path, list[np.ndarray]],
    *,
    classifier: Classifier,
    feature_model,
) -> dict[Path, dict[str, np.ndarray]]:
    """Return per-capture eval crops (7/frame) and training crops (28/frame)."""
    print("Kullanıcı B karelerinin özellikleri çıkarılıyor ...", flush=True)
    result: dict[Path, dict[str, np.ndarray]] = {}
    for folder, frames in capture_frames.items():
        eval_batches = [crop_batch(classifier, frame) for frame in frames]
        train_batches: list[np.ndarray] = []
        for frame in frames:
            for variant in augment_b_frame(frame):
                train_batches.append(crop_batch(classifier, variant))
        eval_features = feature_blocks(feature_model, eval_batches)
        train_features = feature_blocks(feature_model, train_batches)
        result[folder] = {
            "eval": eval_features,
            # (N_frames, 4 varyant * 7 kırpma, 512) -> eğitimde düzleştirilir.
            "train": train_features.reshape(
                (len(frames), -1, train_features.shape[-1])
            ),
        }
    return result


def single_probs(head, features: np.ndarray) -> np.ndarray:
    return np.asarray(head(features.reshape((-1, features.shape[-1])), training=False))


def ensemble_probs(head, crop_features: np.ndarray) -> np.ndarray:
    """Demo ile aynı: her kırpmanın max olasılığının karesi ağırlık."""
    n, k, d = crop_features.shape
    probs = np.asarray(head(crop_features.reshape((n * k, d)), training=False))
    probs = probs.reshape((n, k, -1))
    combined = []
    for row in probs:
        weights = np.square(row.max(axis=1))
        combined.append((row * weights[:, None]).sum(axis=0) / weights.sum())
    return np.asarray(combined)


def dataset_metrics(
    head,
    *,
    val_labels: np.ndarray,
    val_roles: np.ndarray,
    val_features: np.ndarray,
    val_crop_features: np.ndarray,
    b_index: int,
    classes: list[str],
) -> dict:
    other_mask = val_labels != b_index
    b_mask = val_labels == b_index

    def summarize(probs: np.ndarray, name: str) -> dict:
        top = probs.argmax(axis=1)
        wrong = [
            [classes[int(val_labels[i])], classes[int(top[i])]]
            for i in range(len(top))
            if top[i] != val_labels[i]
        ]
        per_class = {}
        for index, cls in enumerate(classes):
            mask = val_labels == index
            if mask.any():
                per_class[cls] = float(np.mean(top[mask] == index))
        return {
            f"dataset_{name}_accuracy": float(np.mean(top == val_labels)),
            f"dataset_{name}_b_top1": float(
                np.mean(top[val_roles == "B"] == b_index)
            ),
            f"dataset_{name}_b_flipped_top1": float(
                np.mean(top[val_roles == "B-flip"] == b_index)
            ),
            f"dataset_{name}_other_accuracy": float(
                np.mean(top[other_mask] == val_labels[other_mask])
            ),
            f"dataset_{name}_non_b_to_b": int(
                np.sum((top == b_index) & other_mask)
            ),
            f"dataset_{name}_non_b_count": int(np.sum(other_mask)),
            f"dataset_{name}_non_b_mean_b_probability": float(
                np.mean(probs[other_mask, b_index])
            ),
            f"dataset_{name}_per_class_recall": per_class,
            f"dataset_{name}_errors": wrong,
        }

    center = single_probs(head, val_features)
    ensemble = ensemble_probs(head, val_crop_features)
    metrics = summarize(center, "center")
    metrics.update(summarize(ensemble, "crops7"))
    # Ortak isimler (rapor okunurluğu için merkez kırpma özeti).
    metrics.update(
        {
            "dataset_accuracy": metrics["dataset_center_accuracy"],
            "dataset_b_top1": metrics["dataset_center_b_top1"],
            "dataset_b_flipped_top1": metrics["dataset_center_b_flipped_top1"],
            "dataset_non_b_to_b": metrics["dataset_center_non_b_to_b"],
            "dataset_non_b_count": metrics["dataset_center_non_b_count"],
        }
    )
    return metrics


def user_metrics(head, crop_features: np.ndarray, b_index: int) -> dict:
    probs = ensemble_probs(head, crop_features)
    center = single_probs(head, crop_features[:, 0, :])
    return {
        "frames": int(len(probs)),
        "b_top1": float(np.mean(probs.argmax(axis=1) == b_index)),
        "mean_b_probability": float(np.mean(probs[:, b_index])),
        "b_top1_center": float(np.mean(center.argmax(axis=1) == b_index)),
        "mean_b_probability_center": float(np.mean(center[:, b_index])),
    }


def combine_user_metrics(items: list[dict]) -> dict:
    frames = sum(item["frames"] for item in items)
    if frames == 0:
        return {"frames": 0, "b_top1": 0.0, "mean_b_probability": 0.0}
    return {
        "frames": frames,
        "b_top1": float(
            sum(item["b_top1"] * item["frames"] for item in items) / frames
        ),
        "mean_b_probability": float(
            sum(item["mean_b_probability"] * item["frames"] for item in items)
            / frames
        ),
    }


def build_head(model, feature_dim: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(feature_dim,))
    x = inputs
    for name in HEAD_LAYER_NAMES:
        x = model.get_layer(name)(x)
    return tf.keras.Model(inputs, x)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    model_path = resolve(args.model)
    output_path = resolve(args.output) if args.output else model_path
    backup_path = resolve(args.backup)
    info_path = resolve(args.info)
    report_path = resolve(args.report)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Eğitilmiş model bulunamadı: {model_path}\n"
            "Önce eğitin: python training\\train.py"
        )
    if not info_path.exists():
        raise FileNotFoundError(f"model_info.json bulunamadı: {info_path}")

    # İlk kalibrasyonda temel modeli yedekle; sonraki kalibrasyonlar hep
    # yedekteki temel modelden başlasın ki düzeltmeler üst üste birikmesin.
    default_model_path = resolve("models/tsl_cnn.keras")
    default_model_arg = model_path == default_model_path
    base_path = model_path
    if output_path == model_path and backup_path != model_path:
        if backup_path.exists():
            if default_model_arg:
                base_path = backup_path
        else:
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(model_path, backup_path)
            print(f"Temel model yedeklendi: {backup_path}", flush=True)

    info = load_model_info(info_path)
    classes: list[str] = info["class_names"]
    image_size = (int(info["image_size"][0]), int(info["image_size"][1]))
    if "B" not in classes:
        raise RuntimeError("model_info.json sınıf listesinde 'B' yok.")
    b_index = classes.index("B")

    captures = discover_captures(args.captures)
    capture_frames = {folder: capture_rois(folder) for folder in captures}
    capture_count = sum(len(frames) for frames in capture_frames.values())
    if captures:
        print(f"B kayıtları: {len(captures)} klasör, {capture_count} kare", flush=True)
        for folder, frames in capture_frames.items():
            print(f"  - {folder.name}: {len(frames)} kare", flush=True)
    else:
        print(
            "Kullanıcı B kaydı bulunamadı; veri setindeki B + dikey aynasıyla "
            "kalibre edilecek. Kişisel kayıt için demoda B yaparken 'b' tuşuna basın.",
            flush=True,
        )

    dataset_root = find_class_root(resolve(args.data_dir))
    prepare = make_preparer(image_size)

    print(f"Temel model yükleniyor: {base_path.name}", flush=True)
    model = tf.keras.models.load_model(base_path, compile=False)
    output_classes = int(model.output_shape[-1])
    if output_classes != len(classes):
        raise ValueError(
            f"Model {output_classes} sınıf veriyor, model_info.json {len(classes)} "
            "sınıf listeliyor."
        )
    layer_names = {layer.name for layer in model.layers}
    missing_layers = [
        name for name in ("fc1_relu",) + HEAD_LAYER_NAMES if name not in layer_names
    ]
    if missing_layers:
        raise RuntimeError(
            "Bu model beklenen başlık katmanlarını içermiyor: "
            + ", ".join(missing_layers)
        )
    feature_model = tf.keras.Model(model.input, model.get_layer("fc1_relu").output)
    classifier = Classifier(model, classes, image_size)
    head_layers = [model.get_layer(name) for name in HEAD_LAYER_NAMES]
    base_head_weights = [layer.get_weights() for layer in head_layers]

    def reset_head() -> None:
        for layer, weights in zip(head_layers, base_head_weights):
            layer.set_weights(weights)

    tf.keras.utils.set_random_seed(args.seed)

    dataset = build_dataset_features(
        dataset_root,
        classes=classes,
        prepare=prepare,
        classifier=classifier,
        feature_model=feature_model,
        args=args,
    )
    user_features = build_user_features(
        capture_frames, classifier=classifier, feature_model=feature_model
    )

    feature_dim = int(feature_model.output.shape[-1])

    def train_head(
        *,
        epochs: int,
        capture_frames_subset: list[np.ndarray] | None = None,
    ) -> tf.keras.Model:
        reset_head()
        tf.keras.utils.set_random_seed(args.seed)
        head = build_head(model, feature_dim)
        xs = [dataset["train_features"]]
        ys = [dataset["train_labels"]]
        other_pad = max(0, int(args.other_pad))
        if len(dataset["train_pad_features"]):
            for _ in range(other_pad):
                xs.append(dataset["train_pad_features"])
                ys.append(dataset["train_pad_labels"])
        if capture_frames_subset is None:
            for folder in captures:
                feats = user_features[folder]["train"].reshape((-1, feature_dim))
                for _ in range(max(0, int(args.user_weight))):
                    xs.append(feats)
                    ys.append(np.full(len(feats), b_index, dtype=np.int64))
        else:
            for feats in capture_frames_subset:
                feats = np.asarray(feats, dtype=np.float32).reshape((-1, feature_dim))
                for _ in range(max(0, int(args.user_weight))):
                    xs.append(feats)
                    ys.append(np.full(len(feats), b_index, dtype=np.int64))
        x_train = np.concatenate(xs)
        y_train = np.concatenate(ys)
        head.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=float(args.learning_rate)),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        head.fit(
            x_train,
            y_train,
            batch_size=HEAD_BATCH_SIZE,
            epochs=max(1, int(epochs)),
            shuffle=True,
            verbose=0,
        )
        return head

    report: dict = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "base_model": str(base_path),
        "output_model": str(output_path),
        "dataset_root": str(dataset_root),
        "captures": [str(folder) for folder in captures],
        "arguments": {
            "epochs": args.epochs,
            "user_weight": args.user_weight,
            "b_train": args.b_train,
            "other_train": args.other_train,
            "other_pad": max(0, int(args.other_pad)),
            "other_pad_scale": PADDED_TRAIN_SCALE,
            "val_b": args.val_b,
            "val_other": args.val_other,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "b_vertical_flip": True,
            "user_crops": CROPS_PER_FRAME,
        },
    }

    epochs = max(1, int(args.epochs))
    if len(captures) >= 2:
        # Her kaydı sırayla dışarıda bırakıp bağımsız B doğruluğunu ölç.
        print("Kayıtlar arası çapraz doğrulama (leave-one-capture-out):", flush=True)
        cv_results = {}
        for held_out in captures:
            train_on = [folder for folder in captures if folder != held_out]
            fold_head = train_head(
                epochs=epochs,
                capture_frames_subset=[
                    user_features[folder]["train"] for folder in train_on
                ],
            )
            result = user_metrics(
                fold_head, user_features[held_out]["eval"], b_index
            )
            cv_results[held_out.name] = result
            print(
                f"  {held_out.name}: 7 kırpma B top1 {result['b_top1'] * 100:.1f}% "
                f"(ort. B olasılığı {result['mean_b_probability'] * 100:.1f}%, "
                f"{result['frames']} kare)",
                flush=True,
            )
        report["leave_one_capture_out"] = cv_results
    elif len(captures) == 1:
        folder = captures[0]
        frames = user_features[folder]
        frame_blocks = frames["train"]  # (N, 28, 512)
        if len(frame_blocks) >= 2:
            print("Tek kayıt: kare bazlı çapraz doğrulama (çift/tek kareler):", flush=True)
            folds = {}
            items = []
            for tag, train_idx, eval_idx in (
                ("even_to_odd", list(range(0, len(frame_blocks), 2)), list(range(1, len(frame_blocks), 2))),
                ("odd_to_even", list(range(1, len(frame_blocks), 2)), list(range(0, len(frame_blocks), 2))),
            ):
                if not train_idx or not eval_idx:
                    continue
                fold_head = train_head(
                    epochs=epochs,
                    capture_frames_subset=[frame_blocks[i] for i in train_idx],
                )
                result = user_metrics(
                    fold_head, frames["eval"][eval_idx], b_index
                )
                folds[tag] = result
                items.append(result)
                print(
                    f"  {tag}: 7 kırpma B top1 {result['b_top1'] * 100:.1f}% "
                    f"(ort. B olasılığı {result['mean_b_probability'] * 100:.1f}%, "
                    f"{result['frames']} kare)",
                    flush=True,
                )
            if items:
                report["single_capture_frame_split"] = {
                    "folds": folds,
                    "combined": combine_user_metrics(items),
                }
        else:
            print(
                "Not: Tek kayıtta çapraz doğrulama için en az 2 kare gerekir.",
                flush=True,
            )
    else:
        print(
            "Not: Bağımsız B doğrulaması için demoda B yaparken 'b' ile kayıt "
            "alabilirsiniz. Şimdilik yalnızca veri seti doğrulaması raporlanacak.",
            flush=True,
        )

    print("Başlık kalibre ediliyor ...", flush=True)
    head = train_head(epochs=epochs)
    report["dataset_holdout"] = dataset_metrics(
        head,
        val_labels=dataset["val_labels"],
        val_roles=dataset["val_roles"],
        val_features=dataset["val_features"],
        val_crop_features=dataset["val_crop_features"],
        b_index=b_index,
        classes=classes,
    )
    if captures:
        per_capture = {
            folder.name: user_metrics(head, user_features[folder]["eval"], b_index)
            for folder in captures
        }
        all_items = list(per_capture.values())
        combined = combine_user_metrics(all_items)
        report["user_captures"] = {
            "frames": combined["frames"],
            "b_top1": combined["b_top1"],
            "mean_b_probability": combined["mean_b_probability"],
            "per_capture": per_capture,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)
    report["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    data = report["dataset_holdout"]
    print("-" * 70)
    print("Veri seti doğrulama (ayrılmış görseller):")
    for label, key in (("Merkez kırpma", "center"), ("7 kırpma topluluğu", "crops7")):
        print(
            f"  {label}: genel {data[f'dataset_{key}_accuracy'] * 100:.2f}% | "
            f"B normal {data[f'dataset_{key}_b_top1'] * 100:.1f}% | "
            f"B dikey ayna {data[f'dataset_{key}_b_flipped_top1'] * 100:.1f}% | "
            f"B olmayan -> B {data[f'dataset_{key}_non_b_to_b']}/"
            f"{data[f'dataset_{key}_non_b_count']}"
        )
    if "user_captures" in report:
        print("Kullanıcı B kayıtları (7 kırpma topluluğu):")
        for name, values in report["user_captures"]["per_capture"].items():
            print(
                f"  {name}: B top1 {values['b_top1'] * 100:.1f}% "
                f"({values['frames']} kare, ort. B olasılığı "
                f"{values['mean_b_probability'] * 100:.1f}%)"
            )
    print("-" * 70)
    print(f"Kalibre model kaydedildi: {output_path}", flush=True)
    print(f"Rapor: {report_path}", flush=True)
    if output_path == model_path:
        print("Demo artık varsayılan olarak kalibre edilmiş modeli kullanır.")
        if backup_path.exists():
            print(f"Temel modele dönmek için: copy \"{backup_path}\" \"{model_path}\"")
    else:
        print(
            f"Demoyu kalibre modelle açmak için: "
            f"python realtime_demo\\webcam_demo.py --model \"{output_path}\""
        )
    print("Bitti.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
