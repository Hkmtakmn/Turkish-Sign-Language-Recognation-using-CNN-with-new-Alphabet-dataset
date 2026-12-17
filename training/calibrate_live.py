"""Canlı webcam kayıtlarıyla çok sınıflı başlık kalibrasyonu.

Veri setindeki 64x64 görseller ile kullanıcının kameradan topladığı canlı
kareleri birleştirir; evrişim katmanlarını dondurup yalnızca son
sınıflandırma katmanlarını (fc2 ... classification) yeniden eğitir.  Böylece
hem veri seti doğruluğu korunur hem de model kullanıcının kendi el pozisyonu,
ölçeği, ışığı ve arka planıyla yaptığı harfleri öğrenir.

Kaynaklar (varsayılan olarak ``results/`` altından otomatik bulunur):

* ``live_capture_*/metadata.json`` — ``training/collect_live.py`` ile alınan
  yönlendirmeli kayıtlar (her harf ayrı klasör, ham 640x480 kareler; demo
  ROI'si ve 7 kırpma ön işlemesiyle özellik çıkarılır),
* ``b_capture_*`` — demoda ``b`` tuşuyla alınan eski B kayıtları (hazır ROI
  kareleri, B etiketiyle eklenir).

Veri seti tarafı ``training/calibrate_b.py`` ile aynıdır: tüm sınıflardan
görseller, B'nin dikey aynası, diğer sınıfların 0.74 ölçekli çerçeveli
varyantları.  Canlı kareler yatay aynayla (B ayrıca dikey ayna ve 180°
dönüşle) çoğaltılır; 7 kırpmanın her biri ayrı eğitim örneğidir.

Değerlendirme:

* veri seti doğrulaması (ayrılmış görseller, merkez ve 7 kırpma),
* canlı kayıtlarda kare-bazlı çapraz doğrulama: her harfin çift/tek indisli
  kareleri sırayla dışarıda bırakılır; raporlanan canlı doğruluk yalnızca
  eğitimde görülmemiş kareler üzerindendir.

Kullanım (depo kökünden):

    python training\\calibrate_live.py
    python training\\calibrate_live.py --captures results\\live_capture_20261216_185434
    python training\\calibrate_live.py --epochs 35 --user-weight 2 --other-pad 1
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = Path(__file__).resolve().parent
for _path in (REPO_ROOT, TRAINING_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import calibrate_b as cb  # noqa: E402
from realtime_demo.webcam_demo import Classifier, roi_square  # noqa: E402
from utils.dataset import find_class_root, load_model_info  # noqa: E402

cv2.setNumThreads(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Veri seti + canlı webcam kayıtlarıyla son sınıflandırma "
            "katmanlarını kalibre edin."
        )
    )
    parser.add_argument(
        "--model",
        default="models/tsl_cnn.keras",
        help="Temel model (varsayılan: models/tsl_cnn.keras; varsayılan yolda "
        "models/tsl_cnn.base.keras yedeği varsa ondan başlanır).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Kalibre modelin yolu (varsayılan: --model ile aynı dosya).",
    )
    parser.add_argument(
        "--backup",
        default="models/tsl_cnn.base.keras",
        help="Temel model yedeği (varsayılan: models/tsl_cnn.base.keras).",
    )
    parser.add_argument(
        "--info",
        default="models/model_info.json",
        help="Sınıf listesi ve görüntü boyutu.",
    )
    parser.add_argument(
        "--captures",
        nargs="*",
        default=None,
        help=(
            "Kayıt klasörleri (varsayılan: results/live_capture_* ve "
            "results/b_capture_* klasörlerinin tümü)."
        ),
    )
    parser.add_argument(
        "--data-dir", default="dataset", help="Veri seti kökü (varsayılan: dataset)."
    )
    parser.add_argument("--epochs", type=int, default=35, help="Kafa eğitimi turu (35).")
    parser.add_argument(
        "--user-weight",
        type=int,
        default=2,
        help="Canlı kare örneklerinin kayıp ağırlığı (varsayılan: 2).",
    )
    parser.add_argument(
        "--b-train",
        type=int,
        default=400,
        help="Eğitimde kullanılacak veri seti B görseli sayısı (400).",
    )
    parser.add_argument(
        "--other-train",
        type=int,
        default=120,
        help="Diğer her sınıftan eğitimde kullanılacak görsel sayısı (120).",
    )
    parser.add_argument(
        "--other-pad",
        type=int,
        default=1,
        help="Diğer sınıfların 0.74 ölçekli çerçeveli varyant kopya sayısı (1).",
    )
    parser.add_argument("--val-b", type=int, default=100, help="B doğrulama görseli (100).")
    parser.add_argument(
        "--val-other", type=int, default=20, help="Diğer sınıflardan doğrulama (20)."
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
        default="results/live_calibration.json",
        help="Kalibrasyon raporunun yazılacağı JSON dosyası.",
    )
    parser.add_argument(
        "--no-cv",
        action="store_true",
        help="Kare-bazlı canlı çapraz doğrulamayı atla (daha hızlı).",
    )
    return parser.parse_args()


def discover_captures(requested: list[str] | None) -> list[Path]:
    if requested is not None:
        if not requested:
            return []
        folders = [cb.resolve(item) for item in requested]
        missing = [str(folder) for folder in folders if not folder.is_dir()]
        if missing:
            raise FileNotFoundError(f"Kayıt klasörü bulunamadı: {', '.join(missing)}")
        return folders

    results = REPO_ROOT / "results"
    if not results.is_dir():
        return []
    live = [
        folder
        for folder in sorted(results.glob("live_capture_*"))
        if folder.is_dir() and (folder / "metadata.json").exists()
    ]
    b_only = [
        folder
        for folder in sorted(results.glob("b_capture_*"))
        if folder.is_dir() and cb.roi_files(folder)
    ]
    return live + b_only


def load_capture_classes(folder: Path) -> list[str]:
    meta_path = folder / "metadata.json"
    if not meta_path.exists():
        return ["B"]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return [str(name) for name in meta.get("classes", [])]


def read_frame(path: Path) -> np.ndarray:
    return cb.read_image(path)


def load_live_frames(
    folder: Path, classes: list[str]
) -> list[tuple[str, Path, np.ndarray]]:
    """Kayıt klasöründeki kareleri (harf, kaynak, ROI RGB) olarak döndür."""
    meta_path = folder / "metadata.json"
    result: list[tuple[str, Path, np.ndarray]] = []
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ratio = float(meta.get("roi_ratio", 0.90))
        offset_y = float(meta.get("roi_offset_y", 0.0))
        folder_map = meta.get("folders") or {}
        for name in meta.get("classes", []):
            if name not in classes:
                continue
            sub = folder / str(folder_map.get(name, name))
            files = sorted(sub.glob("frame_*.jpg")) + sorted(sub.glob("frame_*.png"))
            for path in files:
                bgr = read_frame(path)
                roi_bgr, _ = roi_square(bgr, ratio, offset_y)
                rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
                result.append((name, folder, np.ascontiguousarray(rgb)))
    else:
        # Eski b_capture_* klasörleri: roi_*.jpg zaten ROI karesidir.
        for path in cb.roi_files(folder):
            bgr = read_frame(path)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            result.append(("B", folder, np.ascontiguousarray(rgb)))
    return result


def roi_variants(roi_rgb: np.ndarray, label: str) -> list[np.ndarray]:
    """Canlı kare için geçerli aynalar.

    Yatay ayna her harf için geçerlidir (kullanıcı sol/sağ elini kullanabilir;
    önizleme aynalıdır).  B ayrıca dikey aynası ve 180° dönüşüyle öğrenilir:
    O ellerinin aşağıdan mı yukarıdan mı geldiği B'de aynı harftir.
    """
    variants = [roi_rgb, cv2.flip(roi_rgb, 1)]
    if label == "B":
        variants += [cv2.flip(roi_rgb, 0), cv2.rotate(roi_rgb, cv2.ROTATE_180)]
    return [np.ascontiguousarray(v) for v in variants]


def build_live_features(
    captures: list[Path],
    *,
    classes: list[str],
    classifier: Classifier,
    feature_model,
) -> dict:
    """Her canlı kare için değerlendirme (7 kırpma) ve eğitim özellikleri."""
    records: list[dict] = []
    for folder in captures:
        frames = load_live_frames(folder, classes)
        if not frames:
            continue
        print(
            f"  {folder.name}: {len(frames)} kare, "
            f"{len({name for name, _, _ in frames})} harf",
            flush=True,
        )
        eval_batches: list[np.ndarray] = []
        train_batches: list[np.ndarray] = []
        variant_counts: list[int] = []
        for name, _, roi in frames:
            eval_batches.append(classifier.crops_for_roi(roi)[0])
            variants = roi_variants(roi, name)
            variant_counts.append(len(variants))
            for variant in variants:
                train_batches.append(classifier.crops_for_roi(variant)[0])
        eval_features = cb.feature_blocks(feature_model, eval_batches)
        train_features = cb.feature_blocks(feature_model, train_batches)
        offset = 0
        for index, ((name, source, _), variant_count) in enumerate(
            zip(frames, variant_counts)
        ):
            block = train_features[offset : offset + variant_count]
            offset += variant_count
            records.append(
                {
                    "label": classes.index(name),
                    "class": name,
                    "source": source.name,
                    "frame_index": sum(
                        1
                        for other in records
                        if other["class"] == name and other["source"] == source.name
                    ),
                    "eval": eval_features[index],  # (7, dim)
                    "train": block.reshape((-1, block.shape[-1])),  # (V*7, dim)
                }
            )
    return records


def slice_records(records: list[dict], indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
    if not indices:
        dim = records[0]["train"].shape[-1] if records else 1
        return np.zeros((0, dim), np.float32), np.zeros((0,), np.int64)
    feats = np.concatenate([records[i]["train"] for i in indices], axis=0)
    labels = np.concatenate(
        [np.full(len(records[i]["train"]), records[i]["label"], dtype=np.int64) for i in indices]
    )
    return feats, labels


def live_metrics(head, records: list[dict], classes: list[str]) -> dict:
    if not records:
        return {"frames": 0, "accuracy": 0.0}
    eval_features = np.stack([record["eval"] for record in records])
    y = np.asarray([record["label"] for record in records], dtype=np.int64)
    probs = cb.ensemble_probs(head, eval_features)
    center = cb.single_probs(head, eval_features[:, 0, :])
    top = probs.argmax(axis=1)
    center_top = center.argmax(axis=1)

    def summarize(tag: str, predictions: np.ndarray, scores: np.ndarray) -> dict:
        per_class = {}
        for index, name in enumerate(classes):
            mask = y == index
            if mask.any():
                per_class[name] = round(float(np.mean(predictions[mask] == index)), 4)
        pairs = Counter(
            (classes[int(t)], classes[int(p)])
            for t, p in zip(y, predictions)
            if t != p
        )
        errors = [
            {"true": true, "pred": pred, "count": int(count)}
            for (true, pred), count in pairs.most_common()
        ]
        true_probs = scores[np.arange(len(y)), y]
        return {
            f"{tag}_accuracy": float(np.mean(predictions == y)),
            f"{tag}_per_class_recall": per_class,
            f"{tag}_errors": errors,
            f"{tag}_mean_true_probability": float(np.mean(true_probs)),
        }

    metrics = {
        "frames": int(len(y)),
        "class_count": len({record["class"] for record in records}),
    }
    metrics.update(summarize("crops7", top, probs))
    metrics.update(summarize("center", center_top, center))
    # Sık karışan sınıflar için genel yanlış-pozitif sayıları.
    false_as = {}
    for index, name in enumerate(classes):
        mask = (top == index) & (y != index)
        if mask.any():
            false_as[name] = int(mask.sum())
    metrics["false_top1_counts"] = false_as
    metrics["mean_confidence"] = float(np.mean(probs.max(axis=1)))
    return metrics


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    model_path = cb.resolve(args.model)
    output_path = cb.resolve(args.output) if args.output else model_path
    backup_path = cb.resolve(args.backup)
    info_path = cb.resolve(args.info)
    report_path = cb.resolve(args.report)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Eğitilmiş model bulunamadı: {model_path}\n"
            "Önce eğitin: python training\\train.py"
        )
    if not info_path.exists():
        raise FileNotFoundError(f"model_info.json bulunamadı: {info_path}")

    default_model_path = cb.resolve("models/tsl_cnn.keras")
    base_path = model_path
    if output_path == model_path and backup_path != model_path:
        if backup_path.exists():
            if model_path == default_model_path:
                base_path = backup_path
        else:
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(model_path, backup_path)
            print(f"Temel model yedeklendi: {backup_path}", flush=True)

    info = load_model_info(info_path)
    classes: list[str] = [str(name) for name in info["class_names"]]
    image_size = (int(info["image_size"][0]), int(info["image_size"][1]))
    if "B" not in classes:
        raise RuntimeError("model_info.json sınıf listesinde 'B' yok.")

    captures = discover_captures(args.captures)
    captures = [folder for folder in captures if load_live_frames(folder, classes)]
    if not captures:
        print(
            "Canlı kayıt bulunamadı. Önce yönlendirmeli kayıt alın:\n"
            "  python training\\collect_live.py",
            file=sys.stderr,
        )
        return 1

    print(f"Canlı kayıtlar ({len(captures)} klasör):", flush=True)
    for folder in captures:
        names = [name for name, _, _ in load_live_frames(folder, classes)]
        print(
            f"  - {folder.name}: {len(names)} kare, "
            f"{len(set(names))} harf",
            flush=True,
        )

    dataset_root = find_class_root(cb.resolve(args.data_dir))
    prepare = cb.make_preparer(image_size)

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
        name for name in ("fc1_relu",) + cb.HEAD_LAYER_NAMES if name not in layer_names
    ]
    if missing_layers:
        raise RuntimeError(
            "Bu model beklenen başlık katmanlarını içermiyor: "
            + ", ".join(missing_layers)
        )
    feature_model = tf.keras.Model(model.input, model.get_layer("fc1_relu").output)
    classifier = Classifier(model, classes, image_size)
    feature_dim = int(feature_model.output.shape[-1])
    head_layers = [model.get_layer(name) for name in cb.HEAD_LAYER_NAMES]
    base_head_weights = [layer.get_weights() for layer in head_layers]

    def reset_head() -> None:
        for layer, weights in zip(head_layers, base_head_weights):
            layer.set_weights(weights)

    tf.keras.utils.set_random_seed(args.seed)

    dataset = cb.build_dataset_features(
        dataset_root,
        classes=classes,
        prepare=prepare,
        classifier=classifier,
        feature_model=feature_model,
        args=args,
    )

    print("Canlı kare özellikleri çıkarılıyor ...", flush=True)
    records = build_live_features(
        captures,
        classes=classes,
        classifier=classifier,
        feature_model=feature_model,
    )
    print(f"Toplam {len(records)} canlı kare hazır.", flush=True)

    user_rows_all, user_labels_all = slice_records(records, list(range(len(records))))
    dataset_xs = [dataset["train_features"]]
    dataset_ys = [dataset["train_labels"]]
    other_pad = max(0, int(args.other_pad))
    if len(dataset["train_pad_features"]):
        for _ in range(other_pad):
            dataset_xs.append(dataset["train_pad_features"])
            dataset_ys.append(dataset["train_pad_labels"])

    def train_head(*, epochs: int, indices: list[int] | None = None) -> tf.keras.Model:
        reset_head()
        tf.keras.utils.set_random_seed(args.seed)
        head = cb.build_head(model, feature_dim)
        xs = list(dataset_xs)
        ys = list(dataset_ys)
        if indices is None:
            user_x, user_y = user_rows_all, user_labels_all
        else:
            user_x, user_y = slice_records(records, indices)
        for _ in range(max(0, int(args.user_weight))):
            if len(user_x):
                xs.append(user_x)
                ys.append(user_y)
        x_train = np.concatenate(xs).astype(np.float32)
        y_train = np.concatenate(ys).astype(np.int64)
        head.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=float(args.learning_rate)),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        head.fit(
            x_train,
            y_train,
            batch_size=cb.HEAD_BATCH_SIZE,
            epochs=max(1, int(epochs)),
            shuffle=True,
            verbose=0,
        )
        return head

    records_by_key = records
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
            "other_pad": other_pad,
            "other_pad_scale": cb.PADDED_TRAIN_SCALE,
            "val_b": args.val_b,
            "val_other": args.val_other,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "live_augmentation": {
                "others": ["normal", "hflip"],
                "B": ["normal", "hflip", "vflip", "rot180"],
            },
            "live_crops": cb.CROPS_PER_FRAME,
        },
        "live_capture_summary": {
            "frames": len(records),
            "classes_with_frames": sorted({record["class"] for record in records}),
            "per_class_frames": dict(
                sorted(Counter(record["class"] for record in records).items())
            ),
        },
    }

    epochs = max(1, int(args.epochs))
    if not args.no_cv and len(records) >= 4:
        print("Canlı kare-bazlı çapraz doğrulama (çift/tek kareler):", flush=True)
        fold_tags = (("even_to_odd", 0, 1), ("odd_to_even", 1, 0))
        folds_report: dict[str, dict] = {}
        fold_records_all: list[list[dict]] = []
        for tag, train_mod, eval_mod in fold_tags:
            train_indices = [
                i
                for i, record in enumerate(records_by_key)
                if record["frame_index"] % 2 == train_mod
            ]
            eval_indices = [
                i
                for i, record in enumerate(records_by_key)
                if record["frame_index"] % 2 == eval_mod
            ]
            if not train_indices or not eval_indices:
                continue
            fold_head = train_head(epochs=epochs, indices=train_indices)
            fold_eval_records = [records_by_key[i] for i in eval_indices]
            fold_metrics = live_metrics(fold_head, fold_eval_records, classes)
            folds_report[tag] = fold_metrics
            fold_records_all.append(fold_eval_records)
            print(
                f"  {tag}: {fold_metrics['crops7_accuracy'] * 100:.1f}% "
                f"({fold_metrics['frames']} dışarıda kare, 7 kırpma)",
                flush=True,
            )
        report["live_frame_split_cv"] = {"folds": folds_report}
        if fold_records_all:
            # Tüm dışarıda karelerin birleşik doğruluğu: her kare tam bir kez
            # değerlendirilir; accuracy ağırlıklı ortalamadır.
            combined_frames = [record for fold in fold_records_all for record in fold]
            pooled = _pooled_metrics(folds_report, classes, combined_frames)
            report["live_frame_split_cv"]["combined"] = pooled
            print(
                f"  Birleşik canlı CV doğruluğu: "
                f"{pooled.get('crops7_accuracy', 0.0) * 100:.1f}% "
                f"({pooled.get('frames', 0)} kare)",
                flush=True,
            )

    print("Başlık kalibre ediliyor ...", flush=True)
    head = train_head(epochs=epochs)
    report["dataset_holdout"] = cb.dataset_metrics(
        head,
        val_labels=dataset["val_labels"],
        val_roles=dataset["val_roles"],
        val_features=dataset["val_features"],
        val_crop_features=dataset["val_crop_features"],
        b_index=classes.index("B"),
        classes=classes,
    )
    report["live_captures_fit"] = live_metrics(head, records, classes)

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
    if "live_frame_split_cv" in report:
        pooled = report["live_frame_split_cv"].get("combined", {})
        if pooled:
            print(
                f"Canlı kare CV (dışarıda kareler): "
                f"{pooled.get('crops7_accuracy', 0.0) * 100:.1f}% "
                f"({pooled.get('frames', 0)} kare)"
            )
            recall = pooled.get("crops7_per_class_recall", {})
            print(
                "  Harf bazlı: "
                + " ".join(f"{name}={value * 100:.0f}%" for name, value in recall.items())
            )
            errors = pooled.get("crops7_errors", [])
            if errors:
                print(
                    "  Karışanlar: "
                    + " ".join(
                        f"{item['true']}->{item['pred']}:{item['count']}"
                        for item in errors[:12]
                    )
                )
    print("-" * 70)
    print(f"Kalibre model kaydedildi: {output_path}", flush=True)
    print(f"Rapor: {report_path}", flush=True)
    if output_path == model_path:
        print("Demo artık varsayılan olarak kalibre edilmiş modeli kullanır.")
    print("Bitti.", flush=True)
    return 0


def _pooled_metrics(
    folds_report: dict[str, dict], classes: list[str], combined_frames: list[dict]
) -> dict:
    """Katların dışarıda kalan karelerini birleştirerek havuzlanmış metrikler.

    Her kat kendi eğitim başlığıyla tahmin ürettiği için olasılıkları yeniden
    hesaplamak yerine kat başına kaydedilen hata/recall değerlerini kare
    sayısıyla ağırlıklı birleştirir.  Karışıklık sayıları katlardan toplanır.
    """
    total_frames = sum(int(item.get("frames", 0)) for item in folds_report.values())
    if total_frames == 0:
        return {"frames": 0}
    accuracy = sum(
        float(item.get("crops7_accuracy", 0.0)) * int(item.get("frames", 0))
        for item in folds_report.values()
    ) / total_frames
    center_accuracy = sum(
        float(item.get("center_accuracy", 0.0)) * int(item.get("frames", 0))
        for item in folds_report.values()
    ) / total_frames
    class_totals = Counter(record["class"] for record in combined_frames)
    # Toplam hata sayılarından sınıf başına doğruyu türet.
    wrong_by_true = Counter()
    errors_agg = Counter()
    false_pos = Counter()
    for item in folds_report.values():
        for err in item.get("crops7_errors", []):
            count = int(err["count"])
            wrong_by_true[err["true"]] += count
            errors_agg[(err["true"], err["pred"])] += count
            false_pos[err["pred"]] += count
    recalls = {}
    for name, total in class_totals.items():
        recalls[name] = round(max(0.0, (total - wrong_by_true[name]) / total), 4)
    errors = [
        {"true": true, "pred": pred, "count": int(count)}
        for (true, pred), count in errors_agg.most_common()
    ]
    return {
        "frames": int(total_frames),
        "crops7_accuracy": float(accuracy),
        "center_accuracy": float(center_accuracy),
        "crops7_per_class_recall": recalls,
        "crops7_errors": errors,
        "false_top1_counts": {name: int(count) for name, count in false_pos.items()},
    }


if __name__ == "__main__":
    raise SystemExit(main())
