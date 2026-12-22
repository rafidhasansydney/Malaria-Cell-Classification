"""Phase 2: reproducible basic CNN training on the locked Phase 1 split."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from src.malaria_data import (
    CLASSES, IMAGE_SIZE, SEED, collect_records, download_sources, sha256_file,
    split_records, verify_disjoint, write_csv,
)

MANIFEST_SHA256 = "47878504bfbe3135b57c519350febe10f1c97b5b0266757dec51ca3a54758fc1"
SOURCE_HASHES = {
    "cell_images.zip": "0a949556b2414159b5100192609805376654c4266d8d187be9b1922fad43c668",
    "patientid_cellmapping_parasitized.csv": "d0367e513397404e980baee2a641bce9ce329a22e62ea9007962dfca2f8418d3",
    "patientid_cellmapping_uninfected.csv": "a8577b21e7154724f4bbd18326218e2c63a99b22ab372b79a7530d36df6dab78",
}
EXPECTED_COUNTS = {"train": (9656, 9599), "validation": (2055, 2100), "test": (2068, 2080)}
MANIFEST_FIELDS = ("path", "class_name", "label", "patient_id", "c_group", "group_id", "width", "height", "pixel_sha256", "split")
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 0.001


def read_locked_manifest(path):
    """Accept only the exactly verified Phase 1 manifest and class counts."""
    if sha256_file(path) != MANIFEST_SHA256:
        raise ValueError("Manifest SHA-256 differs from the verified Phase 1 split. Stop before training.")
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    verify_disjoint(rows)
    for row in rows:
        row["label"] = int(row["label"])
        if CLASSES[row["class_name"]] != row["label"]:
            raise ValueError("Label mapping mismatch.")
    counts = {split: tuple(sum(row["split"] == split and row["label"] == label for row in rows) for label in (0, 1))
              for split in EXPECTED_COUNTS}
    if counts != EXPECTED_COUNTS or len(rows) != 27558:
        raise ValueError(f"Unexpected split counts: {counts}")
    return rows


def prepare_locked_data(raw_dir, manifest_dir):
    """Recreate Phase 1 from official assets, then require its exact manifest hash."""
    raw_dir, manifest_dir = Path(raw_dir), Path(manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    downloads = download_sources(raw_dir)
    for name, expected in SOURCE_HASHES.items():
        if sha256_file(downloads / name) != expected:
            raise ValueError(f"Source file changed since Phase 1: {name}")
    print("Verified original source file hashes. Recreating the locked split...")
    records, excluded, _ = collect_records(raw_dir)
    if excluded:
        raise ValueError("Duplicate audit differs from the verified Phase 1 run.")
    manifest = split_records(records, seed=SEED)
    path = manifest_dir / "manifest.csv"
    write_csv(path, manifest, MANIFEST_FIELDS)
    rows = read_locked_manifest(path)
    print(f"Locked manifest verified: {len(rows):,} unique images; no split leakage.")
    return path


def step_learning_rate(epoch, current_lr):
    """Halve the initial learning rate every five epochs, with a lower bound."""
    return max(1e-5, LEARNING_RATE * (0.5 ** (epoch // 5)))


def make_dataset(rows, raw_dir, split, batch_size=BATCH_SIZE):
    """Build a streaming TensorFlow dataset; test images excluded from Phase 2."""
    import tensorflow as tf

    if split not in ("train", "validation"):
        raise ValueError("Phase 2 is restricted to train and validation; testing is reserved for Phase 5.")
    chosen = [row for row in rows if row["split"] == split]
    paths = [str(Path(raw_dir) / row["path"]) for row in chosen]
    labels = [row["label"] for row in chosen]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if split == "train":
        # Shuffle filenames before decoding to avoid a large in-memory image buffer.
        dataset = dataset.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)

    def decode(path, label):
        image = tf.io.decode_png(tf.io.read_file(path), channels=3)
        image = tf.image.convert_image_dtype(image, tf.float32)
        image = tf.image.resize_with_pad(image, IMAGE_SIZE, IMAGE_SIZE, antialias=True)
        image = tf.ensure_shape(tf.clip_by_value(image, 0.0, 1.0), (IMAGE_SIZE, IMAGE_SIZE, 3))
        return image, tf.cast(label, tf.float32)

    options = tf.data.Options()
    options.experimental_deterministic = True
    return (dataset.with_options(options).map(decode, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE))


def build_basic_cnn(seed=SEED):
    """Basic convolutional classifier, with no pretrained weights."""
    import tensorflow as tf

    layers = tf.keras.layers
    inputs = layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="normalized_rgb")
    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(12 / 360, fill_mode="constant", fill_value=0.0, seed=seed + 1),
        layers.RandomBrightness(0.08, value_range=(0.0, 1.0), seed=seed + 2),
    ], name="training_augmentation")
    x = augmentation(inputs)  # Keras uses this only in training mode.
    for index, filters in enumerate((32, 64, 128), 1):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv_{index}a")(x)
        x = layers.BatchNormalization(name=f"bn_{index}a")(x)
        x = layers.ReLU(name=f"relu_{index}a")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv_{index}b")(x)
        x = layers.BatchNormalization(name=f"bn_{index}b")(x)
        x = layers.ReLU(name=f"relu_{index}b")(x)
        x = layers.MaxPooling2D(2, name=f"pool_{index}")(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu", name="final_conv")(x)
    x = layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = layers.Dense(64, activation="relu", name="classifier_dense")(x)
    x = layers.Dropout(0.30, seed=seed + 3, name="dropout")(x)
    output = layers.Dense(1, activation="sigmoid", dtype="float32", name="parasitized_probability")(x)
    model = tf.keras.Model(inputs, output, name="basic_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss=tf.keras.losses.BinaryCrossentropy(),
                  metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                           tf.keras.metrics.Precision(name="precision"),
                           tf.keras.metrics.Recall(name="recall"), tf.keras.metrics.AUC(name="auc")])
    return model


def make_callbacks(run_dir, schedule="adaptive"):
    import tensorflow as tf

    callbacks = tf.keras.callbacks
    run_dir = Path(run_dir)
    if schedule == "adaptive":
        lr_callback = callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5,
                                                 patience=2, min_lr=1e-5, verbose=1)
    elif schedule == "step":
        lr_callback = callbacks.LearningRateScheduler(step_learning_rate, verbose=1)
    else:
        raise ValueError("Learning-rate schedule must be adaptive or step.")
    # Only one LR controller is used, so the two policies never conflict.
    return [lr_callback, callbacks.ModelCheckpoint(str(run_dir / "best_cnn.keras"), monitor="val_loss",
                                                   mode="min", save_best_only=True, verbose=1),
            callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=5, restore_best_weights=True, verbose=1),
            callbacks.CSVLogger(str(run_dir / "training_history.csv")), callbacks.TerminateOnNaN()]


def validation_statistics(labels, probabilities, threshold=0.5):
    """Classification metrics at a fixed threshold, not optimized on test data."""
    y = np.asarray(labels).reshape(-1)
    p = np.asarray(probabilities).reshape(-1)
    if len(y) != len(p) or not len(y) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probability array.")
    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("Labels must be binary.")
    pred = (p >= threshold).astype(int)
    tn, fp = int(np.sum((y == 0) & (pred == 0))), int(np.sum((y == 0) & (pred == 1)))
    fn, tp = int(np.sum((y == 1) & (pred == 0))), int(np.sum((y == 1) & (pred == 1)))
    divide = lambda a, b: a / b if b else 0.0
    return {"threshold": threshold, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": divide(tp + tn, len(y)), "precision": divide(tp, tp + fp),
            "recall": divide(tp, tp + fn), "specificity": divide(tn, tn + fp),
            "f1": divide(2 * tp, 2 * tp + fp + fn)}


def plot_training(history, stats, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = history.history
    epochs = np.arange(1, len(h["loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, key, label in [(axes[0], "loss", "Binary cross-entropy"), (axes[1], "accuracy", "Accuracy")]:
        ax.plot(epochs, h[key], label="Train")
        ax.plot(epochs, h[f"val_{key}"], label="Validation")
        ax.set(xlabel="Epoch", ylabel=label, title=label)
        ax.legend()
        ax.grid(alpha=.2)
    lr = h.get("learning_rate", h.get("lr"))
    if lr is not None:
        axes[2].plot(epochs, lr, color="#047857")
        axes[2].set(xlabel="Epoch", ylabel="Learning rate", title="Learning rate schedule", yscale="log")
    else:
        axes[2].plot(epochs, h["val_auc"], color="#047857")
        axes[2].set(xlabel="Epoch", ylabel="ROC AUC", title="Validation AUC")
    fig.savefig(Path(output_dir) / "training_curves.png", dpi=160)
    plt.close(fig)
    matrix = np.array([[stats["tn"], stats["fp"]], [stats["fn"], stats["tp"]]])
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues")
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, str(value), ha="center", va="center", fontsize=15,
                color="white" if value > matrix.max() / 2 else "#172554")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Uninfected", "Parasitized"],
           yticklabels=["Uninfected", "Parasitized"], xlabel="Predicted label", ylabel="Actual label",
           title="Validation confusion matrix")
    fig.colorbar(image, ax=ax)
    fig.savefig(Path(output_dir) / "validation_confusion_matrix.png", dpi=160)
    plt.close(fig)


def train_basic_cnn(raw_dir, manifest_path, run_dir, *, epochs=EPOCHS, batch_size=BATCH_SIZE, schedule="adaptive"):
    import tensorflow as tf

    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive.")
    rows = read_locked_manifest(manifest_path)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)  # Never overwrite another experiment.
    tf.keras.utils.set_random_seed(SEED)
    train = make_dataset(rows, raw_dir, "train", batch_size)
    validation = make_dataset(rows, raw_dir, "validation", batch_size)
    image_batch, label_batch = next(iter(train))
    print("Training input:", image_batch.shape, label_batch.shape,
          "range:", float(tf.reduce_min(image_batch)), float(tf.reduce_max(image_batch)))
    model = build_basic_cnn()
    model.summary()
    with (run_dir / "model_summary.txt").open("w", encoding="utf-8") as handle:
        model.summary(print_fn=lambda line: handle.write(line + "\n"))
    started = time.perf_counter()
    history = model.fit(train, validation_data=validation, epochs=epochs, callbacks=make_callbacks(run_dir, schedule))
    duration = time.perf_counter() - started
    if not (run_dir / "best_cnn.keras").is_file() or not np.all(np.isfinite(history.history["val_loss"])):
        raise RuntimeError("No valid completed training checkpoint; inspect the training logs.")
    best = tf.keras.models.load_model(run_dir / "best_cnn.keras")
    best_metrics = best.evaluate(validation, return_dict=True, verbose=1)
    if not all(math.isfinite(float(value)) for value in best_metrics.values()):
        raise RuntimeError("Non-finite validation metric.")
    probabilities = best.predict(validation, verbose=1).reshape(-1)
    validation_rows = [row for row in rows if row["split"] == "validation"]
    stats = validation_statistics([row["label"] for row in validation_rows], probabilities)
    predictions = [dict(path=row["path"], label=row["label"], probability_parasitized=float(p), prediction=int(p >= .5))
                   for row, p in zip(validation_rows, probabilities)]
    write_csv(run_dir / "validation_predictions.csv", predictions, ("path", "label", "probability_parasitized", "prediction"))
    plot_training(history, stats, run_dir)
    report = {"model": "Basic CNN (trained from scratch)", "seed": SEED, "manifest_sha256": MANIFEST_SHA256,
              "train_images": sum(EXPECTED_COUNTS["train"]), "validation_images": len(validation_rows),
              "test_images_reserved": sum(EXPECTED_COUNTS["test"]), "test_evaluated": False,
              "image_size": IMAGE_SIZE, "label_mapping": CLASSES, "optimizer": "Adam", "loss": "BinaryCrossentropy",
              "batch_size": batch_size, "epochs_requested": epochs, "epochs_completed": len(history.history["loss"]),
              "best_epoch": int(np.argmin(history.history["val_loss"])) + 1, "selection_metric": "validation loss",
              "initial_learning_rate": LEARNING_RATE, "lr_schedule": schedule, "parameters": best.count_params(),
              "training_seconds": duration, "tensorflow_version": tf.__version__,
              "gpu_devices": [device.name for device in tf.config.list_physical_devices("GPU")],
              "validation_keras_metrics": {key: float(value) for key, value in best_metrics.items()},
              "validation_threshold_metrics": stats, "checkpoint_bytes": (run_dir / "best_cnn.keras").stat().st_size,
              "checkpoint_sha256": sha256_file(run_dir / "best_cnn.keras")}
    (run_dir / "training_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--schedule", choices=("adaptive", "step"), default="adaptive")
    args = parser.parse_args()
    manifest = prepare_locked_data(args.raw_dir, args.manifest_dir)
    print(json.dumps(train_basic_cnn(args.raw_dir, manifest, args.run_dir, epochs=args.epochs,
                                    batch_size=args.batch_size, schedule=args.schedule), indent=2))


if __name__ == "__main__":
    main()
