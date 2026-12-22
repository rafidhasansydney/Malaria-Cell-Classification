"""Phase 3: frozen-backbone transfer learning and partial fine-tuning."""

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.basic_cnn import (
    EXPECTED_COUNTS, MANIFEST_SHA256, make_dataset, plot_training,
    prepare_locked_data, read_locked_manifest, validation_statistics,
)
from src.malaria_data import CLASSES, IMAGE_SIZE, SEED, sha256_file, write_csv

MODELS = {"mobilenetv3_small": "MobileNetV3-Small", "efficientnet_b0": "EfficientNet-B0"}
HEAD_EPOCHS = 4
FINETUNE_EPOCHS = 8
BATCH_SIZE = 32
HEAD_LR = 1e-3
FINETUNE_LR = 1e-4
UNFREEZE_FRACTION = 0.30


def compile_transfer(model, learning_rate):
    import tensorflow as tf

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=tf.keras.losses.BinaryCrossentropy(),
                  metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                           tf.keras.metrics.Precision(name="precision"),
                           tf.keras.metrics.Recall(name="recall"), tf.keras.metrics.AUC(name="auc")])


def build_transfer_model(model_key, *, weights="imagenet", seed=SEED):
    """Keep the same normalized RGB input as the Basic CNN; rescale for the backbone."""
    import tensorflow as tf

    layers = tf.keras.layers
    shape = (IMAGE_SIZE, IMAGE_SIZE, 3)
    if model_key == "mobilenetv3_small":
        base = tf.keras.applications.MobileNetV3Small(input_shape=shape, include_top=False,
                                                     weights=weights, include_preprocessing=True)
    elif model_key == "efficientnet_b0":
        base = tf.keras.applications.EfficientNetB0(input_shape=shape, include_top=False, weights=weights)
    else:
        raise ValueError(f"Unknown architecture: {model_key}")
    base.trainable = False
    inputs = layers.Input(shape=shape, name="normalized_rgb")
    aug = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(12 / 360, fill_mode="constant", fill_value=0.0, seed=seed + 1),
        layers.RandomBrightness(0.08, value_range=(0.0, 1.0), seed=seed + 2),
    ], name="training_augmentation")
    x = aug(inputs)
    # Both applications include their own model-specific preprocessing for [0,255].
    x = layers.Rescaling(255.0, name="to_backbone_pixel_range")(x)
    x = base(x, training=False)  # Inference-mode BN remains stable during fine-tuning.
    x = layers.Activation("linear", name="gradcam_features")(x)
    x = layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = layers.Dense(128, activation="relu", name="classifier_dense")(x)
    x = layers.Dropout(0.30, seed=seed + 3, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", dtype="float32", name="parasitized_probability")(x)
    model = tf.keras.Model(inputs, outputs, name=model_key)
    compile_transfer(model, HEAD_LR)
    return model, base.name


def unfreeze_top(model, backbone_name, fraction=UNFREEZE_FRACTION):
    """Unfreeze the top fraction of backbone layers, excluding BatchNormalization."""
    import tensorflow as tf

    if not 0 < fraction <= 1:
        raise ValueError("Fine-tuning fraction must be within (0, 1].")
    backbone = model.get_layer(backbone_name)
    backbone.trainable = True
    cutoff = len(backbone.layers) - math.ceil(len(backbone.layers) * fraction)
    for idx, layer in enumerate(backbone.layers):
        layer.trainable = idx >= cutoff and not isinstance(layer, tf.keras.layers.BatchNormalization)
    active = [layer.name for layer in backbone.layers if layer.trainable and layer.trainable_weights]
    if not active:
        raise RuntimeError("Fine-tuning did not enable any backbone weights.")
    compile_transfer(model, FINETUNE_LR)  # Recompile after changing trainable parameters.
    return {"total_backbone_layers": len(backbone.layers), "trainable_weighted_layers": active,
            "unfreeze_fraction": fraction, "batch_normalization_frozen": True}


def stage_callbacks(stage_dir, patience):
    import tensorflow as tf

    callbacks = tf.keras.callbacks
    stage_dir.mkdir(parents=True, exist_ok=False)
    return [callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5, patience=1,
                                          min_lr=1e-6, verbose=1),
            callbacks.ModelCheckpoint(str(stage_dir / "best.keras"), monitor="val_loss", mode="min",
                                      save_best_only=True, verbose=1),
            callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=patience,
                                    restore_best_weights=True, verbose=1),
            callbacks.CSVLogger(str(stage_dir / "history.csv")), callbacks.TerminateOnNaN()]


def stage_result(history):
    values = np.asarray(history["val_loss"], dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Missing or non-finite stage validation loss.")
    epoch = int(np.argmin(values))
    return {"epochs_completed": len(values), "best_epoch": epoch + 1, "best_val_loss": float(values[epoch]),
            "best_val_accuracy": float(history["val_accuracy"][epoch])}


def select_best_stage(head_stats, fine_stats):
    """Choose the minimum validation loss across both phases, with a deterministic tie-break."""
    return "head" if head_stats["best_val_loss"] <= fine_stats["best_val_loss"] else "finetune"


def save_combined_history(head, fine, output):
    histories = [("head", head), ("finetune", fine)]
    metric_names = sorted(set(head) | set(fine))
    rows, merged = [], {key: [] for key in set(head) & set(fine)}
    for stage, history in histories:
        for i in range(len(history["loss"])):
            rows.append(dict(stage=stage, stage_epoch=i+1, epoch=len(rows)+1,
                             **{key: history[key][i] for key in metric_names if key in history}))
        for key in merged:
            merged[key].extend(history[key])
    write_csv(output, rows, ["stage", "stage_epoch", "epoch"] + metric_names)
    return SimpleNamespace(history=merged)


def train_transfer_model(model_key, raw_dir, manifest_path, run_dir, *, head_epochs=HEAD_EPOCHS,
                         finetune_epochs=FINETUNE_EPOCHS, batch_size=BATCH_SIZE,
                         unfreeze_fraction=UNFREEZE_FRACTION):
    import tensorflow as tf

    if model_key not in MODELS or min(head_epochs, finetune_epochs, batch_size) < 1:
        raise ValueError("Invalid transfer-learning experiment configuration.")
    if not 0 < unfreeze_fraction <= 1:
        raise ValueError("Invalid unfreeze fraction.")
    rows = read_locked_manifest(manifest_path)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    train = make_dataset(rows, raw_dir, "train", batch_size)
    validation = make_dataset(rows, raw_dir, "validation", batch_size)
    model, backbone_name = build_transfer_model(model_key)
    model.summary()
    head_params = int(sum(np.prod(w.shape) for w in model.trainable_weights))

    print(f"\n{MODELS[model_key]} — frozen backbone / train classification head")
    start = time.perf_counter()
    head_history = model.fit(train, validation_data=validation, epochs=head_epochs,
                             callbacks=stage_callbacks(run_dir / "head", patience=2)).history
    head_stats = stage_result(head_history)
    head_seconds = time.perf_counter() - start
    head_checkpoint = run_dir / "head" / "best.keras"
    if not head_checkpoint.is_file():
        raise RuntimeError("Head training produced no checkpoint.")

    # Fine-tuning begins from the best frozen-backbone checkpoint, not the last epoch.
    model = tf.keras.models.load_model(head_checkpoint)
    fine_config = unfreeze_top(model, backbone_name, unfreeze_fraction)
    fine_params = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    print(f"\n{MODELS[model_key]} — fine-tune {len(fine_config['trainable_weighted_layers'])} weighted backbone layers")
    start = time.perf_counter()
    fine_history = model.fit(train, validation_data=validation, epochs=finetune_epochs,
                             callbacks=stage_callbacks(run_dir / "finetune", patience=3)).history
    fine_stats = stage_result(fine_history)
    fine_seconds = time.perf_counter() - start
    fine_checkpoint = run_dir / "finetune" / "best.keras"
    if not fine_checkpoint.is_file():
        raise RuntimeError("Fine-tuning produced no checkpoint.")

    selected_stage = select_best_stage(head_stats, fine_stats)
    selected_checkpoint = head_checkpoint if selected_stage == "head" else fine_checkpoint
    best_file = run_dir / "best_model.keras"
    shutil.copy2(selected_checkpoint, best_file)
    best = tf.keras.models.load_model(best_file)
    val_metrics = {key: float(value) for key, value in best.evaluate(validation, return_dict=True, verbose=1).items()}
    if not all(math.isfinite(value) for value in val_metrics.values()):
        raise ValueError("Non-finite selected-model validation metrics.")
    probabilities = best.predict(validation, verbose=1).reshape(-1)
    validation_rows = [r for r in rows if r["split"] == "validation"]
    stats = validation_statistics([r["label"] for r in validation_rows], probabilities)
    predictions = [dict(path=r["path"], label=r["label"], probability_parasitized=float(p), prediction=int(p >= .5))
                   for r, p in zip(validation_rows, probabilities)]
    write_csv(run_dir / "validation_predictions.csv", predictions, ("path", "label", "probability_parasitized", "prediction"))
    with (run_dir / "model_summary.txt").open("w", encoding="utf-8") as handle:
        best.summary(print_fn=lambda line: handle.write(line + "\n"))
    history = save_combined_history(head_history, fine_history, run_dir / "training_history.csv")
    plot_training(history, stats, run_dir)
    report = {"model": MODELS[model_key], "model_key": model_key, "pretrained_weights": "ImageNet",
              "backbone_layer": backbone_name, "gradcam_layer": "gradcam_features", "seed": SEED,
              "manifest_sha256": MANIFEST_SHA256, "train_images": sum(EXPECTED_COUNTS["train"]),
              "validation_images": len(validation_rows), "test_images_reserved": sum(EXPECTED_COUNTS["test"]),
              "test_evaluated": False, "image_size": IMAGE_SIZE, "input_range": [0, 1], "label_mapping": CLASSES,
              "batch_size": batch_size, "optimizer": "Adam", "loss": "BinaryCrossentropy",
              "head_epochs_requested": head_epochs, "finetune_epochs_requested": finetune_epochs,
              "head_learning_rate": HEAD_LR, "finetune_learning_rate": FINETUNE_LR,
              "head": dict(head_stats, trainable_parameters=head_params, training_seconds=head_seconds),
              "finetune": dict(fine_stats, trainable_parameters=fine_params, training_seconds=fine_seconds, **fine_config),
              "selected_stage": selected_stage, "selection_metric": "minimum validation loss across both stages",
              "parameters": best.count_params(), "training_seconds": head_seconds + fine_seconds,
              "tensorflow_version": tf.__version__, "gpu_devices": [d.name for d in tf.config.list_physical_devices("GPU")],
              "validation_keras_metrics": val_metrics, "validation_threshold_metrics": stats,
              "checkpoint_bytes": best_file.stat().st_size, "checkpoint_sha256": sha256_file(best_file)}
    (run_dir / "training_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def export_model_results(run_dir, export_dir):
    """Export only final selected checkpoint and evidence; omit redundant stage models."""
    run_dir, export_dir = Path(run_dir), Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=False)
    names = ("best_model.keras", "training_report.json", "model_summary.txt", "training_history.csv",
             "validation_predictions.csv", "training_curves.png", "validation_confusion_matrix.png")
    for name in names:
        shutil.copy2(run_dir / name, export_dir / name)
    return export_dir


def compare_validation_reports(reports, output_dir):
    """Compare models on the same validation manifest, never on the final test set."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for report in reports:
        if report["manifest_sha256"] != MANIFEST_SHA256 or report["test_evaluated"] or report["validation_images"] != 4155:
            raise ValueError("Reports do not share the verified validation protocol.")
        stats = report["validation_threshold_metrics"]
        results.append({"model": report["model"], "accuracy": stats["accuracy"], "precision": stats["precision"],
                        "recall": stats["recall"], "specificity": stats["specificity"], "f1": stats["f1"],
                        "auc": report["validation_keras_metrics"]["auc"], "val_loss": report["validation_keras_metrics"]["loss"],
                        "parameters": report["parameters"], "checkpoint_bytes": report["checkpoint_bytes"],
                        "training_seconds": report["training_seconds"]})
    write_csv(output_dir / "validation_comparison.csv", results, list(results[0]))
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    keys = ["accuracy", "recall", "f1", "auc"]
    positions = np.arange(len(keys))
    width = .78 / len(results)
    for i, result in enumerate(results):
        bars = ax.bar(positions + (i - (len(results)-1)/2)*width, [result[key] for key in keys], width, label=result["model"])
        ax.bar_label(bars, labels=[f"{result[k]*100:.2f}%" for k in keys], padding=3, fontsize=7)
    ax.set(xticks=positions, xticklabels=["Accuracy", "Recall", "F1", "ROC-AUC"], ylim=(0, 1.12),
           ylabel="Score (0–1)", title="Validation performance — identical patient-grouped split")
    ax.legend(loc="lower center", ncol=len(results))
    fig.savefig(output_dir / "validation_comparison.png", dpi=160)
    plt.close(fig)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--head-epochs", type=int, default=HEAD_EPOCHS)
    parser.add_argument("--finetune-epochs", type=int, default=FINETUNE_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    manifest = prepare_locked_data(args.raw_dir, args.manifest_dir)
    print(json.dumps(train_transfer_model(args.model, args.raw_dir, manifest, args.run_dir,
                                          head_epochs=args.head_epochs, finetune_epochs=args.finetune_epochs,
                                          batch_size=args.batch_size), indent=2))


if __name__ == "__main__":
    main()
