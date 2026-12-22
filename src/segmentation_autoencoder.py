"""Phase 4: heuristic cell segmentation, convolutional denoising, and validation ablation."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from src.basic_cnn import (EXPECTED_COUNTS, MANIFEST_SHA256, make_dataset, prepare_locked_data,
                           read_locked_manifest, validation_statistics)
from src.malaria_data import CLASSES, IMAGE_SIZE, SEED, sha256_file, write_csv

MOBILE_CHECKPOINT_SHA256 = "a243e18b07e4506563c41566b4ea687485838ff0be5950502ae42fe621668921"
BASELINE_CONFUSION = {"tn": 1983, "fp": 72, "fn": 104, "tp": 1996}
EPOCHS = 6
BATCH_SIZE = 32
NOISE_STD = 0.10
NOISE_SEED = SEED + 100
VARIANTS = ("clean", "segmented", "noisy", "reconstructed")
LATENT_SHAPE = (16, 16, 32)


def segment_cell(image):
    """Estimate the foreground of a single-cell RGB crop; no expert mask is available."""
    import cv2

    rgb = np.asarray(image, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("Expected finite RGB image in [0,1].")
    # NIH cells are already cropped, commonly with dark padding. Max-channel threshold
    # is less likely than grayscale to discard strongly stained dark-purple pixels.
    intensity = np.round(rgb.max(axis=2) * 255).astype(np.uint8)
    candidate = np.where(intensity > 12, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    if contours:
        cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 1, thickness=cv2.FILLED)
    # A very small/empty foreground estimate is unsafe as preprocessing: keep the image.
    fallback = bool(mask.mean() < 0.05)
    if fallback:
        mask.fill(1)
    return rgb * mask[..., None], mask, fallback


def verify_mobile_checkpoint(path):
    path = Path(path)
    if not path.is_file() or sha256_file(path) != MOBILE_CHECKPOINT_SHA256:
        raise ValueError("Use the exact verified Phase 3 MobileNetV3-Small checkpoint; SHA-256 mismatch.")
    return path


def noisy_batch(clean, *, noise_std=NOISE_STD, batch_index=None):
    """Fresh synthetic Gaussian noise for training; stateless noise for validation."""
    import tensorflow as tf

    if batch_index is None:
        noise = tf.random.normal(tf.shape(clean), stddev=noise_std, dtype=tf.float32)
    else:
        seed = tf.stack([tf.constant(NOISE_SEED, tf.int32), tf.cast(batch_index, tf.int32)])
        noise = tf.random.stateless_normal(tf.shape(clean), seed=seed, stddev=noise_std, dtype=tf.float32)
    return tf.clip_by_value(clean + noise, 0.0, 1.0)


def autoencoder_dataset(dataset, *, training, noise_std=NOISE_STD):
    import tensorflow as tf

    if training:
        # Labels are deliberately ignored; the clean image is the reconstruction target.
        return dataset.map(lambda image, label: (noisy_batch(image, noise_std=noise_std), image),
                           num_parallel_calls=1).prefetch(tf.data.AUTOTUNE)
    return dataset.enumerate().map(
        lambda index, pair: (noisy_batch(pair[0], noise_std=noise_std, batch_index=index), pair[0]),
        num_parallel_calls=tf.data.AUTOTUNE, deterministic=True).prefetch(tf.data.AUTOTUNE)


def build_autoencoder():
    """A spatial bottleneck and symmetric convolutional decoder; no skip connections."""
    import tensorflow as tf

    L = tf.keras.layers
    encoder_input = L.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="noisy_rgb")
    x = encoder_input
    for index, channels in enumerate((16, 32, 32), 1):
        x = L.Conv2D(channels, 3, strides=2, padding="same", activation="relu", name=f"encode_{index}")(x)
    encoder = tf.keras.Model(encoder_input, x, name="encoder")
    decoder_input = L.Input(LATENT_SHAPE, name="latent_input")
    x = decoder_input
    for index, channels in enumerate((32, 32, 16), 1):
        x = L.Conv2DTranspose(channels, 3, strides=2, padding="same", activation="relu", name=f"decode_{index}")(x)
    output = L.Conv2D(3, 3, padding="same", activation="sigmoid", dtype="float32", name="reconstructed_rgb")(x)
    decoder = tf.keras.Model(decoder_input, output, name="decoder")
    inputs = L.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="autoencoder_input")
    model = tf.keras.Model(inputs, decoder(encoder(inputs)), name="denoising_autoencoder")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=tf.keras.losses.MeanSquaredError(),
                  metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")])
    return model


def train_autoencoder(rows, raw_dir, run_dir, *, epochs=EPOCHS, batch_size=BATCH_SIZE, noise_std=NOISE_STD):
    import tensorflow as tf

    if epochs < 1 or batch_size < 1 or not 0 < noise_std <= .5:
        raise ValueError("Invalid autoencoder training configuration.")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    train = autoencoder_dataset(make_dataset(rows, raw_dir, "train", batch_size), training=True, noise_std=noise_std)
    val = autoencoder_dataset(make_dataset(rows, raw_dir, "validation", batch_size), training=False, noise_std=noise_std)
    model = build_autoencoder()
    model.summary()
    with (run_dir / "autoencoder_summary.txt").open("w", encoding="utf-8") as handle:
        model.summary(print_fn=lambda line: handle.write(line + "\n"))
        for name in ("encoder", "decoder"):
            handle.write(f"\n{name.upper()}\n")
            model.get_layer(name).summary(print_fn=lambda line: handle.write(line + "\n"))
    checkpoint = run_dir / "best_autoencoder.keras"
    C = tf.keras.callbacks
    callbacks = [C.ReduceLROnPlateau(monitor="val_loss", patience=1, factor=.5, min_lr=1e-5, verbose=1),
                 C.ModelCheckpoint(str(checkpoint), monitor="val_loss", mode="min", save_best_only=True, verbose=1),
                 C.EarlyStopping(monitor="val_loss", mode="min", patience=3, restore_best_weights=True),
                 C.CSVLogger(str(run_dir / "autoencoder_history.csv")), C.TerminateOnNaN()]
    start = time.perf_counter()
    history = model.fit(train, validation_data=val, epochs=epochs, callbacks=callbacks).history
    elapsed = time.perf_counter() - start
    if not checkpoint.is_file() or not np.isfinite(history["val_loss"]).all():
        raise RuntimeError("Autoencoder training did not produce a valid checkpoint.")
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    best = tf.keras.models.load_model(checkpoint, compile=False)
    report = {"epochs_requested": epochs, "epochs_completed": len(history["loss"]), "best_epoch": best_epoch,
              "best_validation_mse": float(history["val_loss"][best_epoch-1]), "batch_size": batch_size,
              "noise_std": noise_std, "training_seconds": elapsed, "parameters": best.count_params(),
              "input_shape": [IMAGE_SIZE, IMAGE_SIZE, 3], "latent_shape": list(LATENT_SHAPE),
              "latent_elements": int(np.prod(LATENT_SHAPE)),
              "input_elements": IMAGE_SIZE*IMAGE_SIZE*3,
              "element_count_ratio": (IMAGE_SIZE*IMAGE_SIZE*3)/int(np.prod(LATENT_SHAPE)),
              "checkpoint_bytes": checkpoint.stat().st_size, "checkpoint_sha256": sha256_file(checkpoint)}
    plot_autoencoder_curves(history, run_dir)
    (run_dir / "autoencoder_training_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def plot_autoencoder_curves(history, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    epochs = range(1, len(history["loss"])+1)
    for ax, key, title in [(axes[0], "loss", "Reconstruction MSE"), (axes[1], "mae", "Reconstruction MAE")]:
        ax.plot(epochs, history[key], label="Train")
        ax.plot(epochs, history["val_"+key], label="Validation")
        ax.set(xlabel="Epoch", ylabel=title, title=title)
        ax.legend()
        ax.grid(alpha=.25)
    fig.savefig(Path(output) / "autoencoder_curves.png", dpi=150)
    plt.close(fig)


def reconstruction_metrics(clean, altered, masks):
    """Return per-image reconstruction statistics; masks are heuristic, not ground truth."""
    import tensorflow as tf

    clean, altered = np.asarray(clean, np.float32), np.asarray(altered, np.float32)
    if clean.shape != altered.shape or clean.ndim != 4 or masks.shape != clean.shape[:3]:
        raise ValueError("Invalid reconstruction batch shapes.")
    diff = clean - altered
    squared = diff**2
    mse = squared.mean(axis=(1, 2, 3))
    masked_sum = (squared * masks[..., None]).sum(axis=(1, 2, 3))
    foreground_mse = masked_sum / np.maximum(3*masks.sum(axis=(1, 2)), 1)
    return {"mse": mse, "mae": np.abs(diff).mean(axis=(1, 2, 3)),
            "psnr_db": -10*np.log10(np.maximum(mse, 1e-12)),
            "ssim": tf.image.ssim(clean, altered, max_val=1.0).numpy(),
            "foreground_mse": foreground_mse}


def evaluate_preprocessing(rows, raw_dir, classifier_path, autoencoder_path, run_dir, *,
                           batch_size=BATCH_SIZE, noise_std=NOISE_STD):
    """Frozen classifier; no retraining or threshold tuning using validation variants."""
    import tensorflow as tf

    classifier = tf.keras.models.load_model(verify_mobile_checkpoint(classifier_path), compile=False)
    autoencoder = tf.keras.models.load_model(autoencoder_path, compile=False)
    val_rows = [r for r in rows if r["split"] == "validation"]
    dataset = make_dataset(rows, raw_dir, "validation", batch_size)
    labels, paths, coverages, fallback_flags = [], [], [], []
    all_probs = {name: [] for name in VARIANTS}
    reconstruction = {name: {} for name in ("noisy", "reconstructed")}
    output = Path(run_dir)
    for batch_index, (images, targets) in enumerate(dataset):
        clean = images.numpy()
        segmented_result = [segment_cell(image) for image in clean]
        segmented = np.stack([r[0] for r in segmented_result])
        masks = np.stack([r[1] for r in segmented_result])
        coverages.extend(masks.mean(axis=(1, 2)).tolist())
        fallback_flags.extend(r[2] for r in segmented_result)
        noisy = noisy_batch(images, noise_std=noise_std, batch_index=batch_index)
        reconstructed = autoencoder(noisy, training=False).numpy()
        for name, variant in zip(VARIANTS, (clean, segmented, noisy.numpy(), reconstructed)):
            probs = classifier(variant, training=False).numpy().reshape(-1)
            all_probs[name].extend(probs.tolist())
        for name, variant in (("noisy", noisy.numpy()), ("reconstructed", reconstructed)):
            for metric, values in reconstruction_metrics(clean, variant, masks).items():
                reconstruction[name].setdefault(metric, []).extend(values.tolist())
        count = len(clean)
        paths.extend(r["path"] for r in val_rows[len(labels):len(labels)+count])
        labels.extend(targets.numpy().astype(int).reshape(-1).tolist())
        if batch_index % 30 == 0:
            print(f"Validation ablation: {len(labels):,}/{len(val_rows):,}")
    if len(labels) != 4155 or labels != [r["label"] for r in val_rows] or paths != [r["path"] for r in val_rows]:
        raise ValueError("Validation predictions do not cover the exact locked partition.")
    variant_metrics = {}
    for name, probs in all_probs.items():
        stats = validation_statistics(labels, probs)
        auc = tf.keras.metrics.AUC()
        auc.update_state(labels, probs)
        stats["auc"] = float(auc.result())
        variant_metrics[name] = stats
    clean_confusion_matches = all(variant_metrics["clean"][key] == value for key, value in BASELINE_CONFUSION.items())
    if not clean_confusion_matches:
        print("NOTICE: clean checkpoint confusion differs from Phase 3; inspect device/numerical differences.")
    rows_out = []
    for i, path in enumerate(paths):
        rows_out.append(dict(path=path, label=labels[i], mask_coverage=coverages[i], mask_fallback=int(fallback_flags[i]),
                             **{f"probability_{name}": all_probs[name][i] for name in VARIANTS},
                             noisy_mse=reconstruction["noisy"]["mse"][i],
                             reconstructed_mse=reconstruction["reconstructed"]["mse"][i]))
    write_csv(output / "validation_variant_predictions.csv", rows_out, list(rows_out[0]))
    comparisons = [dict(variant=name, **stats) for name, stats in variant_metrics.items()]
    write_csv(output / "classification_comparison.csv", comparisons, list(comparisons[0]))
    rec_metrics = {name: {metric: float(np.mean(values)) for metric, values in metrics.items()}
                   for name, metrics in reconstruction.items()}
    report = {"validation_images": len(labels), "classification": variant_metrics,
              "reconstruction": rec_metrics, "segmentation": {"method": "max-channel threshold, closing, largest contour, filled mask",
              "expert_masks_available": False, "mean_mask_coverage": float(np.mean(coverages)),
              "median_mask_coverage": float(np.median(coverages)), "fallback_count": int(sum(fallback_flags))},
              "clean_confusion_matches_phase3": clean_confusion_matches}
    plot_classification(variant_metrics, output)
    return report


def plot_classification(metrics, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    names = list(metrics)
    keys = ("accuracy", "recall", "f1", "auc")
    positions = np.arange(len(keys))
    width = .8/len(names)
    for i, name in enumerate(names):
        values = [metrics[name][key] for key in keys]
        bars = ax.bar(positions + (i-(len(names)-1)/2)*width, values, width, label=name.capitalize())
        ax.bar_label(bars, labels=[f"{value:.1%}" for value in values], padding=2, fontsize=7)
    ax.set(xticks=positions, xticklabels=["Accuracy", "Recall", "F1", "ROC-AUC"], ylim=(0, 1.13),
           ylabel="Score", title="Validation ablation — same frozen MobileNetV3-Small")
    ax.legend(loc="lower center", ncol=4)
    fig.savefig(Path(output) / "classification_comparison.png", dpi=150)
    plt.close(fig)


def make_example_figures(rows, raw_dir, autoencoder_path, run_dir, *, noise_std=NOISE_STD):
    import tensorflow as tf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = random.Random(SEED)
    chosen = [rng.choice([r for r in rows if r["split"] == "train" and r["class_name"] == name]) for name in CLASSES]
    autoencoder = tf.keras.models.load_model(autoencoder_path, compile=False)
    clean = []
    for r in chosen:
        image = tf.io.decode_png(tf.io.read_file(str(Path(raw_dir)/r["path"])), channels=3)
        image = tf.image.resize_with_pad(tf.image.convert_image_dtype(image, tf.float32), IMAGE_SIZE, IMAGE_SIZE, antialias=True)
        clean.append(image)
    clean = tf.stack(clean)
    noisy = noisy_batch(clean, noise_std=noise_std, batch_index=9999)
    latent = autoencoder.get_layer("encoder")(noisy, training=False)
    recon = autoencoder.get_layer("decoder")(latent, training=False)
    fig, axes = plt.subplots(2, 3, figsize=(8, 6), layout="constrained")
    for r, image, ax_row in zip(chosen, clean.numpy(), axes):
        segmented, mask, _ = segment_cell(image)
        for ax, value, title in zip(ax_row, (image, mask, segmented), (r["class_name"]+" — Original", "Estimated mask", "Cell foreground")):
            ax.imshow(value, cmap="gray" if value.ndim == 2 else None, vmin=0, vmax=1)
            ax.set_title(title, fontsize=10); ax.axis("off")
    fig.savefig(Path(run_dir)/"segmentation_examples.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(11, 6), layout="constrained")
    for i, ax_row in enumerate(axes):
        features = latent[i].numpy().mean(axis=-1)
        for ax, value, title in zip(ax_row, (clean[i].numpy(), noisy[i].numpy(), features, recon[i].numpy()),
                                    (chosen[i]["class_name"]+" — Clean", "Synthetic noise", "Latent mean (16×16)", "Decoder output")):
            ax.imshow(value, cmap="viridis" if value.ndim == 2 else None)
            ax.set_title(title, fontsize=10); ax.axis("off")
    fig.savefig(Path(run_dir)/"autoencoder_examples.png", dpi=160)
    plt.close(fig)
    return [r["path"] for r in chosen]


def finish_phase4(raw_dir, manifest_path, mobile_checkpoint, run_dir):
    import tensorflow as tf
    import cv2

    verify_mobile_checkpoint(mobile_checkpoint)
    rows = read_locked_manifest(manifest_path)
    run_dir = Path(run_dir)
    ae = json.loads((run_dir / "autoencoder_training_report.json").read_text(encoding="utf-8"))
    checkpoint = run_dir/"best_autoencoder.keras"
    if sha256_file(checkpoint) != ae["checkpoint_sha256"]:
        raise ValueError("Autoencoder checkpoint integrity check failed.")
    batch_size, noise_std = ae["batch_size"], ae["noise_std"]
    validation = evaluate_preprocessing(rows, raw_dir, mobile_checkpoint, checkpoint, run_dir,
                                        batch_size=batch_size, noise_std=noise_std)
    paths = make_example_figures(rows, raw_dir, checkpoint, run_dir, noise_std=noise_std)
    report = {"phase": 4, "manifest_sha256": MANIFEST_SHA256, "mobile_checkpoint_sha256": MOBILE_CHECKPOINT_SHA256,
              "train_images": sum(EXPECTED_COUNTS["train"]), "validation_images": sum(EXPECTED_COUNTS["validation"]),
              "test_images_reserved": sum(EXPECTED_COUNTS["test"]), "test_evaluated": False,
              "seed": SEED, "validation_noise_seed": NOISE_SEED, "synthetic_noise": "clipped Gaussian",
              "tensorflow_version": tf.__version__, "opencv_version": cv2.__version__,
              "autoencoder": ae, "validation": validation, "training_example_paths": paths}
    (run_dir/"phase4_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def run_phase4(raw_dir, manifest_path, mobile_checkpoint, run_dir, *, epochs=EPOCHS, batch_size=BATCH_SIZE, noise_std=NOISE_STD):
    verify_mobile_checkpoint(mobile_checkpoint)
    rows = read_locked_manifest(manifest_path)
    train_autoencoder(rows, raw_dir, run_dir, epochs=epochs, batch_size=batch_size, noise_std=noise_std)
    return finish_phase4(raw_dir, manifest_path, mobile_checkpoint, run_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mobile-checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    manifest = prepare_locked_data(args.raw_dir, args.manifest_dir)
    print(json.dumps(run_phase4(args.raw_dir, manifest, args.mobile_checkpoint, args.run_dir,
                                epochs=args.epochs, batch_size=args.batch_size), indent=2))


if __name__ == "__main__":
    main()
