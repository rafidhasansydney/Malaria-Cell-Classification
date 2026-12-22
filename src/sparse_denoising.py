"""Supplement A: latent L1 sparsity and paired validation-only denoising ablation."""

import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np

from src.basic_cnn import EXPECTED_COUNTS, MANIFEST_SHA256, make_dataset, validation_statistics
from src.malaria_data import IMAGE_SIZE, SEED, sha256_file, write_csv
from src.segmentation_autoencoder import (
    BATCH_SIZE, EPOCHS, LATENT_SHAPE, MOBILE_CHECKPOINT_SHA256, NOISE_SEED, NOISE_STD,
    autoencoder_dataset, build_autoencoder, noisy_batch, reconstruction_metrics, segment_cell,
)

STANDARD_AE_SHA256 = "cf1d76d4093bbc2c9dc02fc5034f7972c0d352053bec12ac5678b4b240f673f4"
SPARSITY_WEIGHT = 0.002  # Prespecified; no search on the previously evaluated test split.
NEAR_ZERO_THRESHOLD = 0.001
CHECKPOINT_HASHES = {"mobilenetv3_small": MOBILE_CHECKPOINT_SHA256, "autoencoder": STANDARD_AE_SHA256}


def unpack_checkpoints(bundle, output):
    """Extract only the two named checkpoints and verify the original report hashes."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    with zipfile.ZipFile(bundle) as archive:
        for name, expected in CHECKPOINT_HASHES.items():
            data = archive.read(name + ".keras")
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Incorrect original checkpoint: {name}")
            report = json.loads(archive.read(name + "_report.json"))
            checkpoint_report = report["autoencoder"] if name == "autoencoder" else report
            if (report["manifest_sha256"] != MANIFEST_SHA256 or report["test_evaluated"]
                    or checkpoint_report["checkpoint_sha256"] != expected):
                raise ValueError(f"Incorrect original checkpoint report: {name}")
            path = output / (name + ".keras")
            path.write_bytes(data)
            (output / (name + "_report.json")).write_text(json.dumps(report, indent=2), encoding="utf-8")
            paths[name] = path
    return paths


def latent_statistics(activations, threshold=NEAR_ZERO_THRESHOLD):
    z = np.asarray(activations, dtype=np.float32)
    if z.ndim != 4 or tuple(z.shape[1:]) != LATENT_SHAPE or not len(z) or not np.isfinite(z).all():
        raise ValueError("Expected a finite [N,16,16,32] latent tensor.")
    axes = (1, 2, 3)
    return {"mean_absolute_activation": np.abs(z).mean(axis=axes),
            "exact_zero_fraction": (z == 0).mean(axis=axes),
            "near_zero_fraction": (np.abs(z) < threshold).mean(axis=axes)}


def sparse_layer_class():
    """Registered Keras layer with a dimension-independent mean-absolute activity loss."""
    import tensorflow as tf

    @tf.keras.utils.register_keras_serializable(package="MalariaResearch")
    class MeanL1Activity(tf.keras.layers.Layer):
        def __init__(self, strength=SPARSITY_WEIGHT, **kwargs):
            super().__init__(**kwargs)
            self.strength = float(strength)

        def call(self, inputs):
            self.add_loss(self.strength * tf.reduce_mean(tf.abs(tf.cast(inputs, tf.float32))))
            return inputs

        def get_config(self):
            return {**super().get_config(), "strength": self.strength}

    return MeanL1Activity


def build_sparse_autoencoder(strength=SPARSITY_WEIGHT):
    """Same encoder, decoder and latent size as Phase 4; penalize latent activity."""
    import tensorflow as tf

    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("Sparsity strength must be finite and positive.")
    base = build_autoencoder()
    encoder, decoder = base.get_layer("encoder"), base.get_layer("decoder")
    inputs = tf.keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="autoencoder_input")
    z = sparse_layer_class()(strength, name="latent_l1_activity")(encoder(inputs))
    model = tf.keras.Model(inputs, decoder(z), name="sparse_denoising_autoencoder")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse",
                  metrics=[tf.keras.metrics.MeanSquaredError(name="reconstruction_mse"),
                           tf.keras.metrics.MeanAbsoluteError(name="mae")])
    return model


def load_sparse(path):
    import tensorflow as tf

    cls = sparse_layer_class()
    return tf.keras.models.load_model(path, compile=False, custom_objects={"MeanL1Activity": cls,
                                                                          "MalariaResearch>MeanL1Activity": cls})


def train_sparse(rows, raw_dir, run_dir):
    import tensorflow as tf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(run_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "best_sparse_autoencoder.keras"
    if checkpoint.exists():
        raise FileExistsError("Choose a new run directory rather than overwriting a completed checkpoint.")
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    train = autoencoder_dataset(make_dataset(rows, raw_dir, "train", BATCH_SIZE), training=True)
    val = autoencoder_dataset(make_dataset(rows, raw_dir, "validation", BATCH_SIZE), training=False)
    model = build_sparse_autoencoder()
    model.summary()
    with (output / "sparse_model_summary.txt").open("w", encoding="utf-8") as handle:
        for part in (model, model.get_layer("encoder"), model.get_layer("decoder")):
            part.summary(print_fn=lambda line: handle.write(line + "\n"))
    # Compare by reconstruction MSE, not regularized objective (not comparable to plain MSE).
    monitor = "val_reconstruction_mse"
    C = tf.keras.callbacks
    callbacks = [C.ReduceLROnPlateau(monitor=monitor, mode="min", patience=1, factor=.5, min_lr=1e-5, verbose=1),
                 C.ModelCheckpoint(str(checkpoint), monitor=monitor, mode="min", save_best_only=True, verbose=1),
                 C.EarlyStopping(monitor=monitor, mode="min", patience=3, restore_best_weights=True),
                 C.CSVLogger(str(output / "sparse_training_history.csv")), C.TerminateOnNaN()]
    start = time.perf_counter()
    history = model.fit(train, validation_data=val, epochs=EPOCHS, callbacks=callbacks).history
    elapsed = time.perf_counter() - start
    if not checkpoint.exists() or not history.get(monitor) or not np.isfinite(history[monitor]).all():
        raise RuntimeError("No valid sparse checkpoint.")
    best_epoch = int(np.argmin(history[monitor])) + 1
    best = load_sparse(checkpoint)
    result = {"epochs_requested": EPOCHS, "epochs_completed": len(history[monitor]), "best_epoch": best_epoch,
              "selection_metric": monitor, "best_validation_mse": float(history[monitor][best_epoch-1]),
              "training_seconds": elapsed, "batch_size": BATCH_SIZE, "noise_std": NOISE_STD,
              "seed": SEED, "sparsity_weight": SPARSITY_WEIGHT, "parameters": best.count_params(),
              "input_shape": [IMAGE_SIZE, IMAGE_SIZE, 3], "latent_shape": list(LATENT_SHAPE),
              "input_elements": IMAGE_SIZE*IMAGE_SIZE*3, "latent_elements": int(np.prod(LATENT_SHAPE)),
              "element_count_ratio": (IMAGE_SIZE*IMAGE_SIZE*3)/int(np.prod(LATENT_SHAPE)),
              "checkpoint_sha256": sha256_file(checkpoint), "checkpoint_bytes": checkpoint.stat().st_size,
              "manifest_sha256": MANIFEST_SHA256, "tensorflow_version": tf.__version__, "test_evaluated": False}
    (output / "sparse_training_report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, key, title in zip(axes, ("loss", "reconstruction_mse"), ("Regularized objective", "Reconstruction MSE")):
        ax.plot(range(1, len(history[key])+1), history[key], label="Train")
        ax.plot(range(1, len(history[key])+1), history["val_"+key], label="Validation")
        ax.set(xlabel="Epoch", ylabel=title, title=title)
        ax.legend(); ax.grid(alpha=.2)
    fig.savefig(output / "sparse_training_curves.png", dpi=160)
    plt.close(fig)
    return result


def evaluate_sparse(rows, raw_dir, checkpoints, run_dir):
    """Paired validation predictions; the original classifier and both AEs are frozen."""
    import tensorflow as tf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(run_dir)
    training = json.loads((output / "sparse_training_report.json").read_text(encoding="utf-8"))
    sparse_path = output / "best_sparse_autoencoder.keras"
    if sha256_file(sparse_path) != training["checkpoint_sha256"] or training["manifest_sha256"] != MANIFEST_SHA256:
        raise ValueError("Sparse checkpoint integrity check failed.")
    for name, expected in CHECKPOINT_HASHES.items():
        if sha256_file(checkpoints[name]) != expected:
            raise ValueError(f"Original checkpoint changed: {name}")
    classifier = tf.keras.models.load_model(checkpoints["mobilenetv3_small"], compile=False)
    ordinary = tf.keras.models.load_model(checkpoints["autoencoder"], compile=False)
    sparse = load_sparse(sparse_path)
    classifier.trainable = ordinary.trainable = sparse.trainable = False
    validation_rows = [r for r in rows if r["split"] == "validation"]
    if len(validation_rows) != sum(EXPECTED_COUNTS["validation"]):
        raise ValueError("Unexpected validation partition size.")
    variants = ("clean", "noisy", "ordinary_denoised", "sparse_denoised")
    prediction_rows = []
    examples = {}
    for index, (images, labels) in enumerate(make_dataset(rows, raw_dir, "validation", BATCH_SIZE)):
        clean = images.numpy()
        noisy = noisy_batch(images, batch_index=index)
        z0 = ordinary.get_layer("encoder")(noisy, training=False)
        z1 = sparse.get_layer("encoder")(noisy, training=False)
        values = (clean, noisy.numpy(), ordinary.get_layer("decoder")(z0, training=False).numpy(),
                  sparse.get_layer("decoder")(z1, training=False).numpy())
        masks = np.stack([segment_cell(image)[1] for image in clean])
        probs = {name: classifier(value, training=False).numpy().reshape(-1) for name, value in zip(variants, values)}
        rec = {name: reconstruction_metrics(clean, value, masks) for name, value in zip(variants[1:], values[1:])}
        lat = {"ordinary": latent_statistics(z0.numpy()), "sparse": latent_statistics(z1.numpy())}
        for i, label in enumerate(labels.numpy().astype(int).reshape(-1)):
            row = validation_rows[len(prediction_rows)]
            if row["label"] != label:
                raise ValueError("Validation label order mismatch.")
            pred = {"path": row["path"], "label": int(label), "group_id": row["group_id"]}
            pred.update({f"probability_{name}": float(p[i]) for name, p in probs.items()})
            for name, metrics in {**rec, **lat}.items():
                pred.update({f"{name}_{key}": float(v[i]) for key, v in metrics.items()})
            prediction_rows.append(pred)
            if int(label) not in examples:
                examples[int(label)] = (row["path"], [v[i] for v in values], z0[i].numpy(), z1[i].numpy())
        if index % 30 == 0:
            print(f"Paired validation: {len(prediction_rows):,}/{len(validation_rows):,}", flush=True)
    if len(prediction_rows) != len(validation_rows):
        raise ValueError("Incomplete validation predictions.")
    write_csv(output / "sparse_validation_predictions.csv", prediction_rows, list(prediction_rows[0]))
    labels = [r["label"] for r in prediction_rows]
    classification = {}
    for name in variants:
        p = [r[f"probability_{name}"] for r in prediction_rows]
        stats = validation_statistics(labels, p)
        auc = tf.keras.metrics.AUC()
        auc.update_state(labels, p)
        stats["auc"] = float(auc.result())
        classification[name] = stats
    mean_metrics = lambda name, keys: {key: float(np.mean([r[f"{name}_{key}"] for r in prediction_rows])) for key in keys}
    reconstruction = {name: mean_metrics(name, ("mse", "mae", "psnr_db", "ssim", "foreground_mse")) for name in variants[1:]}
    latent = {name: mean_metrics(name, ("mean_absolute_activation", "exact_zero_fraction", "near_zero_fraction")) for name in ("ordinary", "sparse")}
    comparisons = [dict(variant=name, **stats) for name, stats in classification.items()]
    write_csv(output / "sparse_classification_comparison.csv", comparisons, list(comparisons[0]))
    rec_rows = [dict(variant=name, **metrics) for name, metrics in reconstruction.items()]
    write_csv(output / "sparse_reconstruction_comparison.csv", rec_rows, list(rec_rows[0]))
    lat_rows = [dict(model=name, **metrics) for name, metrics in latent.items()]
    write_csv(output / "latent_sparsity_comparison.csv", lat_rows, list(lat_rows[0]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    names = ["Clean", "Noisy", "Ordinary AE", "Sparse AE"]
    for ax, metric in zip(axes, ("accuracy", "recall")):
        bars = ax.bar(names, [classification[name][metric]*100 for name in variants], color=["#557da3", "#bec6d1", "#6b9e9b", "#ac8861"])
        ax.bar_label(bars, fmt="%.2f%%", padding=3)
        ax.set(ylim=(0, 110), ylabel="Percent", title="Validation " + metric.capitalize())
        ax.tick_params(axis="x", labelrotation=15)
    fig.savefig(output / "sparse_classification_comparison.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, key, title in zip(axes, ("mse", "psnr_db", "ssim"), ("MSE (lower is better)", "PSNR (dB)", "SSIM")):
        bars = ax.bar(names[1:], [reconstruction[name][key] for name in variants[1:]], color=["#bec6d1", "#6b9e9b", "#ac8861"])
        ax.bar_label(bars, fmt="%.4g", padding=3); ax.margins(y=.15)
        ax.set_title(title); ax.tick_params(axis="x", labelrotation=15)
    fig.savefig(output / "sparse_reconstruction_comparison.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, key, title in zip(axes, ("mean_absolute_activation", "near_zero_fraction"), ("Mean absolute activation", "Near-zero fraction (<0.001)")):
        bars = ax.bar(["Ordinary AE", "Sparse AE"], [latent[name][key] for name in ("ordinary", "sparse")], color=["#6b9e9b", "#ac8861"])
        ax.bar_label(bars, fmt="%.4f", padding=3); ax.margins(y=.15); ax.set_title(title)
    fig.savefig(output / "latent_sparsity.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 6, figsize=(14, 5), layout="constrained")
    for row_axes, label in zip(axes, (0, 1)):
        _, images, z0, z1 = examples[label]
        maps = [z0.mean(axis=-1), z1.mean(axis=-1)]
        vmax = max(float(m.max()) for m in maps) or 1.
        titles = ("Uninfected: clean" if label == 0 else "Parasitized: clean", "Synthetic noise", "Ordinary AE", "Sparse AE", "Ordinary latent mean", "Sparse latent mean")
        for ax, image, title in zip(row_axes, images + maps, titles):
            ax.imshow(image, **({"cmap": "viridis", "vmin": 0, "vmax": vmax} if image.ndim == 2 else {}))
            ax.set_title(title, fontsize=9); ax.axis("off")
    fig.savefig(output / "sparse_reconstruction_examples.png", dpi=160); plt.close(fig)
    report = {"experiment": "supplement_a_sparse_denoising", "manifest_sha256": MANIFEST_SHA256,
              "train_images": sum(EXPECTED_COUNTS["train"]), "validation_images": len(prediction_rows),
              "test_evaluated_in_this_experiment": False, "prior_phase5_test_already_evaluated": True,
              "frozen_checkpoint_sha256": CHECKPOINT_HASHES, "training": training,
              "synthetic_noise_std": NOISE_STD, "validation_noise_seed": NOISE_SEED,
              "near_zero_threshold": NEAR_ZERO_THRESHOLD, "classification": classification,
              "reconstruction": reconstruction, "latent_sparsity": latent,
              "example_paths": {str(label): item[0] for label, item in examples.items()},
              "limitations": ["Ordinary checkpoint reused from Phase 4, not retrained in this runtime.",
                              "Validation outcomes are exploratory; no new independent test is claimed.",
                              "Synthetic Gaussian noise and heuristic foreground masks are not clinical evidence."]}
    (output / "sparse_denoising_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report
