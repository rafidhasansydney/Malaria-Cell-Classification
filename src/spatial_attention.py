"""Supplement B: matched frozen-feature heads with and without spatial attention."""
import hashlib
import json
import time
import zipfile
from pathlib import Path

import numpy as np

from src.basic_cnn import EXPECTED_COUNTS, MANIFEST_SHA256, make_dataset, validation_statistics
from src.malaria_data import SEED, sha256_file, write_csv

MOBILE_HASH = "a243e18b07e4506563c41566b4ea687485838ff0be5950502ae42fe621668921"
FEATURE_SHAPE = (4, 4, 576)
BATCH_SIZE = 32
HEAD_EPOCHS = 5
HEAD_BATCH = 128
LEARNING_RATE = 1e-4


def unpack_mobile(bundle, output):
    """Reuse the exact Phase 3 model from the same small Supplement A archive."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        data = archive.read("mobilenetv3_small.keras")
        report = json.loads(archive.read("mobilenetv3_small_report.json"))
    if (hashlib.sha256(data).hexdigest() != MOBILE_HASH or report["checkpoint_sha256"] != MOBILE_HASH
            or report["manifest_sha256"] != MANIFEST_SHA256 or report["test_evaluated"]):
        raise ValueError("Original MobileNetV3 checkpoint/report mismatch.")
    path = output / "mobilenetv3_small.keras"
    path.write_bytes(data)
    return path


def build_head(weights, *, attention=False):
    """Identical initial classification weights; optional identity-initialized spatial gate."""
    import tensorflow as tf
    L, K = tf.keras.layers, tf.keras.ops
    inputs = L.Input(FEATURE_SHAPE, name="frozen_features")
    x = inputs
    if attention:
        mean = K.mean(x, axis=-1, keepdims=True)
        maximum = K.max(x, axis=-1, keepdims=True)
        descriptors = L.Concatenate(name="spatial_descriptors")([mean, maximum])
        gate = L.Conv2D(1, 3, padding="same", activation="sigmoid", kernel_initializer="zeros",
                        bias_initializer="zeros", name="spatial_attention_sigmoid")(descriptors)
        # Scaling by 2 starts the gate at one everywhere, so both heads have identical initial predictions.
        gate = L.Rescaling(2., name="spatial_attention_gate")(gate)
        x = L.Multiply(name="attended_features")([x, gate])
    x = L.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = L.Dense(128, activation="relu", name="classifier_dense")(x)
    x = L.Dropout(.30, seed=SEED+3, name="dropout")(x)
    logits = L.Dense(1, dtype="float32", name="classification_logit")(x)
    probs = L.Activation("sigmoid", dtype="float32", name="probability")(logits)
    model = tf.keras.Model(inputs, probs, name="spatial_attention_head" if attention else "control_head")
    model.get_layer("classifier_dense").set_weights(weights[0])
    model.get_layer("classification_logit").set_weights(weights[1])
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"), tf.keras.metrics.AUC(name="auc")])
    return model


def cache_frozen_features(rows, raw_dir, checkpoint):
    """Compute train/validation maps once; no test tensor or fresh image augmentation is used."""
    import tensorflow as tf
    if sha256_file(checkpoint) != MOBILE_HASH:
        raise ValueError("Original checkpoint hash mismatch.")
    original = tf.keras.models.load_model(checkpoint, compile=False)
    original.trainable = False
    feature = original.get_layer("gradcam_features").output
    if tuple(feature.shape[1:]) != FEATURE_SHAPE:
        raise ValueError(f"Unexpected feature shape: {feature.shape}")
    encoder = tf.keras.Model(original.inputs, feature)
    val_model = tf.keras.Model(original.inputs, [feature, original.output])
    weights = [original.get_layer("classifier_dense").get_weights(),
               original.get_layer("parasitized_probability").get_weights()]
    cache = {"head_weights": weights, "original_total_parameters": original.count_params()}
    start = time.perf_counter()
    for split in ("train", "validation"):
        n = sum(EXPECTED_COUNTS[split])
        x = np.empty((n, *FEATURE_SHAPE), dtype=np.float32)
        y = np.empty((n,), dtype=np.int32)
        p = np.empty(n, dtype=np.float32) if split == "validation" else None
        offset = 0
        examples = {}
        for i, (images, labels) in enumerate(make_dataset(rows, raw_dir, split, BATCH_SIZE)):
            labels = labels.numpy().reshape(-1).astype(np.int32)
            batch = len(labels)
            if split == "validation":
                feats, probs = val_model(images, training=False)
                p[offset:offset+batch] = probs.numpy().reshape(-1)
                for j,label in enumerate(labels):
                    if int(label) not in examples:
                        examples[int(label)] = (offset+j, images[j].numpy())
            else:
                feats = encoder(images, training=False)
            x[offset:offset+batch] = feats.numpy()
            y[offset:offset+batch] = labels
            offset += batch
            if i % 60 == 0:
                print(f"{split} features: {offset:,}/{n:,}", flush=True)
        if offset != n or tuple(np.bincount(y, minlength=2)) != EXPECTED_COUNTS[split] or not np.isfinite(x).all():
            raise ValueError(f"Invalid cached {split} features.")
        cache[split] = (x, y)
        if split == "validation":
            selected = [r for r in rows if r["split"] == "validation"]
            if y.tolist() != [r["label"] for r in selected]:
                raise ValueError("Validation order mismatch.")
            cache["original_probabilities"] = p
            cache["examples"] = examples
    cache["feature_extraction_seconds"] = time.perf_counter()-start
    del original, encoder, val_model
    return cache


def train_heads(cache, run_dir):
    import tensorflow as tf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(run_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_x, train_y = cache["train"]
    val_x, val_y = cache["validation"]
    results, histories = {}, {}
    for name in ("control", "attention"):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        model = build_head(cache["head_weights"], attention=(name == "attention"))
        model.summary()
        parity = model(val_x[:128], training=False).numpy().reshape(-1)
        max_error = float(np.max(np.abs(parity-cache["original_probabilities"][:128])))
        if max_error > 1e-4:
            raise ValueError(f"Initial head does not reproduce frozen classifier: {max_error}")
        # Same ordering, shuffle seed, dropout, optimizer, and maximum training budget for both heads.
        ds = tf.data.Dataset.from_tensor_slices((train_x, train_y[:, None].astype(np.float32)))
        ds = ds.shuffle(len(train_y), seed=SEED, reshuffle_each_iteration=True).batch(HEAD_BATCH).prefetch(1)
        val = tf.data.Dataset.from_tensor_slices((val_x, val_y[:, None].astype(np.float32))).batch(HEAD_BATCH).prefetch(1)
        file = output / f"best_{name}_head.keras"
        if file.exists():
            raise FileExistsError(f"Do not overwrite a previous run: {file}")
        C = tf.keras.callbacks
        callbacks = [C.ModelCheckpoint(str(file), monitor="val_loss", mode="min", save_best_only=True, verbose=1),
                     C.ReduceLROnPlateau(monitor="val_loss", mode="min", patience=1, factor=.5, min_lr=1e-6, verbose=1),
                     C.EarlyStopping(monitor="val_loss", mode="min", patience=2, restore_best_weights=True),
                     C.CSVLogger(str(output / f"{name}_head_history.csv")), C.TerminateOnNaN()]
        start = time.perf_counter()
        history = model.fit(ds, validation_data=val, epochs=HEAD_EPOCHS, callbacks=callbacks).history
        if not file.exists() or not np.isfinite(history["val_loss"]).all():
            raise RuntimeError(f"Invalid {name} training run")
        best = int(np.argmin(history["val_loss"]))
        results[name] = {"epochs_completed": len(history["loss"]), "best_epoch": best+1,
                         "best_val_loss": float(history["val_loss"][best]), "initial_max_probability_error": max_error,
                         "training_seconds": time.perf_counter()-start, "head_parameters": model.count_params(),
                         "checkpoint_sha256": sha256_file(file), "checkpoint_bytes": file.stat().st_size}
        histories[name] = history
        del model, ds, val
    report = {"manifest_sha256": MANIFEST_SHA256, "original_checkpoint_sha256": MOBILE_HASH,
              "train_images": len(train_y), "validation_images": len(val_y), "test_evaluated": False,
              "prior_phase5_test_already_evaluated": True, "feature_shape": list(FEATURE_SHAPE),
              "feature_extraction_seconds": cache["feature_extraction_seconds"],
              "original_total_parameters": cache["original_total_parameters"],
              "head_epochs_requested": HEAD_EPOCHS, "batch_size": HEAD_BATCH, "learning_rate": LEARNING_RATE,
              "seed": SEED, "tensorflow_version": tf.__version__, "heads": results}
    (output / "attention_training_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, key, title in zip(axes, ("val_loss", "val_accuracy"), ("Validation loss", "Validation accuracy")):
        for name, h in histories.items(): ax.plot(range(1,len(h[key])+1),h[key],marker="o",label=name)
        ax.set(xlabel="Epoch",title=title); ax.legend(); ax.grid(alpha=.2)
    fig.savefig(output/"attention_training_curves.png", dpi=160); plt.close(fig)
    return report


def class_gradcam(head, features, predicted):
    """Class-logit gradients with respect to frozen spatial features (not an expert mask)."""
    import tensorflow as tf
    logit_model = tf.keras.Model(head.inputs, head.get_layer("classification_logit").output)
    features = tf.convert_to_tensor(features[None], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(features)
        score = logit_model(features, training=False)[0, 0] * (1. if predicted else -1.)
    gradients = tape.gradient(score, features)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heat = tf.nn.relu(tf.reduce_sum(features*weights, axis=-1))[0]
    return (heat / tf.maximum(tf.reduce_max(heat), 1e-12)).numpy()


def evaluate_heads(rows, cache, run_dir):
    import tensorflow as tf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(run_dir)
    training = json.loads((output/"attention_training_report.json").read_text(encoding="utf-8"))
    if training["manifest_sha256"] != MANIFEST_SHA256 or training["original_checkpoint_sha256"] != MOBILE_HASH:
        raise ValueError("Training report integrity mismatch.")
    x,y = cache["validation"]
    selected = [r for r in rows if r["split"] == "validation"]
    if len(selected) != len(y) or y.tolist() != [r["label"] for r in selected]:
        raise ValueError("Validation rows do not match locked manifest.")
    models = {}
    probabilities = {"original":cache["original_probabilities"]}
    for name in ("control","attention"):
        file = output/f"best_{name}_head.keras"
        if sha256_file(file) != training["heads"][name]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {name}")
        model = tf.keras.models.load_model(file, compile=False)
        models[name] = model
        probabilities[name] = model.predict(x, batch_size=HEAD_BATCH, verbose=0).reshape(-1)
    metrics = {}
    for name,p in probabilities.items():
        s = validation_statistics(y,p)
        auc = tf.keras.metrics.AUC(); auc.update_state(y,p)
        s["auc"] = float(auc.result())
        s["binary_crossentropy"] = float(np.mean(-(y*np.log(np.clip(p,1e-7,1-1e-7))+(1-y)*np.log(np.clip(1-p,1e-7,1-1e-7)))))
        metrics[name] = s
    records = [dict(path=r["path"],label=r["label"],group_id=r["group_id"],**{f"probability_{k}":float(v[i]) for k,v in probabilities.items()}) for i,r in enumerate(selected)]
    write_csv(output/"attention_validation_predictions.csv", records,list(records[0]))
    compared = [dict(model=k,**v) for k,v in metrics.items()]
    write_csv(output/"attention_comparison.csv",compared,list(compared[0]))
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax, key in zip(axes,("accuracy","recall")):
        bars=ax.bar(list(metrics),[s[key]*100 for s in metrics.values()],color=["#7793ae","#729e9a","#b09370"])
        ax.bar_label(bars,fmt="%.2f%%",padding=3); ax.set(ylim=(0,110),title=key.capitalize(),ylabel="Percent")
    fig.savefig(output/"attention_comparison.png",dpi=160); plt.close(fig)
    # Fixed first validation cell of each class. Gate values preserve absolute scale [0,2].
    gate_model=tf.keras.Model(models["attention"].inputs,models["attention"].get_layer("spatial_attention_gate").output)
    fig, axes=plt.subplots(2,4,figsize=(11,6),layout="constrained")
    examples={}
    for axrow,label in zip(axes,(0,1)):
        i,image=cache["examples"][label]
        feature=x[i]
        gate=gate_model(feature[None],training=False).numpy()[0,:,:,0]
        maps=[class_gradcam(models[name],feature,probabilities[name][i]>=.5) for name in ("control","attention")]
        axrow[0].imshow(image); axrow[0].set_title("Uninfected" if label==0 else "Parasitized")
        axrow[1].imshow(image); axrow[1].imshow(maps[0],cmap="jet",alpha=.42,extent=(0,127,127,0),vmin=0,vmax=1,interpolation="bilinear"); axrow[1].set_title("Control Grad-CAM")
        im=axrow[2].imshow(gate,cmap="viridis",vmin=0,vmax=2); axrow[2].set_title("Learned spatial gain")
        fig.colorbar(im,ax=axrow[2],fraction=.05)
        axrow[3].imshow(image); axrow[3].imshow(maps[1],cmap="jet",alpha=.42,extent=(0,127,127,0),vmin=0,vmax=1,interpolation="bilinear"); axrow[3].set_title("Attention Grad-CAM")
        for ax in axrow: ax.axis("off")
        examples[str(label)]={"path":selected[i]["path"],"probabilities":{k:float(v[i]) for k,v in probabilities.items()},"gate_min":float(gate.min()),"gate_max":float(gate.max())}
    fig.savefig(output/"attention_examples.png",dpi=160); plt.close(fig)
    report={"experiment":"supplement_b_spatial_attention","training":training,"manifest_sha256":MANIFEST_SHA256,
            "validation_images":len(y),"classification":metrics,"examples":examples,
            "test_evaluated_in_this_experiment":False,"prior_phase5_test_already_evaluated":True,
            "limitations":["Both heads reuse a malaria-trained frozen backbone with native SE attention; only added spatial gating is ablated.","Cached clean features omit fresh augmentation; prior backbone training used augmentation.","One exploratory validation run; 4x4 maps are coarse and not ground-truth segmentation.","The website and original locked classifier remain unchanged."]}
    (output/"attention_report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    return report
