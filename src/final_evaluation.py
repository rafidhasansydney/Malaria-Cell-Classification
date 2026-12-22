"""Phase 5: locked held-out evaluation, Grad-CAM, robustness and inference export."""

import hashlib
import json
import math
import random
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.basic_cnn import MANIFEST_SHA256, EXPECTED_COUNTS, read_locked_manifest, validation_statistics
from src.malaria_data import IMAGE_SIZE, SEED, sha256_file, write_csv

CHECKPOINTS = {
    "basic_cnn": "82db61847e61afaa4bb3b401b591b4de532070d8efc870f2f7b7f0661f441988",
    "mobilenetv3_small": "a243e18b07e4506563c41566b4ea687485838ff0be5950502ae42fe621668921",
    "efficientnet_b0": "3a4ce3a9066d14213151c4432fc1eda6e4faffa115ff3be9d146c634ce53f027",
    "autoencoder": "cf1d76d4093bbc2c9dc02fc5034f7972c0d352053bec12ac5678b4b240f673f4",
}
MODELS = {"basic_cnn": "Basic CNN", "mobilenetv3_small": "MobileNetV3-Small", "efficientnet_b0": "EfficientNet-B0"}
DEPLOYMENT_MODEL = "mobilenetv3_small"  # Locked before test evaluation, according to validation results.
THRESHOLD = 0.5
BATCH_SIZE = 32
PAPER_ACCURACY = 0.89


def unpack_verified_bundle(bundle, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        for key, expected in CHECKPOINTS.items():
            data = archive.read(key + ".keras")
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Incorrect Phase 2–4 checkpoint: {key}")
            report = json.loads(archive.read(key + "_report.json"))
            if report["manifest_sha256"] != MANIFEST_SHA256 or report["test_evaluated"]:
                raise ValueError(f"Unexpected report protocol for {key}")
            report_hash = report["autoencoder"]["checkpoint_sha256"] if key == "autoencoder" else report["checkpoint_sha256"]
            if report_hash != expected:
                raise ValueError(f"Report checkpoint hash mismatch: {key}")
            path = output / (key + ".keras")
            if not path.exists() or sha256_file(path) != expected:
                path.write_bytes(data)
            (output / (key + "_report.json")).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {key: output / (key + ".keras") for key in CHECKPOINTS}


def decode_image(path, size=IMAGE_SIZE):
    import tensorflow as tf

    image = tf.io.decode_png(tf.io.read_file(path), channels=3)
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize_with_pad(image, size, size, antialias=True)
    return tf.ensure_shape(tf.clip_by_value(image, 0., 1.), (size, size, 3))


def make_eval_dataset(rows, raw_dir, split="test", batch_size=BATCH_SIZE, size=IMAGE_SIZE):
    import tensorflow as tf

    if split not in ("validation", "test"):
        raise ValueError("Final evaluation only supports validation and test partitions.")
    chosen = [r for r in rows if r["split"] == split]
    paths = [str(Path(raw_dir) / r["path"]) for r in chosen]
    labels = [r["label"] for r in chosen]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda path, label: (decode_image(path, size), tf.cast(label, tf.float32)),
                num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE), chosen


def roc_curve_exact(labels, probabilities):
    """Exact empirical ROC curve; equal scores share a threshold."""
    y = np.asarray(labels, int).reshape(-1)
    p = np.asarray(probabilities, float).reshape(-1)
    if len(y) != len(p) or not np.all(np.isin(y, [0, 1])) or not np.isfinite(p).all() or set(y) != {0, 1}:
        raise ValueError("Both binary labels and finite scores are required for ROC-AUC.")
    order = np.argsort(-p, kind="stable")
    ys, ps = y[order], p[order]
    endpoints = np.r_[np.where(np.diff(ps) != 0)[0], len(ps)-1]
    tp = np.r_[0., np.cumsum(ys)[endpoints]]
    fp = np.r_[0., np.cumsum(1-ys)[endpoints]]
    tpr, fpr = tp/ys.sum(), fp/(1-ys).sum()
    auc = float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2))
    return fpr, tpr, auc


def metrics_for(labels, probabilities):
    stats = validation_statistics(labels, probabilities, threshold=THRESHOLD)
    _, _, stats["auc"] = roc_curve_exact(labels, probabilities)
    y, p = np.asarray(labels, float), np.clip(np.asarray(probabilities, float), 1e-7, 1-1e-7)
    stats["binary_crossentropy"] = float(np.mean(-(y*np.log(p)+(1-y)*np.log(1-p))))
    return stats


def patient_group_bootstrap(rows, probabilities, n_resamples=1000):
    """Percentile intervals by resampling whole test patient groups, not individual cells."""
    grouped = {}
    for row, p in zip(rows, probabilities):
        counts = grouped.setdefault(row["group_id"], np.zeros(4, dtype=np.int64))
        counts[2*int(row["label"]) + int(p >= THRESHOLD)] += 1
    counts = np.stack([grouped[key] for key in sorted(grouped)])
    generator = np.random.default_rng(SEED)
    sampled = counts[generator.integers(0, len(counts), size=(n_resamples, len(counts)))].sum(axis=1)
    tn, fp, fn, tp = sampled.T
    estimates = {"accuracy": (tn+tp)/sampled.sum(axis=1), "recall": tp/np.maximum(tp+fn, 1),
                 "f1": 2*tp/np.maximum(2*tp+fp+fn, 1)}
    return {key: [float(x) for x in np.percentile(values, [2.5, 97.5])] for key, values in estimates.items()}


def benchmark_model(model, image, repetitions=30):
    import tensorflow as tf

    for _ in range(5):
        model(image, training=False).numpy()
    milliseconds = []
    for _ in range(repetitions):
        start = time.perf_counter()
        model(image, training=False).numpy()  # Synchronize device work.
        milliseconds.append((time.perf_counter()-start)*1000)
    return {"batch_size": 1, "repetitions": repetitions, "median_ms": float(np.median(milliseconds)),
            "p95_ms": float(np.percentile(milliseconds, 95)), "timing_scope": "Keras eager inference, preprocessed tensor; includes synchronization",
            "accelerator_available": [d.name for d in tf.config.list_physical_devices("GPU")]}


def evaluate_final_models(rows, raw_dir, checkpoints, output_dir, batch_size=BATCH_SIZE):
    import tensorflow as tf

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    test, test_rows = make_eval_dataset(rows, raw_dir, "test", batch_size)
    if len(test_rows) != sum(EXPECTED_COUNTS["test"]):
        raise ValueError("Locked test image count mismatch.")
    labels = [r["label"] for r in test_rows]
    first_val = next(r for r in rows if r["split"] == "validation")
    reference = decode_image(str(Path(raw_dir)/first_val["path"]))[None, ...]
    reports, prediction_rows = {}, [dict(path=r["path"], label=r["label"], group_id=r["group_id"]) for r in test_rows]
    for key, name in MODELS.items():
        checkpoint = Path(checkpoints[key])
        if sha256_file(checkpoint) != CHECKPOINTS[key]:
            raise ValueError(f"Unexpected classifier checkpoint: {key}")
        model = tf.keras.models.load_model(checkpoint, compile=False)
        print(f"Final test: {name} ({len(test_rows):,} images)")
        probabilities = model.predict(test, verbose=1).reshape(-1)
        stats = metrics_for(labels, probabilities)
        ci = patient_group_bootstrap(test_rows, probabilities)
        for i, probability in enumerate(probabilities):
            prediction_rows[i][f"probability_{key}"] = float(probability)
        reports[key] = {"model": name, "checkpoint_sha256": CHECKPOINTS[key], "checkpoint_bytes": checkpoint.stat().st_size,
                        "parameters": model.count_params(), "test_metrics": stats, "group_bootstrap_95_ci": ci,
                        "inference_latency": benchmark_model(model, reference)}
        del model
        tf.keras.backend.clear_session()
    write_csv(output/"test_predictions.csv", prediction_rows, list(prediction_rows[0]))
    comparison = [dict(model=report["model"], **report["test_metrics"], parameters=report["parameters"],
                       checkpoint_bytes=report["checkpoint_bytes"], median_inference_ms=report["inference_latency"]["median_ms"],
                       accuracy_ci_low=report["group_bootstrap_95_ci"]["accuracy"][0],
                       accuracy_ci_high=report["group_bootstrap_95_ci"]["accuracy"][1]) for report in reports.values()]
    write_csv(output/"test_comparison.csv", comparison, list(comparison[0]))
    plot_test_results(reports, prediction_rows, output)
    report = {"manifest_sha256": MANIFEST_SHA256, "test_images": len(test_rows), "test_groups": len({r["group_id"] for r in test_rows}),
              "test_evaluated": True, "threshold": THRESHOLD, "deployment_candidate_locked_on_validation": DEPLOYMENT_MODEL,
              "validation_selection_reason": "Highest validation accuracy and recall among three trained models; clean input chosen in Phase 4",
              "test_metrics_not_used_for_model_selection": True, "reported_paper_accuracy": PAPER_ACCURACY,
              "paper_comparison_scope": "Published result, not a reproduced baseline. Paper methods specify 15% test while Table 4 reports support 2756; exact comparison split is not identical/available.",
              "tensorflow_version": tf.__version__, "models": reports}
    (output/"final_test_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def plot_test_results(reports, rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    labels = [r["label"] for r in rows]
    for key, report in reports.items():
        fpr, tpr, auc = roc_curve_exact(labels, [r[f"probability_{key}"] for r in rows])
        ax.plot(fpr, tpr, label=f"{report['model']} ({auc:.4f})")
    ax.plot([0,1],[0,1],"--",color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves — held-out test images", xlim=(0,1), ylim=(0,1.02))
    ax.legend(loc="lower right")
    fig.savefig(output/"test_roc_curves.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1,len(reports),figsize=(12,4),layout="constrained")
    for ax, report in zip(axes, reports.values()):
        m = report["test_metrics"]
        matrix = np.array([[m["tn"],m["fp"]],[m["fn"],m["tp"]]])
        ax.imshow(matrix,cmap="Blues",vmin=0,vmax=2080)
        for (i,j),v in np.ndenumerate(matrix):
            ax.text(j,i,str(v),ha="center",va="center",color="white" if v>1040 else "black")
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Uninfected","Parasitized"],yticklabels=["Uninfected","Parasitized"],
               xlabel="Predicted",ylabel="Actual",title=report["model"])
    fig.savefig(output/"test_confusion_matrices.png",dpi=160);plt.close(fig)
    fig, ax = plt.subplots(figsize=(10,5),layout="constrained")
    keys=("accuracy","recall","f1","auc"); positions=np.arange(len(keys));width=.24
    for i, report in enumerate(reports.values()):
        values=[report["test_metrics"][k] for k in keys]
        bars=ax.bar(positions+(i-1)*width,values,width,label=report["model"])
        ax.bar_label(bars,labels=[f"{v:.2%}" for v in values],fontsize=8,padding=3)
    ax.axhline(.95,ls="--",color="#475569",lw=1,label="Proposal accuracy target (95%)")
    ax.set(xticks=positions,xticklabels=["Accuracy","Recall","F1","ROC-AUC"],ylim=(0,1.13),ylabel="Score",title="Final held-out test performance")
    ax.legend(loc="lower center",ncol=2)
    fig.savefig(output/"test_comparison.png",dpi=160);plt.close(fig)


def gradcam_heatmap(model, image, predicted_label):
    """Class-specific logit Grad-CAM; spatial feature map is coarse, not an annotated mask."""
    import tensorflow as tf

    classifier = model.get_layer("parasitized_probability")
    extractor = tf.keras.Model(model.inputs, [model.get_layer("gradcam_features").output, classifier.input])
    with tf.GradientTape() as tape:
        tape.watch(image)
        features, head_input = extractor(image, training=False)
        logit = tf.linalg.matmul(head_input, classifier.kernel) + classifier.bias
        score = logit[:, 0] * (1.0 if predicted_label else -1.0)
    gradients = tape.gradient(score, features)
    if gradients is None:
        raise RuntimeError("Grad-CAM gradient is unavailable.")
    weights = tf.reduce_mean(gradients, axis=(1,2))
    heat = tf.nn.relu(tf.reduce_sum(features*weights[:,None,None,:], axis=-1))[0]
    peak = float(tf.reduce_max(heat))
    heat = heat/max(peak, 1e-12)
    return heat.numpy(), peak > 1e-12


def generate_demo_samples(rows, raw_dir, checkpoints, output_dir):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tensorflow as tf

    output = Path(output_dir)
    with (output/"test_predictions.csv").open(encoding="utf-8",newline="") as handle:
        predictions = list(csv.DictReader(handle))
    key = DEPLOYMENT_MODEL
    def predicted(row): return int(float(row[f"probability_{key}"]) >= THRESHOLD)
    chosen = []
    for label, name in ((0,"uninfected"),(1,"parasitized")):
        pool = [r for r in predictions if int(r["label"]) == label and predicted(r) == label]
        if pool: chosen.append((f"demo_{name}",pool[0],"curated correct example"))
        else:
            pool = [r for r in predictions if int(r["label"]) == label]
            chosen.append((f"demo_{name}",pool[0],"fixed labelled example (no correct prediction available)"))
    for label, name in ((0,"false_positive"),(1,"false_negative")):
        pool = [r for r in predictions if int(r["label"]) == label and predicted(r) != label]
        if pool: chosen.append((name,pool[0],"first misclassified test cell of this error type"))
    sample_dir = output/"demo_samples"; sample_dir.mkdir(exist_ok=True)
    model = tf.keras.models.load_model(checkpoints[key],compile=False)
    samples=[]; fig,axes=plt.subplots(len(chosen),3,figsize=(9,3*len(chosen)),layout="constrained",squeeze=False)
    for i,(name,row,selection) in enumerate(chosen):
        path=Path(raw_dir)/row["path"]
        image=decode_image(str(path))[None,...]
        p=float(model(image,training=False).numpy().reshape(-1)[0])
        label=int(p>=THRESHOLD)
        heat,nonzero=gradcam_heatmap(model,image,label)
        normalized=image.numpy()[0]
        resized=tf.image.resize(heat[...,None],(IMAGE_SIZE,IMAGE_SIZE),method="bilinear").numpy()[...,0]
        color=plt.get_cmap("jet")(resized)[...,:3]
        overlay=np.clip(normalized*.6+color*.4,0,1) if nonzero else normalized
        shutil.copy2(path,sample_dir/(name+".png"))
        Image.fromarray(np.round(overlay*255).astype(np.uint8)).save(sample_dir/(name+"_gradcam.png"))
        for ax, value,title in zip(axes[i],(normalized,resized,overlay),(f"True: {'Parasitized' if int(row['label']) else 'Uninfected'}","Grad-CAM (coarse)",f"Pred: {'Parasitized' if label else 'Uninfected'}; p={p:.3f}")):
            ax.imshow(value,cmap="jet" if value.ndim==2 else None,vmin=0,vmax=1);ax.set_title(title,fontsize=9);ax.axis("off")
        samples.append({"id":name,"source_path":row["path"],"selection":selection,"true_label":int(row["label"]),"predicted_label":label,
                        "probability_parasitized":p,"original_image":f"demo_samples/{name}.png","gradcam_image":f"demo_samples/{name}_gradcam.png","nonzero_heatmap":nonzero})
    fig.savefig(output/"gradcam_examples.png",dpi=150);plt.close(fig)
    (output/"demo_samples.json").write_text(json.dumps(samples,indent=2),encoding="utf-8")
    return samples


def robustness_experiment(rows, raw_dir, checkpoints, output_dir, batch_size=BATCH_SIZE):
    import tensorflow as tf
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dataset, test_rows = make_eval_dataset(rows,raw_dir,"test",batch_size)
    classifier=tf.keras.models.load_model(checkpoints[DEPLOYMENT_MODEL],compile=False)
    ae=tf.keras.models.load_model(checkpoints["autoencoder"],compile=False)
    variants=("clean","blur_sigma_1_2","darker_0_65","brighter_1_35","gaussian_noise_0_10","autoencoder_denoised")
    probabilities={name:[] for name in variants}; labels=[]
    x=np.arange(-2,3,dtype=np.float32);kernel=np.exp(-x*x/(2*1.2**2));kernel/=kernel.sum()
    filt=np.tile(np.outer(kernel,kernel)[:,:,None,None],(1,1,3,1))
    for index,(images,targets) in enumerate(dataset):
        blurred=tf.nn.depthwise_conv2d(tf.pad(images,[[0,0],[2,2],[2,2],[0,0]],mode="REFLECT"),filt,[1,1,1,1],"VALID")
        noise=tf.random.stateless_normal(tf.shape(images),seed=[SEED+200,index],stddev=.1)
        noisy=tf.clip_by_value(images+noise,0.,1.)
        inputs=(images,blurred,tf.clip_by_value(images*.65,0.,1.),tf.clip_by_value(images*1.35,0.,1.),noisy,ae(noisy,training=False))
        labels.extend(targets.numpy().astype(int).tolist())
        for name, variant in zip(variants,inputs):
            probabilities[name].extend(classifier(variant,training=False).numpy().reshape(-1).tolist())
        if index%30==0:print(f"Robustness test: {len(labels):,}/{len(test_rows):,}")
    if labels != [r["label"] for r in test_rows]: raise ValueError("Robustness evaluation order mismatch")
    stats={name:metrics_for(labels,probabilities[name]) for name in variants}
    output=Path(output_dir)
    results=[dict(path=r["path"],label=r["label"],**{f"probability_{name}":probabilities[name][i] for name in variants}) for i,r in enumerate(test_rows)]
    write_csv(output/"robustness_predictions.csv",results,list(results[0]))
    comp=[dict(variant=name,**m) for name,m in stats.items()];write_csv(output/"robustness_comparison.csv",comp,list(comp[0]))
    fig,ax=plt.subplots(figsize=(10,4.5),layout="constrained")
    names=list(variants); pos=np.arange(len(names)); width=.36
    for offset,key in [(-width/2,"accuracy"),(width/2,"recall")]:
        bars=ax.bar(pos+offset,[stats[v][key] for v in names],width,label=key.capitalize())
        ax.bar_label(bars,labels=[f"{stats[v][key]:.1%}" for v in names],fontsize=8,padding=2)
    ax.set(xticks=pos,xticklabels=["Clean","Blur σ1.2","Darker","Brighter","Gaussian noise","Denoised"],ylim=(0,1.13),ylabel="Score",title="Synthetic robustness — locked MobileNetV3-Small on test images")
    ax.legend();fig.savefig(output/"robustness_comparison.png",dpi=160);plt.close(fig)
    report={"test_images":len(labels),"synthetic_variants":stats,"note":"Fixed synthetic stress levels; no tuning. Not evidence of robustness to real-world clinical degradation."}
    (output/"robustness_report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    return report


def build_deployment_model(model):
    """Inference-only graph without random augmentation, plus spatial features for live Grad-CAM."""
    import tensorflow as tf

    inputs=tf.keras.Input((IMAGE_SIZE,IMAGE_SIZE,3),name="normalized_rgb")
    x=model.get_layer("to_backbone_pixel_range")(inputs)
    x=model.get_layer("MobileNetV3Small")(x,training=False)
    features=model.get_layer("gradcam_features")(x)
    x=model.get_layer("global_average_pool")(features)
    x=model.get_layer("classifier_dense")(x)
    probability=model.get_layer("parasitized_probability")(x)  # Dropout is identity at inference.
    return tf.keras.Model(inputs,[probability,features],name="malaria_inference")


def export_deployment(rows, raw_dir, checkpoint, output_dir, *, attempt_onnx=True):
    """Verify exports on predetermined validation examples; test scores never select the format."""
    import tensorflow as tf

    output=Path(output_dir);export_dir=output/"deployment";export_dir.mkdir(exist_ok=True)
    if sha256_file(checkpoint)!=CHECKPOINTS[DEPLOYMENT_MODEL]:raise ValueError("Deployment checkpoint mismatch")
    original=tf.keras.models.load_model(checkpoint,compile=False)
    inference=build_deployment_model(original)
    # Validate on an equal, fixed selection of 32 validation images per class.
    rng=random.Random(SEED)
    samples=[]
    for label in (0,1):samples.extend(rng.sample([r for r in rows if r["split"]=="validation" and r["label"]==label],32))
    x=np.stack([decode_image(str(Path(raw_dir)/r["path"])).numpy() for r in samples])
    expected=original(x,training=False).numpy().reshape(-1)
    expected_probs,expected_features=inference(x,training=False)
    if not np.allclose(expected,expected_probs.numpy().reshape(-1),atol=1e-6):raise ValueError("Inference graph does not reproduce original probabilities")
    dense=original.get_layer("classifier_dense");final=original.get_layer("parasitized_probability")
    weights={"dense_kernel":dense.kernel.numpy().tolist(),"dense_bias":dense.bias.numpy().tolist(),"output_kernel":final.kernel.numpy().reshape(-1).tolist(),
             "output_bias":float(final.bias.numpy()[0]),"feature_shape":list(expected_features.shape[1:]),"gradcam_method":"Class-logit Grad-CAM using GAP and dense ReLU chain rule"}
    (export_dir/"gradcam_head_weights.json").write_text(json.dumps(weights,separators=(",",":")),encoding="utf-8")
    report={"model":DEPLOYMENT_MODEL,"checkpoint_sha256":CHECKPOINTS[DEPLOYMENT_MODEL],"validation_parity_samples":len(samples),
            "sample_paths":[r["path"] for r in samples],"input_shape":[1,IMAGE_SIZE,IMAGE_SIZE,3],"input_range":[0,1],"threshold":THRESHOLD,"formats":{}}
    signature=[tf.TensorSpec((1,IMAGE_SIZE,IMAGE_SIZE,3),tf.float32,name="normalized_rgb")]

    def check_outputs(run, name, path, metadata):
        probs=[];features=[];times=[]
        for i in range(len(x)):
            start=time.perf_counter(); outputs=run(x[i:i+1]);times.append((time.perf_counter()-start)*1000)
            p=next(value for value in outputs if np.asarray(value).ndim==2 and np.asarray(value).shape[-1]==1)
            fmap=next(value for value in outputs if np.asarray(value).ndim==4)
            probs.append(float(np.asarray(p).reshape(-1)[0]));features.append(np.asarray(fmap)[0])
        diff=float(np.max(np.abs(np.asarray(probs)-expected)))
        feature_diff=float(np.max(np.abs(np.stack(features)-expected_features.numpy())))
        agreement=float(np.mean((np.asarray(probs)>=THRESHOLD)==(expected>=THRESHOLD)))
        return {"status":"verified" if diff<=1e-4 and agreement==1.0 and feature_diff<=1e-3 else "parity_failed",
                "file":path.name,"bytes":path.stat().st_size,"sha256":sha256_file(path),"max_probability_error":diff,
                "max_feature_error":feature_diff,"classification_agreement":agreement,"median_runtime_ms":float(np.median(times[1:])),**metadata}

    # TFLite float32 is an inference-only fallback; no optimizer or training augmentation.
    try:
        tflite_path=export_dir/"malaria_mobile.tflite"
        saved=export_dir/"_temporary_saved_model"
        inference.export(str(saved),format="tf_saved_model",input_signature=signature,verbose=False)
        converter=tf.lite.TFLiteConverter.from_saved_model(str(saved))
        tflite_path.write_bytes(converter.convert())
        interpreter=tf.lite.Interpreter(model_path=str(tflite_path));interpreter.allocate_tensors()
        in_detail=interpreter.get_input_details()[0];out_details=interpreter.get_output_details()
        def run_tflite(value):
            interpreter.set_tensor(in_detail["index"],value.astype(np.float32));interpreter.invoke()
            return [interpreter.get_tensor(d["index"]) for d in out_details]
        report["formats"]["tflite"]=check_outputs(run_tflite,"tflite",tflite_path,{"input_name":in_detail["name"],"outputs":[{"name":d["name"],"shape":d["shape"].tolist()} for d in out_details]})
    except Exception as error:
        report["formats"]["tflite"]={"status":"failed","reason":str(error)[:1000]}
    finally:
        temp=export_dir/"_temporary_saved_model"
        if temp.exists():shutil.rmtree(temp)
    if attempt_onnx:
        try:
            import onnxruntime as ort
            onnx_path=export_dir/"malaria_mobile.onnx"
            inference.export(str(onnx_path),format="onnx",input_signature=signature,verbose=False)
            session=ort.InferenceSession(str(onnx_path),providers=["CPUExecutionProvider"])
            inp=session.get_inputs()[0].name
            report["formats"]["onnx"]=check_outputs(lambda value:session.run(None,{inp:value.astype(np.float32)}),"onnx",onnx_path,
                {"input_name":inp,"outputs":[{"name":o.name,"shape":o.shape} for o in session.get_outputs()]})
        except Exception as error:
            report["formats"]["onnx"]={"status":"failed","reason":str(error)[:1000]}
    # Only verified artifacts are candidates for public deployment.
    report["recommended_format"] = next((key for key in ("onnx","tflite") if report["formats"].get(key,{}).get("status")=="verified"),None)
    (export_dir/"export_report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    return report
