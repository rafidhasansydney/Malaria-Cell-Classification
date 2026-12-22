"""Regenerate the compact web showcase assets from verified Phase 1–5 outputs."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "web" / "assets"
CHARTS = {
    "phase1/dataset_summary.png": "dataset_summary.png",
    "phase1/preprocessing_examples.png": "preprocessing_examples.png",
    "phase2/training_curves.png": "basic_cnn_training.png",
    "phase3/mobilenetv3_small/training_curves.png": "mobilenet_training.png",
    "phase3/efficientnet_b0/training_curves.png": "efficientnet_training.png",
    "phase4/segmentation_examples.png": "segmentation_examples.png",
    "phase4/autoencoder_examples.png": "autoencoder_examples.png",
    "phase4/autoencoder_curves.png": "autoencoder_training.png",
    "phase5/test_confusion_matrices.png": "test_confusion_matrices.png",
    "phase5/test_roc_curves.png": "test_roc_curves.png",
    "research/sparse_denoising/sparse_reconstruction_examples.png": "sparse_reconstruction.png",
    "research/sparse_denoising/latent_sparsity.png": "latent_sparsity.png",
    "research/spatial_attention/attention_examples.png": "spatial_attention.png",
    "research/summary/paired_validation_effects.png": "paired_validation_effects.png",
}


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    for subdir in ("samples", "charts", "model"):
        (ASSETS / subdir).mkdir(parents=True, exist_ok=True)
    test = read("results/phase5/final_test_report.json")
    export = read("results/phase5/deployment/export_report.json")
    verification = read("results/phase5/verification.json")
    assert verification["test_rows_verified"] == 4148 and verification["export_binary_hashes_verified"]
    assert test["test_evaluated"] and export["formats"]["onnx"]["status"] == "verified"
    assert test["deployment_candidate_locked_on_validation"] == export["model"]
    model = ROOT / "artifacts/phase5/deployment/malaria_mobile.onnx"
    head = ROOT / "artifacts/phase5/deployment/gradcam_head_weights.json"
    assert sha(model) == export["formats"]["onnx"]["sha256"]
    for path in (model, head):
        shutil.copyfile(path, ASSETS / "model" / path.name)
    export.pop("sample_paths", None)  # Not needed by the public dashboard.
    export["gradcam_head_sha256"] = sha(head)
    samples = read("results/phase5/demo_samples.json")
    for sample in samples:
        sample.pop("source_path", None)  # Preserve linkage in original research reports only.
        for kind in ("original_image", "gradcam_image"):
            path = ROOT / "results/phase5" / sample[kind]
            shutil.copyfile(path, ASSETS / "samples" / path.name)
            sample[kind] = "assets/samples/" + path.name
    for src, dst in CHARTS.items():
        shutil.copyfile(ROOT / "results" / src, ASSETS / "charts" / dst)
    training = {}
    for key, relative in {
        "basic_cnn": "results/phase2/training_report.json",
        "mobilenetv3_small": "results/phase3/mobilenetv3_small/training_report.json",
        "efficientnet_b0": "results/phase3/efficientnet_b0/training_report.json",
    }.items():
        report = read(relative)
        training[key] = {"validation_threshold_metrics": report["validation_threshold_metrics"]}
    dataset = read("results/phase1/dataset_report.json")
    sparse = read("results/research/sparse_denoising/sparse_denoising_report.json")
    attention = read("results/research/spatial_attention/attention_report.json")
    paired = read("results/research/summary/paired_validation_effects.json")
    assert not sparse["test_evaluated_in_this_experiment"]
    assert not attention["test_evaluated_in_this_experiment"]
    assert sparse["validation_images"] == attention["validation_images"] == paired["n_validation"] == 4155
    assert sparse["manifest_sha256"] == attention["manifest_sha256"]
    data = {
        "supplements": {
            "sparse": {k: sparse[k] for k in ("classification", "reconstruction", "latent_sparsity", "near_zero_threshold", "validation_images")},
            "attention": {k: attention[k] for k in ("classification", "validation_images")},
            "paired": paired,
        },
        "test": test, "export": export,
        "robustness": read("results/phase5/robustness_report.json"),
        "dataset": {key: dataset[key] for key in ("unique_images", "original_counts", "splits", "image_size", "leakage_checks")},
        "phase4": read("results/phase4/phase4_report.json"),
        "samples": samples, "training": training,
    }
    (ASSETS / "research.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    # Retain other research chart originals in results/; no unused copies in web assets.
    for name in ("validation_ablation.png", "test_comparison.png", "robustness_comparison.png", "gradcam_examples.png"):
        p = ASSETS / "charts" / name
        if p.is_file():
            p.unlink()
    print("Prepared verified web assets:", sum(p.stat().st_size for p in ASSETS.rglob("*") if p.is_file()), "bytes")


if __name__ == "__main__":
    prepare()
