"""Phase 1: download, audit and partition the NIH malaria cell dataset."""

import argparse
import ast
import csv
import hashlib
import io
import json
import random
import re
import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageEnhance, ImageOps


SOURCE = "https://data.lhncbc.nlm.nih.gov/public/Malaria/"
ASSETS = {
    "cell_images.zip": 353452851,
    "patientid_cellmapping_parasitized.csv": 761124,
    "patientid_cellmapping_uninfected.csv": 667059,
}
CLASSES = {"Uninfected": 0, "Parasitized": 1}
SPLITS = ("train", "validation", "test")
RATIOS = (0.70, 0.15, 0.15)
SEED = 42
IMAGE_SIZE = 128
EXPECTED_PER_CLASS = 13779


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_sources(raw_dir):
    """Save the three official assets; keep incomplete downloads separate."""
    directory = Path(raw_dir) / "downloads"
    directory.mkdir(parents=True, exist_ok=True)
    for filename, expected_bytes in ASSETS.items():
        target = directory / filename
        if target.exists() and target.stat().st_size == expected_bytes:
            print(f"Using existing {filename}")
            continue
        partial = target.with_suffix(target.suffix + ".part")
        print(f"Downloading {filename} ({expected_bytes / 2**20:.1f} MiB)")
        request = urllib.request.Request(SOURCE + filename, headers={"User-Agent": "MalariaCourseProject/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        if partial.stat().st_size != expected_bytes:
            raise ValueError(f"Unexpected download size for {filename}; check the official index before proceeding.")
        partial.replace(target)
    return directory


def read_patient_mapping(path):
    """Resolve NIH's headerless, padded CSV rows containing Python filename lists."""
    mapping = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for number, row in enumerate(csv.reader(handle), 1):
            fields = [item.strip() for item in row if item.strip()]
            if not fields:
                continue
            patient = fields[0].casefold()
            try:
                names = ast.literal_eval(",".join(fields[1:]))
            except (ValueError, SyntaxError) as error:
                raise ValueError(f"Invalid NIH mapping: {path}, row {number}") from error
            if not patient or not isinstance(names, (list, tuple)):
                raise ValueError(f"Invalid patient or filename list: {path}, row {number}")
            for name in names:
                if not isinstance(name, str) or not name.lower().endswith(".png"):
                    raise ValueError(f"Invalid image filename in {path}, row {number}")
                previous = mapping.setdefault(name, patient)
                if previous != patient:
                    raise ValueError(f"Conflicting patient IDs for {name}")
    return mapping


class GroupLinks:
    """Merge conservative filename groups and official patient identifiers."""

    def __init__(self):
        self.parents = {}

    def find(self, value):
        self.parents.setdefault(value, value)
        while self.parents[value] != value:
            self.parents[value] = self.parents[self.parents[value]]
            value = self.parents[value]
        return value

    def join(self, first, second):
        a, b = sorted((self.find(first), self.find(second)))
        self.parents[b] = a


def collect_records(raw_dir, expected_per_class=EXPECTED_PER_CLASS):
    """Decode PNGs, check official mappings and safely materialize image files."""
    raw_dir = Path(raw_dir)
    downloads = raw_dir / "downloads"
    maps = {name: read_patient_mapping(downloads / f"patientid_cellmapping_{name.lower()}.csv") for name in CLASSES}
    records, links, seen = [], GroupLinks(), set()
    with zipfile.ZipFile(downloads / "cell_images.zip") as archive:
        for info in sorted(archive.infolist(), key=lambda entry: entry.filename):
            parts = PurePosixPath(info.filename).parts
            if info.is_dir() or len(parts) != 3 or parts[0] != "cell_images" or parts[1] not in CLASSES or not parts[2].lower().endswith(".png"):
                continue
            folder, name = parts[1:]
            if name in (".", "..") or "\\" in name or ":" in name:
                raise ValueError(f"Unsafe image path: {info.filename}")
            if info.filename in seen:
                raise ValueError(f"Repeated archive member: {info.filename}")
            seen.add(info.filename)
            if name not in maps[folder]:
                raise ValueError(f"No official patient mapping for {info.filename}")
            patient = maps[folder][name]
            leading = re.match(r"^C(\d+)", name, re.IGNORECASE)
            if leading is None:
                raise ValueError(f"No conservative C-number group for {name}")
            c_id = f"C{int(leading.group(1))}"
            links.join(f"cellgroup:{c_id}", f"patient:{patient}")
            content = archive.read(info)  # ZIP also checks CRC when decoding.
            with Image.open(io.BytesIO(content)) as original:
                rgb = original.convert("RGB")
                width, height = rgb.size
                pixel_hash = hashlib.sha256(f"{width}x{height}:".encode() + rgb.tobytes()).hexdigest()
            relative = "/".join(parts)
            target = raw_dir.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.read_bytes() != content:
                target.write_bytes(content)
            records.append({"path": relative, "class_name": folder, "label": CLASSES[folder],
                            "patient_id": patient, "c_group": c_id, "width": width,
                            "height": height, "pixel_sha256": pixel_hash})
    counts = Counter(r["class_name"] for r in records)
    if set(counts) != set(CLASSES) or (expected_per_class is not None and any(counts[c] != expected_per_class for c in CLASSES)):
        raise ValueError(f"Unexpected dataset counts: {dict(counts)}")
    for record in records:
        record["group_id"] = links.find(f"cellgroup:{record['c_group']}")
    # Keep one copy of identical RGB pixels; exclude ambiguous conflicting labels.
    hashes = defaultdict(list)
    for record in records:
        hashes[record["pixel_sha256"]].append(record)
    clean, excluded = [], []
    for copies in hashes.values():
        if len({row["label"] for row in copies}) > 1:
            excluded.extend(dict(row, reason="conflicting_labels") for row in copies)
        else:
            clean.append(copies[0])
            excluded.extend(dict(row, reason="identical_pixels") for row in copies[1:])
    return sorted(clean, key=lambda r: r["path"]), excluded, dict(counts)


def split_records(records, seed=SEED, trials=2500):
    """Select a reproducible group partition balanced against target class ratios."""
    groups = defaultdict(list)
    for row in records:
        groups[row["group_id"]].append(row)
    keys = sorted(groups)
    n = len(keys)
    if n < 3:
        raise ValueError("Need at least three independent groups.")
    n_holdout = max(1, round(n * RATIOS[1]))
    n_train = n - 2 * n_holdout
    if n_train < 1:
        raise ValueError("Not enough groups for all splits.")
    counts = {key: np.bincount([r["label"] for r in groups[key]], minlength=2) for key in keys}
    totals = sum(counts.values())
    desired = np.asarray(RATIOS)[:, None] * totals[None, :]
    rng = random.Random(seed)
    best, best_score = None, float("inf")
    for _ in range(trials):
        order = keys.copy()
        rng.shuffle(order)
        partitions = [order[:n_train], order[n_train:n_train+n_holdout], order[n_train+n_holdout:]]
        actual = np.stack([sum(counts[key] for key in part) for part in partitions])
        if np.any(actual == 0):
            continue
        score = float(np.sum(((actual - desired) / np.maximum(desired, 1)) ** 2))
        if score < best_score:
            best, best_score = partitions, score
    if best is None:
        raise ValueError("Could not assign both classes to every group partition.")
    assignments = {key: split for split, part in zip(SPLITS, best) for key in part}
    manifest = [dict(row, split=assignments[row["group_id"]]) for row in records]
    verify_disjoint(manifest)
    return manifest


def verify_disjoint(manifest):
    """Raise on cross-split patient, C-number, group, image hash or path leakage."""
    for field in ("patient_id", "c_group", "group_id", "pixel_sha256", "path"):
        assignments = {}
        for row in manifest:
            value, split = row[field], row["split"]
            if assignments.setdefault(value, split) != split:
                raise ValueError(f"Cross-split leakage detected in {field}: {value}")
    if {row["split"] for row in manifest} != set(SPLITS):
        raise ValueError("All three splits must be present.")
    if len({r["path"] for r in manifest}) != len(manifest) or len({r["pixel_sha256"] for r in manifest}) != len(manifest):
        raise ValueError("Expected one row per unique image and pixel hash.")


def resized_image(path, size=IMAGE_SIZE):
    """Use aspect-preserving resize and black padding, returning an RGB image."""
    with Image.open(path) as full:
        return ImageOps.pad(full.convert("RGB"), (size, size), method=Image.Resampling.BILINEAR, color=(0, 0, 0))


def augment_image(image, rng):
    """Mild augmentation for TRAIN images only; do not use for validation/test."""
    if rng.random() < 0.5:
        image = ImageOps.mirror(image)
    if rng.random() < 0.5:
        image = ImageOps.flip(image)
    image = image.rotate(rng.uniform(-12, 12), resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    return ImageEnhance.Brightness(image).enhance(rng.uniform(0.9, 1.1))


def preprocess_image(path, size=IMAGE_SIZE, training=False, rng=None):
    image = resized_image(path, size)
    if training:
        image = augment_image(image, rng if rng is not None else random.Random())
    return np.asarray(image, dtype=np.float32) / 255.0


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_plots(raw_dir, output_dir, manifest, seed=SEED):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    rows = [r for r in manifest if r["split"] == "train"]
    rng = random.Random(seed)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for index, name in enumerate(CLASSES):
        values = [sum(r["class_name"] == name and r["split"] == split for r in manifest) for split in SPLITS]
        axes[0].bar(np.arange(3) + (index - 0.5)*0.34, values, width=0.34, label=name)
    axes[0].set(xticks=range(3), xticklabels=SPLITS, ylabel="Unique images", title="Patient-grouped split")
    axes[0].legend()
    axes[1].scatter([r["width"] for r in rows], [r["height"] for r in rows], s=4, alpha=0.15)
    axes[1].set(xlabel="Width (px)", ylabel="Height (px)", title="Training image dimensions")
    fig.savefig(output / "dataset_summary.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(9, 6), layout="constrained")
    for ax_row, name in zip(axes, CLASSES):
        record = rng.choice([r for r in rows if r["class_name"] == name])
        path = Path(raw_dir) / record["path"]
        with Image.open(path) as original:
            ax_row[0].imshow(original.convert("RGB"))
        ax_row[0].set_title(f"{name}: original")
        ax_row[1].imshow(preprocess_image(path))
        ax_row[1].set_title(f"Resized {IMAGE_SIZE}×{IMAGE_SIZE}, normalized")
        ax_row[2].imshow(preprocess_image(path, training=True, rng=rng))
        ax_row[2].set_title("Training augmentation")
        for ax in ax_row:
            ax.axis("off")
    fig.savefig(output / "preprocessing_examples.png", dpi=150)
    plt.close(fig)


def prepare_dataset(raw_dir, output_dir, *, seed=SEED, expected_per_class=EXPECTED_PER_CLASS):
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records, excluded, original_counts = collect_records(raw_dir, expected_per_class)
    manifest = split_records(records, seed)
    fields = ["path", "class_name", "label", "patient_id", "c_group", "group_id", "width", "height", "pixel_sha256"]
    write_csv(output_dir / "manifest.csv", manifest, fields + ["split"])
    write_csv(output_dir / "excluded_duplicates.csv", excluded, fields + ["reason"])
    split_stats = {}
    for split in SPLITS:
        rows = [r for r in manifest if r["split"] == split]
        split_stats[split] = {"images": len(rows), "fraction": len(rows)/len(manifest),
                             "groups": len({r["group_id"] for r in rows}),
                             "mapped_patient_ids": len({r["patient_id"] for r in rows}),
                             "class_counts": {name: sum(r["class_name"] == name for r in rows) for name in CLASSES}}
    summary = {"source": SOURCE, "source_sha256": {name: sha256_file(raw_dir / "downloads" / name) for name in ASSETS},
               "original_counts": original_counts, "unique_images": len(manifest),
               "excluded": dict(Counter(r["reason"] for r in excluded)), "label_mapping": CLASSES,
               "seed": seed, "target_ratios": dict(zip(SPLITS, RATIOS)), "splits": split_stats,
               "image_size": IMAGE_SIZE, "pixel_range": [0, 1], "leakage_checks": "passed"}
    make_plots(raw_dir, output_dir, manifest, seed)
    (output_dir / "dataset_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--skip-download", action="store_true", help="Use already downloaded NIH files.")
    args = parser.parse_args()
    if not args.skip_download:
        download_sources(args.raw_dir)
    print(json.dumps(prepare_dataset(args.raw_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
