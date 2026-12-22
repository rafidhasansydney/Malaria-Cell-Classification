import csv
import io
import json
import random
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.malaria_data import (
    GroupLinks, collect_records, prepare_dataset, preprocess_image, read_patient_mapping,
    split_records, verify_disjoint,
)


def png_bytes(index):
    image = Image.new("RGB", (24 + index % 4, 20), (index, 120, 160))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def fixture(raw):
    """A small artificial dataset, solely for automated software tests."""
    directory = raw / "downloads"
    directory.mkdir(parents=True)
    table = {"Parasitized": [], "Uninfected": []}
    with zipfile.ZipFile(directory / "cell_images.zip", "w") as archive:
        for group in range(1, 13):
            for index, label in enumerate(table):
                name = f"C{group}P{group}thinF_IMG_fixture_cell_{index}.png"
                table[label].append((f"patient_{group}", name))
                archive.writestr(f"cell_images/{label}/{name}", png_bytes(group*2 + index))
        name = "C12P12thinF_IMG_fixture_cell_9.png"
        table["Parasitized"].append(("patient_12_microscope_2", name))
        archive.writestr(f"cell_images/Parasitized/{name}", png_bytes(24))
    for label, pairs in table.items():
        with (directory / f"patientid_cellmapping_{label.lower()}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            for patient, name in pairs:
                writer.writerow([patient, repr([name]), "", ""])


class DataTests(unittest.TestCase):
    def test_transitive_patient_grouping(self):
        links = GroupLinks()
        links.join("cellgroup:C47", "patient:microscope1")
        links.join("cellgroup:C47", "patient:microscope2")
        links.join("cellgroup:C48", "patient:microscope2")
        self.assertEqual(links.find("cellgroup:C47"), links.find("cellgroup:C48"))
        self.assertEqual(links.find("patient:microscope1"), links.find("patient:microscope2"))

    def test_rejects_unexpected_raw_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw"
            fixture(raw)
            with self.assertRaisesRegex(ValueError, "Unexpected dataset counts"):
                collect_records(raw)

    def test_nih_padded_mapping(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test.csv"
            path.write_text("C1thin,['a.png', 'b.png'],,,\n", encoding="utf-8")
            self.assertEqual(read_patient_mapping(path), {"a.png": "c1thin", "b.png": "c1thin"})

    def test_pipeline_fixture(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, results = root / "raw", root / "processed"
            fixture(raw)
            records, excluded, counts = collect_records(raw, expected_per_class=None)
            self.assertEqual(counts, {"Parasitized": 13, "Uninfected": 12})
            self.assertEqual(len(records), 24)
            self.assertEqual(len(excluded), 1)
            self.assertEqual(excluded[0]["reason"], "identical_pixels")
            split = split_records(records)
            self.assertEqual(split, split_records(records))
            verify_disjoint(split)
            sample = raw / records[0]["path"]
            array = preprocess_image(sample)
            self.assertEqual(array.shape, (128, 128, 3))
            self.assertEqual(array.dtype, np.float32)
            self.assertGreaterEqual(float(array.min()), 0)
            self.assertLessEqual(float(array.max()), 1)
            self.assertTrue(np.array_equal(preprocess_image(sample, training=True, rng=random.Random(42)),
                                           preprocess_image(sample, training=True, rng=random.Random(42))))
            report = prepare_dataset(raw, results, expected_per_class=None)
            self.assertEqual(report["unique_images"], 24)
            self.assertEqual(report["leakage_checks"], "passed")
            for split_name in ("train", "validation", "test"):
                self.assertGreater(report["splits"][split_name]["class_counts"]["Parasitized"], 0)
                self.assertGreater(report["splits"][split_name]["class_counts"]["Uninfected"], 0)
            self.assertTrue((results / "dataset_summary.png").exists())
            self.assertTrue((results / "preprocessing_examples.png").exists())
            self.assertEqual(json.loads((results / "dataset_report.json").read_text())["seed"], 42)

    def test_detects_leakage(self):
        common = {"patient_id": "P1", "c_group": "C1", "group_id": "A"}
        rows = [dict(common, path="a", pixel_sha256="x", split="train"),
                dict(common, path="b", pixel_sha256="y", split="test")]
        with self.assertRaisesRegex(ValueError, "leakage"):
            verify_disjoint(rows)


if __name__ == "__main__":
    unittest.main()
