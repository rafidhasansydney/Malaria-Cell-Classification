import csv
import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.basic_cnn import (
    EXPECTED_COUNTS, MANIFEST_FIELDS, MANIFEST_SHA256, read_locked_manifest,
    step_learning_rate, validation_statistics,
)
from src.malaria_data import split_records, write_csv

PROJECT = Path(__file__).resolve().parents[1]
PHASE1_ZIP = PROJECT / "results" / "phase1" / "malaria_phase1_results.zip"


class BasicCnnTests(unittest.TestCase):
    def test_actual_manifest_and_reproducible_split(self):
        with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(PHASE1_ZIP) as archive:
            manifest_data = archive.read("manifest.csv")
            self.assertEqual(hashlib.sha256(manifest_data).hexdigest(), MANIFEST_SHA256)
            manifest_path = Path(temp) / "manifest.csv"
            manifest_path.write_bytes(manifest_data)
            rows = read_locked_manifest(manifest_path)
            self.assertEqual(len(rows), 27558)
            self.assertEqual(sum(r["split"] == "train" for r in rows), sum(EXPECTED_COUNTS["train"]))
            records = list(csv.DictReader(io.StringIO(manifest_data.decode("utf-8"))))
            for row in records:
                row["label"] = int(row["label"])
                del row["split"]
            reconstructed = split_records(records)
            rebuilt = Path(temp) / "rebuilt.csv"
            write_csv(rebuilt, reconstructed, MANIFEST_FIELDS)
            self.assertEqual(rebuilt.read_bytes(), manifest_data)

    def test_changed_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "manifest.csv"
            p.write_text("not the verified manifest", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_locked_manifest(p)

    def test_validation_metrics(self):
        result = validation_statistics([0, 0, 1, 1, 1], [.1, .8, .3, .7, .95])
        self.assertEqual((result["tn"], result["fp"], result["fn"], result["tp"]), (1, 1, 1, 2))
        self.assertAlmostEqual(result["accuracy"], 0.6)
        self.assertAlmostEqual(result["precision"], 2/3)
        self.assertAlmostEqual(result["recall"], 2/3)
        self.assertAlmostEqual(result["specificity"], .5)
        self.assertAlmostEqual(result["f1"], 2/3)

    def test_learning_rate_scheduler(self):
        self.assertEqual(step_learning_rate(0, .001), .001)
        self.assertEqual(step_learning_rate(5, .001), .0005)
        self.assertEqual(step_learning_rate(10, .001), .00025)
        self.assertEqual(step_learning_rate(100, .001), .00001)


if __name__ == "__main__":
    unittest.main()
