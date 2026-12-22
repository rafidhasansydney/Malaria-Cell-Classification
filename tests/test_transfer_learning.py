import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from src.transfer_learning import (
    MODELS, build_transfer_model, compare_validation_reports, save_combined_history,
    select_best_stage, stage_result, unfreeze_top,
)


class TransferTests(unittest.TestCase):
    def test_stage_selection_uses_loss_not_accuracy(self):
        head = stage_result({"val_loss": [.2, .15], "val_accuracy": [.94, .95]})
        fine = stage_result({"val_loss": [.16, .17], "val_accuracy": [.96, .97]})
        self.assertEqual(head["best_epoch"], 2)
        self.assertEqual(select_best_stage(head, fine), "head")
        better = stage_result({"val_loss": [.14, .12], "val_accuracy": [.95, .96]})
        self.assertEqual(select_best_stage(head, better), "finetune")

    def test_combined_history_has_stage_and_global_epoch(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "history.csv"
            head = {"loss": [.6, .4], "val_loss": [.55, .35], "accuracy": [.7, .8]}
            fine = {"loss": [.3], "val_loss": [.25], "accuracy": [.9]}
            merged = save_combined_history(head, fine, path)
            self.assertEqual(merged.history["loss"], [.6, .4, .3])
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["stage"] for row in rows], ["head", "head", "finetune"])
            self.assertEqual([row["epoch"] for row in rows], ["1", "2", "3"])

    def test_comparison_requires_locked_validation(self):
        path = Path(__file__).resolve().parents[1] / "results/phase2/training_report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp:
            results = compare_validation_reports([report], Path(temp))
            self.assertAlmostEqual(results[0]["accuracy"], 0.9528279181708784)
            self.assertTrue((Path(temp) / "validation_comparison.png").exists())
            with self.assertRaisesRegex(ValueError, "verified validation"):
                compare_validation_reports([dict(report, test_evaluated=True)], Path(temp))

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow unavailable locally")
    def test_tensorflow_model_build_and_freeze_smoke(self):
        # Random weights are used solely to verify architecture, not research performance.
        import tensorflow as tf
        for key in MODELS:
            tf.keras.backend.clear_session()
            model, backbone = build_transfer_model(key, weights=None)
            self.assertFalse(model.get_layer(backbone).trainable)
            self.assertEqual(tuple(model(tf.zeros((1, 128, 128, 3)), training=False).shape), (1, 1))
            self.assertTrue(unfreeze_top(model, backbone)["trainable_weighted_layers"])
            self.assertTrue(all(not l.trainable for l in model.get_layer(backbone).layers
                                if isinstance(l, tf.keras.layers.BatchNormalization)))


if __name__ == "__main__":
    unittest.main()
