import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.segmentation_autoencoder import (
    LATENT_SHAPE, MOBILE_CHECKPOINT_SHA256, build_autoencoder, noisy_batch, segment_cell, verify_mobile_checkpoint,
)


class SegmentationTests(unittest.TestCase):
    def test_verified_phase3_hash(self):
        root = Path(__file__).resolve().parents[1]
        report = json.loads((root / "results/phase3/mobilenetv3_small/training_report.json").read_text())
        self.assertEqual(MOBILE_CHECKPOINT_SHA256, report["checkpoint_sha256"])
        checkpoint = root / "artifacts/phase3/mobile_net_v3_small_checkpoint.keras"
        if checkpoint.is_file():
            self.assertEqual(verify_mobile_checkpoint(checkpoint), checkpoint)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV unavailable")
    def test_largest_component_preserves_dark_internal_region(self):
        image = np.zeros((128, 128, 3), np.float32)
        yy, xx = np.ogrid[:128, :128]
        disk = (yy-64)**2 + (xx-64)**2 <= 35**2
        image[disk] = [.6, .4, .7]
        image[60:68, 60:68] = 0  # Dark cell feature; the filled outer mask must retain this area.
        image[5:7, 5:7] = 1
        segmented, mask, fallback = segment_cell(image)
        self.assertFalse(fallback)
        self.assertEqual(mask[64, 64], 1)
        self.assertEqual(mask[5, 5], 0)
        self.assertEqual(mask[0, 0], 0)
        self.assertTrue(np.allclose(segmented[64, 90], image[64, 90]))
        self.assertEqual(segmented.shape, image.shape)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV unavailable")
    def test_empty_segmentation_fallback(self):
        image = np.zeros((128, 128, 3), np.float32)
        segmented, mask, fallback = segment_cell(image)
        self.assertTrue(fallback)
        self.assertTrue(np.all(mask == 1))
        self.assertTrue(np.array_equal(segmented, image))

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV unavailable")
    def test_rejects_invalid_image(self):
        with self.assertRaises(ValueError):
            segment_cell(np.zeros((128, 128)))
        with self.assertRaises(ValueError):
            segment_cell(np.ones((128, 128, 3))*2)

    def test_rejects_wrong_classifier_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)/"model.keras"
            checkpoint.write_bytes(b"wrong checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_mobile_checkpoint(checkpoint)

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow unavailable locally")
    def test_autoencoder_shape_and_reproducible_validation_noise(self):
        import tensorflow as tf
        model = build_autoencoder()
        clean = tf.ones((2, 128, 128, 3))*.5
        first = noisy_batch(clean, batch_index=2)
        second = noisy_batch(clean, batch_index=2)
        self.assertTrue(np.array_equal(first.numpy(), second.numpy()))
        latent = model.get_layer("encoder")(first)
        self.assertEqual(tuple(latent.shape[1:]), LATENT_SHAPE)
        output = model.get_layer("decoder")(latent)
        self.assertEqual(tuple(output.shape), (2, 128, 128, 3))
        self.assertTrue(np.all((output.numpy() >= 0) & (output.numpy() <= 1)))


if __name__ == "__main__":
    unittest.main()
