import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from src.sparse_denoising import (CHECKPOINT_HASHES, LATENT_SHAPE, SPARSITY_WEIGHT,
                                  latent_statistics, unpack_checkpoints, build_sparse_autoencoder, load_sparse)
from src.malaria_data import sha256_file


class SparseDenoisingTests(unittest.TestCase):
    def test_latent_statistics(self):
        z = np.zeros((2, *LATENT_SHAPE), np.float32)
        z[0, :8] = .0005
        z[1, :8] = 2.
        stats = latent_statistics(z)
        np.testing.assert_allclose(stats['mean_absolute_activation'], [.00025, 1.])
        np.testing.assert_allclose(stats['exact_zero_fraction'], [.5, .5])
        np.testing.assert_allclose(stats['near_zero_fraction'], [1., .5])
        with self.assertRaises(ValueError):
            latent_statistics(np.zeros((2, 5)))

    def test_original_bundle(self):
        archive = Path(__file__).resolve().parents[1] / 'artifacts/research/sparse_denoising_checkpoints.zip'
        if not archive.exists():
            self.skipTest('Local ignored checkpoint archive not present')
        with tempfile.TemporaryDirectory() as tmp:
            paths = unpack_checkpoints(archive, tmp)
            self.assertEqual({k: sha256_file(v) for k, v in paths.items()}, CHECKPOINT_HASHES)

    def test_wrong_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'bad.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('mobilenetv3_small.keras', b'invalid')
            with self.assertRaisesRegex(ValueError, 'Incorrect original checkpoint'):
                unpack_checkpoints(archive, Path(tmp)/'out')

    @unittest.skipUnless(importlib.util.find_spec('tensorflow'), 'TensorFlow unavailable locally')
    def test_model_loss_shape_and_serialization(self):
        import tensorflow as tf
        model = build_sparse_autoencoder()
        x = tf.random.uniform((2, 128, 128, 3), seed=42)
        z = model.get_layer('encoder')(x)
        y = model(x, training=False)
        self.assertEqual(tuple(z.shape[1:]), LATENT_SHAPE)
        self.assertEqual(tuple(y.shape), (2, 128, 128, 3))
        self.assertAlmostEqual(float(sum(model.losses)), float(SPARSITY_WEIGHT*tf.reduce_mean(tf.abs(z))), places=6)
        self.assertEqual(model.count_params(), 37891)
        result = model.train_on_batch(x, x, return_dict=True)
        self.assertTrue(np.isfinite(result['loss']))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'sparse.keras'
            model.save(path)
            restored = load_sparse(path)
            np.testing.assert_allclose(model(x).numpy(), restored(x).numpy(), atol=1e-6)


if __name__ == '__main__':
    unittest.main()
