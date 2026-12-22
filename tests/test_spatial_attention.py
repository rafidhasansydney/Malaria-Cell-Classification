import importlib.util
import tempfile
import unittest
from pathlib import Path
import zipfile
import numpy as np
from src.spatial_attention import FEATURE_SHAPE, MOBILE_HASH, unpack_mobile, build_head, class_gradcam
from src.malaria_data import sha256_file


class SpatialAttentionTests(unittest.TestCase):
    def test_original_checkpoint_bundle(self):
        bundle = Path(__file__).resolve().parents[1] / 'artifacts/research/sparse_denoising_checkpoints.zip'
        if not bundle.exists():
            self.skipTest('Local checkpoint bundle unavailable')
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(sha256_file(unpack_mobile(bundle, temp)), MOBILE_HASH)

    def test_incorrect_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp)/'bad.zip'
            with zipfile.ZipFile(file,'w') as z:
                z.writestr('mobilenetv3_small.keras', b'bad')
                z.writestr('mobilenetv3_small_report.json', '{}')
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                unpack_mobile(file, Path(temp)/'out')

    @unittest.skipUnless(importlib.util.find_spec('tensorflow'), 'TensorFlow unavailable locally')
    def test_identity_gate_and_serialization(self):
        import tensorflow as tf
        rng = np.random.default_rng(42)
        weights = [[rng.normal(0,.02,(576,128)).astype('float32'),np.zeros(128,np.float32)],
                   [rng.normal(0,.02,(128,1)).astype('float32'),np.zeros(1,np.float32)]]
        control = build_head(weights)
        attention = build_head(weights, attention=True)
        samples = rng.normal(size=(3,*FEATURE_SHAPE)).astype('float32')
        np.testing.assert_allclose(control(samples,training=False),attention(samples,training=False),atol=1e-6)
        self.assertEqual(attention.count_params() - control.count_params(), 19)
        gate = tf.keras.Model(attention.inputs, attention.get_layer('spatial_attention_gate').output)
        np.testing.assert_allclose(gate(samples), np.ones((3,4,4,1)), atol=1e-6)
        result=attention.train_on_batch(samples,np.array([[0],[1],[1]],np.float32),return_dict=True)
        self.assertTrue(np.isfinite(result['loss']))
        self.assertEqual(class_gradcam(attention,samples[0],True).shape,(4,4))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.keras'; attention.save(path)
            loaded=tf.keras.models.load_model(path,compile=False)
            np.testing.assert_allclose(loaded(samples,training=False),attention(samples,training=False),atol=1e-6)

if __name__=='__main__':
    unittest.main()
