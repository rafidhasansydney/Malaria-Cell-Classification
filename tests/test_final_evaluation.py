import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from src.final_evaluation import CHECKPOINTS, DEPLOYMENT_MODEL, metrics_for, patient_group_bootstrap, roc_curve_exact, unpack_verified_bundle


class FinalEvaluationTests(unittest.TestCase):
    def test_auc_exact_with_ties(self):
        _, _, auc = roc_curve_exact([0, 1, 0, 1], [.2, .7, .7, .8])
        self.assertAlmostEqual(auc, .875)
        self.assertAlmostEqual(roc_curve_exact([0, 1], [.5, .5])[2], .5)

    def test_metrics_and_fixed_threshold(self):
        m = metrics_for([0, 0, 1, 1], [.1, .5, .4, .9])
        self.assertEqual([m[k] for k in ('tn', 'fp', 'fn', 'tp')], [1, 1, 1, 1])
        self.assertEqual(m['accuracy'], .5)
        self.assertTrue(np.isfinite(m['binary_crossentropy']))

    def test_bootstrap_perfect_grouped_predictions(self):
        rows = [dict(group_id=g, label=y) for g in ('a', 'b', 'c') for y in (0,1)]
        intervals = patient_group_bootstrap(rows, [.1,.9]*3, n_resamples=50)
        self.assertEqual(intervals['accuracy'], [1.,1.])
        self.assertEqual(intervals['recall'], [1.,1.])

    def test_locked_candidate_and_hashes(self):
        self.assertEqual(DEPLOYMENT_MODEL, 'mobilenetv3_small')
        for key, path in {'basic_cnn':'results/phase2/training_report.json',
                          'mobilenetv3_small':'results/phase3/mobilenetv3_small/training_report.json',
                          'efficientnet_b0':'results/phase3/efficientnet_b0/training_report.json'}.items():
            self.assertEqual(json.loads(Path(path).read_text())['checkpoint_sha256'], CHECKPOINTS[key])

    @unittest.skipUnless(Path('artifacts/phase5/phase5_checkpoints.zip').is_file(), 'Local ignored checkpoint bundle absent')
    def test_bundle_verification(self):
        bundle = Path('artifacts/phase5/phase5_checkpoints.zip')
        with tempfile.TemporaryDirectory() as root:
            paths = unpack_verified_bundle(bundle, root)
            self.assertEqual(set(paths), set(CHECKPOINTS))


if __name__ == '__main__':
    unittest.main()
