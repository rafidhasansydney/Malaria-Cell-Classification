import unittest
import numpy as np
from src.research_analysis import paired_group_delta

class ResearchAnalysisTests(unittest.TestCase):
    def test_identical_pairs(self):
        r=paired_group_delta(['a','a','b','b'],[0,0,0,0],[1,1,1,1],repetitions=100)
        self.assertEqual((r['delta'],r['ci_low'],r['ci_high']),(0,0,0))
    def test_cell_weighted_effect(self):
        r=paired_group_delta(['a','a','b'],[1,1,0],[1,1,1],repetitions=100)
        self.assertAlmostEqual(r['delta'],2/3)
        self.assertEqual(r['groups'],2)
    def test_reproducible_group_resampling(self):
        args=(['a','a','b','c'],[1,0,-1,1],[1,1,1,1])
        self.assertEqual(paired_group_delta(*args),paired_group_delta(*args))

if __name__=='__main__':
    unittest.main()
