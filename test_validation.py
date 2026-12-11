import unittest
from validation import evaluate
class TestValidation(unittest.TestCase):
    def test_batch_sweep(self):
        r=evaluate();self.assertEqual(len(r['runs']),9)
        for trial in r['runs']:
            self.assertGreater(trial['median_speed_ratio'],0)
            self.assertLess(trial['max_abs_output_delta'],.3)
