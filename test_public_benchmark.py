import unittest
from public_benchmark import run
class TestBenchmark(unittest.TestCase):
    def test_training(self):
        r=run(2);self.assertEqual(r["train_n"]+r["test_n"],1797);self.assertTrue(0<=r["prediction_agreement"]<=1)
