import unittest
from main import benchmark,model,bytes_of
class TestBench(unittest.TestCase):
    def test_measurements(self):
        r=benchmark(10);self.assertGreater(r['fp32']['median_ms'],0);self.assertGreater(r['int8']['p95_ms'],0);self.assertLess(r['max_abs_output_delta'],.2)
    def test_size(self): self.assertGreater(bytes_of(model()),0)
