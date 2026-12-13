# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5"]
# ///
"""Checks for the paired comparison, independent of native builds and datasets."""
import argparse
import unittest

import numpy as np
from latency_stats import aggregate, summarize
from paired_latency import check_predictions, configuration
from report import quality_table


def record(name, seed, duration):
    return {
        "task": "binary", "seed": seed, "trial": 1, "batch": 1, "model": name,
        "calls": 1000, "warmup": 50, "load_us": 2, "first_us": 2, "model_bytes": 1024,
        "peak_rss_bytes": None, **summarize([duration] * 1000, 1000 * duration, 1),
    }


class Measurements(unittest.TestCase):
    def test_nearest_rank_and_loop_throughput(self):
        samples = list(range(10000, 0, -1))
        r = summarize(samples, 100_000_000, 32)
        self.assertEqual([r[k] for k in ("p50_us", "p90_us", "p95_us", "p99_us", "p999_us")],
                         [5, 9, 9.5, 9.9, 9.99])
        self.assertEqual(r["calls_per_second"], 100_000)
        self.assertEqual(r["rows_per_second"], 3_200_000)
        odd = summarize([2, 1, 99], 200, 1)
        self.assertEqual(odd["p50_us"], 0.002)
        self.assertIsNone(odd["p999_us"])

    def test_invalid_intervals(self):
        for samples in ([], [-10, 50], [100, 201], [float("nan")]):
            with self.assertRaises(ValueError):
                summarize(samples, 300, 1)

    def test_batch_limits(self):
        self.assertEqual(configuration("512x2000"), (512, 2000))
        for value in ("512", "0x1000", "1x999", "1025x5000", "2x1000x3"):
            with self.assertRaises(argparse.ArgumentTypeError):
                configuration(value)

    def test_matching_trials_and_seeds(self):
        names = ["TabRivet", "XGBoost"]
        rows = [record(name, seed, duration) for name in names
                for seed, duration in [(1, 100), (2, 200), (3, 10000)]]
        results = aggregate(rows, names)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["p99_us"], 0.2)
        self.assertEqual(results[0]["max_p99_us"], 10)
        self.assertIsNone(results[0]["peak_rss_bytes"])
        for invalid in (rows[:-1], [*rows, rows[0]], [{**rows[0], "trial": 2}, *rows[1:]]):
            with self.assertRaises(ValueError):
                aggregate(invalid, names)
        with self.assertRaises(ValueError):
            aggregate(rows[:3], ["TabRivet"])

    def test_same_labels_and_scores(self):
        expected = np.array([[0.4, 0.6], [0.9, 0.1]])
        output = [1, 0.4, 0.6, 0, 0.9, 0.1]
        self.assertEqual(check_predictions(output, expected, 2), 0)
        for pos in [0, 2]:
            changed = output.copy()
            changed[pos] += 0.01
            with self.assertRaises(AssertionError):
                check_predictions(changed, expected, 2)

    def test_quality_is_median_over_seeds(self):
        pairs = [
            {"task": "binary", "quality": {
                "TabRivet": {"log_loss": value}, "XGBoost": {"log_loss": value + 1}
            }} for value in (0.8, 0.1, 0.3)
        ]
        self.assertIn("data-label='TabRivet'>0.3000", quality_table(pairs))
        self.assertIn("data-label='XGBoost'>1.3000", quality_table(pairs))

    def test_regression_tolerance_and_nonfinite(self):
        expected = np.array([[123.4]])
        check_predictions([123.4001], expected, 0)
        with self.assertRaises(AssertionError):
            check_predictions([123.41], expected, 0)
        for bad in ([np.inf], [np.nan], []):
            with self.assertRaises(ValueError):
                check_predictions(bad, expected, 0)


if __name__ == "__main__":
    unittest.main()
