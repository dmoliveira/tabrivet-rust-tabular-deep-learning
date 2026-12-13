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
from verify import verify_memory, verify_processes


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

    def test_detects_a_missing_trial_even_if_both_models_are_absent(self):
        models = ["TabRivet", "XGBoost"]
        meta = {
            "workers_sha256": dict.fromkeys(models), "trials": 1, "batches": [[1, 1000]],
            "pairs": [{"task": "binary", "seed": 7, "classes": 2, "TabRivet": 1, "XGBoost": 1}],
            "split": "validation", "warmup": 50,
        }
        rows = [{**record(m, 7, 100), "selected_round_or_epoch": 1, "max_abs_error": 0,
                 "wall_ns": 100000} for m in models]
        self.assertEqual(len(verify_processes(meta, rows)), 2)
        with self.assertRaises(ValueError):
            verify_processes({**meta, "trials": 2}, rows)
        with self.assertRaises(ValueError):
            verify_processes(meta, [{**rows[0], "p50_us": 1e6}, rows[1]])

    def test_regression_tolerance_and_nonfinite(self):
        expected = np.array([[123.4]])
        check_predictions([123.4001], expected, 0)
        with self.assertRaises(AssertionError):
            check_predictions([123.41], expected, 0)
        for bad in ([np.inf], [np.nan], []):
            with self.assertRaises(ValueError):
                check_predictions(bad, expected, 0)

    def test_capped_inference_requires_the_timed_pair_and_no_oom(self):
        hashes = {"input.f32": "data", "best.safetensors": "net", "trees.ubj": "trees"}
        meta = {"pairs": [{"task": "regression", "seed": 7, "sha256": hashes}],
                "xgboost": "3", "warmup": 50}
        memory = {"split": "validation", "xgboost": "3", "cpus": 1, "swap_bytes": 0,
                  "memory_limit_bytes": 64 * 2**20, "batch": 512, "calls": 2000, "warmup": 50}
        rows = [{"seed": 7, "model": model, "model_sha256": digest, "input_sha256": "data",
                 "peak_cgroup_bytes": 50000, "max_abs_error": 0,
                 "memory_events": {"oom": 0, "oom_kill": 0}}
                for model, digest in [("Standalone", "net"), ("XGBoost", "trees")]]
        verify_memory(meta, {**memory, "results": rows})
        for update in ({"model_sha256": "old"}, {"input_sha256": "wrong"},
                       {"memory_events": {"oom": 1, "oom_kill": 0}}, {"peak_cgroup_bytes": 2**27}):
            with self.assertRaises(ValueError):
                verify_memory(meta, {**memory, "results": [rows[0], {**rows[1], **update}]})
        with self.assertRaises(ValueError):
            verify_memory(meta, {**memory, "results": rows[:1]})


if __name__ == "__main__":
    unittest.main()
