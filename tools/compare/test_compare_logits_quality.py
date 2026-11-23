#!/usr/bin/env python3
"""Tests for compare_logits_quality.py."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_logits_quality as quality


class CompareLogitsQualityTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def dump(self, name, rows):
        path = self.root / name
        np.asarray(rows, dtype="<f4").tofile(path)
        return path

    def test_identical_dumps(self):
        rows = np.random.default_rng(7).normal(size=(6, 11))
        reference = quality.read_dump(self.dump("reference.f32", rows), 11)
        candidate = quality.read_dump(self.dump("candidate.f32", rows.copy()), 11)
        metrics = quality.measure(reference, candidate, block_rows=2)
        self.assertEqual(metrics.rows, 6)
        self.assertEqual(metrics.mean_kl, 0.0)
        self.assertEqual(metrics.max_kl, 0.0)
        self.assertEqual(metrics.top1_agreement, 1.0)
        self.assertEqual(metrics.top5_overlap, 5.0)
        self.assertEqual(metrics.max_relative_l2, 0.0)

    def test_changed_top_token(self):
        rows = np.random.default_rng(11).normal(size=(4, 7))
        candidate = rows.copy()
        row = 1
        top = int(rows[row].argmax())
        other = int(np.argsort(rows[row])[-2])
        candidate[row, top] = rows[row].min() - 1.0
        candidate[row, other] = rows[row].max() + 1.0
        reference = quality.read_dump(self.dump("reference.f32", rows), 7)
        changed = quality.read_dump(self.dump("candidate.f32", candidate), 7)
        metrics = quality.measure(reference, changed)
        self.assertEqual(metrics.top1_agreement, 0.75)
        self.assertAlmostEqual(metrics.top5_overlap, 4.75)

    def test_known_kl(self):
        # Row 0 is uniform in the reference. The candidate raises one logit by
        # ln(3), so KL = (1/8) ln((1/8)/(3/10)) + (7/8) ln((1/8)/(1/10)).
        # Row 1 is identical.
        reference_rows = np.zeros((2, 8), dtype="<f4")
        reference_rows[1] = np.arange(1, 9)
        candidate_rows = reference_rows.copy()
        candidate_rows[0, 0] = np.log(3.0)
        reference = quality.read_dump(self.dump("reference.f32", reference_rows), 8)
        candidate = quality.read_dump(self.dump("candidate.f32", candidate_rows), 8)
        metrics = quality.measure(reference, candidate)
        self.assertAlmostEqual(metrics.max_kl, 0.08581701523069607, places=7)
        self.assertAlmostEqual(metrics.mean_kl, 0.042908507615348035, places=7)

    def test_size_mismatch(self):
        path = self.root / "bad.f32"
        path.write_bytes(b"\0" * (11 * 4 + 1))
        with self.assertRaisesRegex(ValueError, "whole number of 11-value FP32 rows"):
            quality.read_dump(path, 11)

    def test_row_count_mismatch(self):
        reference = quality.read_dump(self.dump("reference.f32", np.zeros((2, 5))), 5)
        candidate = quality.read_dump(self.dump("candidate.f32", np.zeros((3, 5))), 5)
        with self.assertRaisesRegex(ValueError, "row counts differ: 2 != 3"):
            quality.measure(reference, candidate)

    def test_row_range_and_json(self):
        rows = np.random.default_rng(13).normal(size=(5, 6))
        candidate = rows.copy()
        candidate[0] += 1.0
        candidate[4] += 1.0
        reference = quality.read_dump(self.dump("reference.f32", rows), 6)
        changed = quality.read_dump(self.dump("candidate.f32", candidate), 6)
        start, end = quality.parse_rows("1:4", len(reference))
        metrics = quality.measure(reference, changed, start, end, block_rows=2)
        self.assertEqual(metrics.rows, 3)
        self.assertEqual(metrics.max_kl, 0.0)
        self.assertEqual(metrics.top1_agreement, 1.0)
        self.assertEqual(metrics.top5_overlap, 5.0)

        path = self.root / "metrics.json"
        quality.write_json(path, metrics)
        data = json.loads(path.read_text())
        self.assertEqual(data["rows"], 3)
        self.assertEqual(data["start_row"], 1)
        self.assertEqual(data["end_row"], 4)
        self.assertEqual(data["top1_agreement_percent"], 100.0)
        self.assertEqual(data["mean_top5_overlap"], 5.0)


if __name__ == "__main__":
    unittest.main()
