#!/usr/bin/env python3
"""`tools.mi.circuit_probe`: the numpy pieces of the CircuitLens adaptation.

No torch here: the Colab-only capture code is exercised on the VM, these tests pin the
attribution math and the mapping it relies on.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import circuit_probe as C  # noqa: E402


class ExecMapTest(unittest.TestCase):
    def test_exec_order_matches_the_engine(self):
        self.assertEqual([C.phys_pass_to_exec(l, 0) for l in range(6)], list(range(6)))
        self.assertEqual(C.phys_pass_to_exec(6, 0), 6)
        self.assertEqual(C.phys_pass_to_exec(17, 0), 17)
        self.assertEqual(C.phys_pass_to_exec(6, 1), 18)
        self.assertEqual(C.phys_pass_to_exec(17, 2), 41)
        self.assertEqual(C.phys_pass_to_exec(18, 0), 42)
        self.assertEqual(C.phys_pass_to_exec(23, 0), 47)
        self.assertEqual([C.EXEC_MAP[e][:2] for e in (17, 29, 41)],
                         [(17, 0), (17, 1), (17, 2)])


class UnitRowsTest(unittest.TestCase):
    def test_rows_are_normalized_independently(self):
        m = np.array([[3.0, 4.0], [0.0, 0.0], [-2.0, 0.0]], "float32")
        u = C.unit_rows(m)
        np.testing.assert_allclose(np.linalg.norm(u, axis=1)[:1], [1.0], atol=1e-6)
        np.testing.assert_allclose(u[2], [-1.0, 0.0], atol=1e-6)
        self.assertTrue(np.all(np.isfinite(u[1])))   # a zero row must not produce NaN


class AttributionTest(unittest.TestCase):
    def test_neuron_write_is_signed_by_the_down_column_and_the_direction(self):
        rng = np.random.default_rng(0)
        w_down = rng.normal(0, 1, (2, 3, 4)).astype("float32")   # [E, d_model, d_ff]
        mean = np.ones((2, 4), "float32")
        u = np.array([1.0, 0.0, 0.0], "float32")
        s = C.neuron_write_scores(mean, w_down, u)
        np.testing.assert_allclose(s, w_down[:, 0, :])
        # flipping the direction flips every write
        np.testing.assert_allclose(C.neuron_write_scores(mean, w_down, -u), -s)
        # a zero activation writes nothing, whatever the weights
        np.testing.assert_allclose(C.neuron_write_scores(np.zeros_like(mean), w_down, u), 0.0)

    def test_projection_is_a_plain_dot_per_row(self):
        h = np.arange(12, dtype="float32").reshape(3, 4)
        d = np.eye(4, dtype="float32")[[0, 2]]
        np.testing.assert_allclose(C.projections(h, d), h[:, [0, 2]])

    def test_topk_is_by_magnitude_and_keeps_negative_writers(self):
        s = np.array([1.0, -5.0, 3.0, -0.5])
        self.assertEqual(set(C.topk_sets(s, 2).tolist()), {1, 2})

    def test_jaccard(self):
        self.assertEqual(C.jaccard([1, 2, 3], [2, 3, 4]), 0.5)
        self.assertEqual(C.jaccard([], []), 0.0)


class TokenClassTest(unittest.TestCase):
    def test_classes(self):
        self.assertEqual(C.token_class("42"), "symbol")
        self.assertEqual(C.token_class(" ="), "symbol")
        self.assertEqual(C.token_class(" Let"), "monitor")
        self.assertEqual(C.token_class(" carefully"), "monitor")
        self.assertEqual(C.token_class(" garden"), "prose")
        self.assertEqual(C.token_class(" "), "space")

    def test_class_means_skips_absent_labels(self):
        m = C.class_means(np.array([1.0, 3.0, 8.0]), ["a", "a", "b"])
        self.assertEqual(m, {"a": 2.0, "b": 8.0})


if __name__ == "__main__":
    unittest.main()
