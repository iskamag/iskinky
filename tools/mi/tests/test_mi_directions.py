#!/usr/bin/env python3
"""`tools.mi.directions`: the axis math must survive nuisance variance and degenerate units.

Synthetic captures only (`write_probe_dir` + numpy): no model, no GPU, no router GEMM.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import directions as D  # noqa: E402
from tools.mi.probe_io import write_probe_dir  # noqa: E402

E = 8
EXECS = [0, 1]


def _capture(root: Path, samples: list[np.ndarray]) -> None:
    """samples: list of [rows, E]; every execution gets the same rows."""
    flat = np.concatenate([s[:, None, :] for s in samples], axis=0)     # [rows_total, 1, E]
    arr = np.repeat(flat, len(EXECS), axis=1)
    write_probe_dir(root, model="m", tokens=list(range(arr.shape[0])), taps={"res_post_ffn": arr},
                    execs=EXECS, samples=[[i * s.shape[0], s.shape[0]] for i, s in enumerate(samples)],
                    mode="prefill")


class AxisTest(unittest.TestCase):
    def test_dom_is_mean_difference_and_heldout_cos_is_one_when_clean(self):
        rng = np.random.default_rng(0)
        pos = [np.full((3, E), 0.0) + rng.normal(0, 0.01, (3, E)) + np.eye(E)[0] for _ in range(4)]
        neg = [rng.normal(0, 0.01, (3, E)) for _ in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            p, n = Path(tmp) / "pos", Path(tmp) / "neg"
            _capture(p, pos)
            _capture(n, neg)
            meta, bank = D.mine(p, n, heldout=2, ccs_k=0, rare=False)
        np.testing.assert_allclose(bank[0, :4], [1, 0, 0, 0], atol=0.05)
        self.assertGreater(meta["heldout_cos_mean"], 0.9)
        self.assertEqual(bank.shape[0], 48)              # executions are addressed by index

    def test_ccs_removes_a_dominant_shared_axis_and_keeps_the_class_axis(self):
        rng = np.random.default_rng(1)
        noise = lambda n: rng.normal(0, 0.05, (n, E))     # noqa: E731
        def sample(sign):
            x = np.zeros((3, E))
            x[:, 0] = sign * 1.0                         # class axis
            x[:, 1] = rng.normal(0, 10.0, 3)             # shared variance, 10x larger
            return x + noise(3)
        pos = [sample(+1) for _ in range(4)]
        neg = [sample(-1) for _ in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            p, n = Path(tmp) / "pos", Path(tmp) / "neg"
            _capture(p, pos)
            _capture(n, neg)
            raw, _ = D.mine(p, n, heldout=0, ccs_k=0, rare=False)
            ccs, bank = D.mine(p, n, heldout=0, ccs_k=1, rare=False)
        np.testing.assert_allclose(bank[0, :2], [1, 0], atol=0.1)
        self.assertGreater(ccs["per_exec"][0]["cos_ccs_raw"], 0.9)
        # without CCS the dominant nuisance axis leaks into the unit direction
        self.assertLess(abs(raw["per_exec"][0]["cos_ccs_raw"]), 1.0)

    def test_heldout_split_is_the_tail_and_rejects_a_full_holdout(self):
        self.assertEqual(D.split(5, 2), ([0, 1, 2], [3, 4]))
        with self.assertRaises(ValueError):
            D.split(3, 3)
        with self.assertRaises(ValueError):
            D.split(3, -1)

    def test_mismatched_exec_lists_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, n = Path(tmp) / "pos", Path(tmp) / "neg"
            z = np.zeros((2, E))
            write_probe_dir(p, model="m", tokens=[0, 1], taps={"res_post_ffn": z[:, None, :]}, execs=[0])
            write_probe_dir(n, model="m", tokens=[0, 1], taps={"res_post_ffn": z[:, None, :]}, execs=[1])
            with self.assertRaises(ValueError):
                D.mine(p, n)

    def test_unit_rows_leaves_degenerate_rows_zero(self):
        out = D.unit_rows(np.array([[3.0, 4.0], [0.0, 0.0]], dtype="f4"))
        np.testing.assert_allclose(out[0], [0.6, 0.8], rtol=1e-6)
        self.assertEqual(float(np.linalg.norm(out[1])), 0.0)


if __name__ == "__main__":
    unittest.main()
