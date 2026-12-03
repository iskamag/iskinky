#!/usr/bin/env python3
"""`tools.mi.influence`: reply-row selection and the per-execution profile, on synthetic captures."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import influence as I  # noqa: E402
from tools.mi.probe_io import write_probe_dir  # noqa: E402

MODEL_TOK, CONTENT_TOK = 200001, 200004


def _dump(root, arr, tokens, samples):
    return write_probe_dir(root, model="synthetic", tokens=tokens,
                           taps={"res_post_ffn": arr}, execs=[0, 1, 2, 47], samples=samples)


class ReplyMaskTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_rows_after_the_last_model_content_marker_of_each_sample(self):
        toks = [1, 2, MODEL_TOK, CONTENT_TOK, 5, 6, MODEL_TOK, CONTENT_TOK, 9, 10]
        samples = [(0, 6), (6, 4)]
        d = _dump(self.dir / "mask", np.zeros((10, 4, 3), "float32"), toks, samples)
        m = I.reply_mask(d, MODEL_TOK, CONTENT_TOK)
        self.assertEqual(m.tolist(), [False, False, False, False, True, True, False, False, True, True])

    def test_sample_without_a_reply_keeps_all_rows(self):
        toks = [1, 2, 3]
        d = _dump(self.dir / "mask2", np.zeros((3, 4, 3), "float32"), toks, [(0, 3)])
        self.assertEqual(I.reply_mask(d, MODEL_TOK, CONTENT_TOK).tolist(), [True, True, True])


class ProfileTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_rel_cos_and_projections(self):
        # base: rows are e1 and -e1 at exec 0; arm adds +2 along e2 to every row
        base = np.zeros((2, 4, 3), "float32")
        base[:, 0, :] = [[1, 0, 0], [-1, 0, 0]]
        arm = base.copy()
        arm[:, 0, :] += [0, 2, 0]
        dirs = np.zeros((48, 3))
        dirs[0] = [0, 1, 0]
        toks = [1, 2]
        b = _dump(self.dir / "b", base, toks, [(0, 2)])
        a = _dump(self.dir / "a", arm, toks, [(0, 2)])
        prof = I.profile(b, a, dirs)
        self.assertAlmostEqual(prof[0]["rel"], 2.0)          # rms(delta)=2, rms(base)=1
        self.assertAlmostEqual(prof[0]["cos"], 1.0)          # the mean change is +dirs[0]
        self.assertAlmostEqual(prof[0]["proj_arm"] - prof[0]["proj_base"], 2.0)
        self.assertEqual(prof[0]["n_rows"], 2)
        self.assertEqual(prof[1]["rel"], 0.0)
        self.assertEqual(prof[1]["cos"], 0.0)              # no change, no direction

    def test_mismatched_captures_are_rejected(self):
        b = _dump(self.dir / "b2", np.zeros((2, 4, 3), "float32"), [1, 2], [(0, 2)])
        a = _dump(self.dir / "a2", np.zeros((3, 4, 3), "float32"), [1, 2, 3], [(0, 3)])
        with self.assertRaises(ValueError):
            I.profile(b, a, np.zeros((48, 3)))

    def test_region_summary(self):
        prof = {e: {"rel": 0.1, "proj_base": 1.0, "proj_arm": 0.5} for e in range(48)}
        s = I.region_summary(prof)
        self.assertEqual(set(s), {"prelude", "loop0", "loop1", "loop2", "coda"})
        self.assertAlmostEqual(s["coda"]["proj_arm"], 0.5)
        self.assertAlmostEqual(s["prelude"]["rel_max"], 0.1)


class LoadDirectionsTest(unittest.TestCase):
    def test_npz_key(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "dirs.npz"
            np.savez(p, u=np.arange(48 * 3).reshape(48, 3))
            self.assertEqual(I.load_directions(f"{p}:u").shape, (48, 3))


if __name__ == "__main__":
    unittest.main()
