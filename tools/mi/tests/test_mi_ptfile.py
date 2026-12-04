#!/usr/bin/env python3
"""`tools.mi.ptfile`: a plain-tensor torch save, read without torch."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import ptfile  # noqa: E402

ARCHIVE = Path(REPO / "ref/mechinterp-weightspace/proprioceptor_weights.pt")


class LeavesTest(unittest.TestCase):
    def test_nested_dict_is_flattened_and_arrays_separated(self):
        import numpy as np
        obj = {"a": np.zeros(2, "float32"), "b": {"c": np.ones((2, 3), "float32")}, "d": 1.5}
        got = ptfile.leaves(obj)
        self.assertEqual(set(got), {"a", "b.c", "d"})
        self.assertEqual(got["b.c"].shape, (2, 3))
        self.assertEqual(set(ptfile.tensors(obj)), {"a", "b.c"})


@unittest.skipUnless(ARCHIVE.exists(), "needs the archive's gitignored .pt")
class ArchiveTest(unittest.TestCase):
    def test_proprioceptor_weights_load(self):
        got = ptfile.leaves(ptfile.load(ARCHIVE))
        self.assertEqual(got["W_prop"].shape, (128, 2304))
        self.assertEqual(got["u_trig"].shape, (2304,))
        self.assertEqual(got["W_prop"].dtype, "float32")
        self.assertAlmostEqual(got["thresh"], 17.681, places=2)
        # the readout targets the first token of each decimal string, all single tokens, scattered ids
        ids = [got[f"exp_tok_ids.{i}"] for i in range(128)]
        self.assertEqual(len(set(ids)), 128)
        self.assertTrue(all(isinstance(i, int) for i in ids))
        self.assertNotEqual(ids[:10], list(range(10)))


if __name__ == "__main__":
    unittest.main()
