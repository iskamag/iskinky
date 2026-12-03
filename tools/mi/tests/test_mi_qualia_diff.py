#!/usr/bin/env python3
"""`qualia_io.diff` must keep records that share the engine's merge key.

`BiasEdit.key()` is `(layer, pass_mask, target, flags, gate_id, dim)`, so the two biases a
champion places on one layer/pass (outgoing and anti-slop) share it and differ only in
`scale`/payload. Keying a dict on `key()` dropped one of them.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import qualia_io as Q  # noqa: E402


def _bias(scale: float, data: list[float]) -> Q.BiasEdit:
    return Q.BiasEdit(14, 0x04, Q.BiasTarget.POST_ATTN, 0, Q.NO_GATE, scale, data)


class DuplicateKeyDiffTest(unittest.TestCase):
    def test_same_key_records_are_paired_not_collapsed(self):
        a = Q.QualiaFile(biases=[_bias(3.0, [1.0, 0.0]), _bias(-2.0, [0.0, 1.0])])
        b = Q.QualiaFile(biases=[_bias(-2.0, [0.0, 1.0]), _bias(3.0, [1.0, 0.0])])
        rec = Q.diff(a, b)["biases"]
        self.assertEqual((rec["n_a"], rec["n_b"]), (2, 2))
        self.assertEqual((rec["n_changed"], rec["n_only_a"], rec["n_only_b"]), (0, 0, 0))

    def test_payload_change_at_one_scale_is_reported(self):
        a = Q.QualiaFile(biases=[_bias(3.0, [1.0, 0.0]), _bias(-2.0, [0.0, 1.0])])
        b = Q.QualiaFile(biases=[_bias(3.0, [1.0, 0.0]), _bias(-2.0, [0.0, 0.9])])
        rec = Q.diff(a, b)["biases"]
        self.assertEqual(rec["n_changed"], 1)
        self.assertNotEqual(rec["changed"][0]["a"]["data_sha"], rec["changed"][0]["b"]["data_sha"])
        self.assertEqual(rec["changed"][0]["a"]["scale"], -2.0)

    def test_extra_record_is_reported_once(self):
        a = Q.QualiaFile(biases=[_bias(3.0, [1.0, 0.0])])
        b = Q.QualiaFile(biases=[_bias(3.0, [1.0, 0.0]), _bias(-2.0, [0.0, 1.0])])
        rec = Q.diff(a, b)["biases"]
        self.assertEqual((rec["n_changed"], rec["n_only_a"], rec["n_only_b"]), (0, 0, 1))


if __name__ == "__main__":
    unittest.main()
