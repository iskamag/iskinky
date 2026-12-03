#!/usr/bin/env python3
"""`tools.mi.arm` assembles the ladder record and must not invent a delta when a side is missing."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import arm  # noqa: E402


def _rec(name, kl, rows):
    return {"name": name,
            "kls": {"qualia": None, "corpora": {"code": {"base_ours": kl, "ours_base": kl,
                                                         "agree": 16, "agree_n": 16, "positions": 16}}},
            "eval": {"summary": {"capability": {"passed": 6, "n": 7, "failed": []}},
                     "rows": rows}}


class DeltaTest(unittest.TestCase):
    def test_kl_and_psych_deltas(self):
        base = _rec("base", 0.0, [{"prompt": "p", "sample": 0,
                                   "metrics": {"words": 10.0, "think_tokens": 100.0}}])
        a = _rec("arm", 0.002, [{"prompt": "p", "sample": 0,
                                 "metrics": {"words": 12.0, "think_tokens": 60.0}}])
        d = arm._delta(base, a)
        self.assertAlmostEqual(d["kls"]["code"]["d_base_ours"], 0.002)
        self.assertAlmostEqual(d["psych"]["words"]["mean"], 2.0)
        self.assertAlmostEqual(d["psych"]["think_tokens"]["mean"], -40.0)
        self.assertIsNone(d["psych"]["words"]["ci95"])          # n=1 has no interval
        self.assertEqual(d["capability"], (6, 6))

    def test_missing_side_yields_no_delta(self):
        base = _rec("base", 0.0, [])
        a = {"name": "arm", "eval": {"summary": {}, "rows": []}}
        self.assertNotIn("kls", arm._delta(base, a))

    def test_sha_is_none_without_a_cartridge(self):
        self.assertIsNone(arm._sha(None))


if __name__ == "__main__":
    unittest.main()
