#!/usr/bin/env python3
"""`tools.mi.kls` parses `inkling kld` output and never invents a number.

The parser is the only place where the measured contract meets the engine's stdout, and a silent
regex miss would report `None` as a result. CPU-only fixtures, no model.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import kls  # noqa: E402

COMPARE = """
[inkling] loaded Inkling-2-Mini-AD-IQ4_XS.gguf (14.0 GiB mapped, 75.6 MiB params) in 2.63s
[inkling] --loop-cd 0.35 against pass 0
kld [kld] comparing against /w/erisinky/target/mi/kld/code-abc-n98304-special.kld
kld over 16 positions x 201024 vocab entries (chunk 512):
  KLD(ref || ours) = 0.001963
  KLD(ours || ref) = 0.001920
  worst position 3: KLD 0.004812; argmax agreement 14/16
"""
DUMP = """
kld [kld] writing 16 positions x 201024 logits to /tmp/x.kld
kld dump: 16 positions written
"""


class ParseTest(unittest.TestCase):
    def test_comparison_run(self):
        r = kls.parse_kld(COMPARE)
        self.assertEqual(r["positions"], 16)
        self.assertEqual(r["base_ours"], 0.001963)
        self.assertEqual(r["ours_base"], 0.001920)
        self.assertEqual((r["agree"], r["agree_n"]), (14, 16))
        self.assertEqual((r["worst_at"], r["worst"]), (3, 0.004812))
        self.assertNotIn("dumped", r)

    def test_dump_run_has_no_kl(self):
        r = kls.parse_kld(DUMP)
        self.assertTrue(r["dumped"])
        self.assertEqual(r["dumped_positions"], 16)
        self.assertIsNone(r.get("base_ours"))

    def test_missing_numbers_stay_none(self):
        r = kls.parse_kld("something else entirely\n")
        self.assertNotIn("base_ours", r)
        self.assertNotIn("positions", r)


class CompareTest(unittest.TestCase):
    def test_delta_is_arm_minus_base(self):
        b = {"qualia": None, "corpora": {"code": {"base_ours": 0.0, "ours_base": 0.0,
                                                  "agree": 16, "agree_n": 16, "positions": 16}}}
        a = {"qualia": "x.q2", "corpora": {"code": {"base_ours": 0.002, "ours_base": 0.001,
                                                    "agree": 14, "agree_n": 16, "positions": 16}}}
        r = kls.compare(b, a)
        self.assertAlmostEqual(r["corpora"]["code"]["d_base_ours"], 0.002)
        self.assertEqual(r["corpora"]["code"]["d_agree"], -2)

    def test_absent_corpus_is_skipped(self):
        b = {"corpora": {"code": {"base_ours": 0.0}}}
        a = {"corpora": {"general": {"base_ours": 0.1}}}
        self.assertEqual(kls.compare(b, a)["corpora"], {})


class PathTest(unittest.TestCase):
    def test_repo_relative_path_maps_into_the_container(self):
        # under this checkout's own name, so a worktree never resolves into the main checkout
        self.assertEqual(kls.container_path("ref/mi/corpus/code_kl.txt"),
                         f"/w/{REPO.name}/ref/mi/corpus/code_kl.txt")
        self.assertEqual(kls.container_path("/models/x.gguf"), "/models/x.gguf")

    def test_corpus_registry_points_at_tracked_files(self):
        for name, (rel, special) in kls.CORPORA.items():
            self.assertTrue((REPO / rel).is_file(), f"{name}: {rel} missing")
            self.assertIsInstance(special, bool)


if __name__ == "__main__":
    unittest.main()
