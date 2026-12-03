#!/usr/bin/env python3
"""Parity between `tools/mi/weightspace.py` and the archived formulas it distils.

The recipe/attribution rules come from `ref/mechinterp-weightspace`; a drift here changes
which neurons are selected, so each check pins one formula. Archive-tensor tests skip when
the gitignored `*.npz` files are absent.
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import weightspace as W  # noqa: E402

ARCHIVE = Path(os.environ.get("MI_ARTIFACTS", REPO / "ref/mechinterp-weightspace"))
HAVE_ARCHIVE = (ARCHIVE / "personality_vectors.npz").exists()


class UnitParityTest(unittest.TestCase):
    def test_float32_normalization_matches_the_archive(self):
        v = np.random.default_rng(7).normal(size=2304).astype("float32")
        want = v.astype(np.float32) / max(float(np.linalg.norm(v)), 1e-12)
        self.assertEqual(W.unit(v).tobytes(), want.tobytes())


class HeldoutAccuracyTest(unittest.TestCase):
    def test_threshold_is_the_discovery_midpoint(self):
        pos = np.full((4, 1), 10.0, dtype="float32")
        neg = np.zeros((4, 1), dtype="float32")
        ho_pos, ho_neg = np.full((4, 1), 11.5, dtype="float32"), np.full((4, 1), 5.5,
                                                                        dtype="float32")
        d = W.direction_from_pairs(pos, neg, heldout=(ho_pos, ho_neg))
        # discovery midpoint (5) puts the held-out negatives on the positive side: 0.5,
        # not the 1.0 you get by re-centring on the held-out class means
        self.assertAlmostEqual(d.accuracy, 0.5)

    def test_perfect_separation_is_one(self):
        pos = np.full((4, 1), 10.0, dtype="float32")
        neg = np.full((4, 1), 0.0, dtype="float32")
        d = W.direction_from_pairs(pos, neg, heldout=(pos, neg))
        self.assertAlmostEqual(d.accuracy, 1.0)


class RouterWeightTest(unittest.TestCase):
    def _fixture(self):
        rng = np.random.default_rng(3)
        n, e, d_ff, d_model = 4, 3, 5, 2
        w_down = rng.normal(size=(e, d_model, d_ff)).astype("float32")
        pos = rng.normal(size=(n, e, d_ff)).astype("float32") ** 2
        neg = rng.normal(size=(n, e, d_ff)).astype("float32") ** 2
        rw = rng.random((n, e)).astype("float32")
        u = np.array([1.0, 0.0], dtype="float32")
        return pos, neg, w_down, rw, u

    def test_weight_is_applied_before_the_means(self):
        pos, neg, w_down, rw, u = self._fixture()
        got = W.expert_neuron_scores(pos, neg, w_down, u, router_weight=rw)
        want = W.expert_neuron_scores(pos * rw[:, :, None], neg * rw[:, :, None], w_down, u)
        np.testing.assert_allclose(got, want, rtol=0, atol=0)

    def test_unweighted_call_differs(self):
        pos, neg, w_down, rw, u = self._fixture()
        a = W.expert_neuron_scores(pos, neg, w_down, u)
        b = W.expert_neuron_scores(pos, neg, w_down, u, router_weight=rw)
        self.assertFalse(np.allclose(a, b))

    def test_router_weight_shape_is_checked(self):
        pos, neg, w_down, rw, u = self._fixture()
        with self.assertRaises(ValueError):
            W.expert_neuron_scores(pos, neg, w_down, u, router_weight=rw[0])


@unittest.skipUnless(HAVE_ARCHIVE, "needs the archive's gitignored npz tensors")
class ChampionRebuildTest(unittest.TestCase):
    def test_full_sauce_rebuild_is_byte_identical(self):
        champ = (REPO / "ref/champions/inkling-full-sauce.qualia").read_bytes()
        self.assertEqual(W.full_sauce(W.Artifacts()).to_bytes(), champ)

    def test_calibrated_rebuild_is_byte_identical(self):
        art = W.Artifacts()
        try:
            routers = art.routers()
        except FileNotFoundError:
            self.skipTest("needs the 24 router matrices (MI_ROUTERS or the neon cache)")
        champ = (REPO / "ref/champions/inkling-calibrated.qualia").read_bytes()
        self.assertEqual(W.calibrated(art, routers=routers).to_bytes(), champ)

    def test_manifest_hashes_match_the_shipped_files(self):
        import hashlib
        manifest = json.loads((REPO / "ref/champions/MANIFEST.json").read_text())
        for entry in manifest["cartridges"]:
            blob = (REPO / "ref/champions" / entry["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(blob).hexdigest(), entry["sha256"])
            self.assertEqual(len(blob), entry["bytes"])


@unittest.skipUnless(HAVE_ARCHIVE, "needs the archive's gitignored npz tensors")
class CalibratedMetaTest(unittest.TestCase):
    def test_meta_counts_are_the_deduped_records(self):
        q = W.calibrated(W.Artifacts(), rare=False)
        recipe = json.loads(q.meta)["recipe"]["ternary"]
        self.assertEqual(len(q.ternary), 2220)
        self.assertEqual(recipe["cden_flip"] + recipe["refusal_flip"] + recipe["hedge_zero"],
                         len(q.ternary))
        self.assertEqual(recipe["dedup_skipped"], 250 + 500 + 1500 - len(q.ternary))
        self.assertEqual((recipe["cden_flip"], recipe["refusal_flip"], recipe["hedge_zero"]),
                         (250, 497, 1473))


if __name__ == "__main__":
    unittest.main()
