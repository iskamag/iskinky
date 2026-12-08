import unittest

from tools.mi.kv_pareto import (
    enumerate_candidates,
    estimate_kld,
    pareto_frontier,
    select_best,
)


class TestKvPareto(unittest.TestCase):
    def test_shipped_frontier_and_selection(self):
        cands = enumerate_candidates(ctx=16384, batch=4, include_atlas=False)
        self.assertTrue(cands)
        self.assertTrue(all(c.shipped for c in cands))
        # Tight KLD budget (<=0.010) picks shipped PF-KIVI64 per_loop (beats kv4 on VRAM at KLD=0.0094)
        tight = select_best(cands, target_kld=0.010, objective="vram")
        self.assertIsNotNone(tight)
        self.assertEqual(tight.kv_mode, "kivi64")
        self.assertEqual(tight.loop_kv, "per_loop")
        # 0.025 KLD budget unlocks l02f (30+8) for lower VRAM than per_loop
        mid = select_best(cands, target_kld=0.025, objective="vram")
        self.assertIsNotNone(mid)
        self.assertLess(mid.total_vram_mib, tight.total_vram_mib)
        self.assertLessEqual(mid.est_kld, 0.025)
        # 0.050 KLD budget unlocks no_swa / l02r for even lower VRAM
        lo = select_best(cands, target_kld=0.050, objective="vram")
        self.assertIsNotNone(lo)
        self.assertLessEqual(lo.total_vram_mib, mid.total_vram_mib)

    def test_atlas_modes_strictly_expand_vram_frontier(self):
        shipped = enumerate_candidates(ctx=16384, batch=4, include_atlas=False, allow_dspark=False)
        atlas = enumerate_candidates(ctx=16384, batch=4, include_atlas=True, allow_dspark=False)
        self.assertFalse(any(c.kv_mode in ("kv4", "all48_kv4") for c in shipped))
        self.assertTrue(any(c.kv_mode == "kivi64" for c in shipped))
        self.assertTrue(any(c.kv_mode == "kivi72" for c in shipped))
        min_kv8 = min(c.total_vram_mib for c in shipped if c.kv_mode == "kv8" and c.est_kld <= 0.05)
        min_ship = min(c.total_vram_mib for c in shipped if c.est_kld <= 0.05)
        min_atlas = min(c.total_vram_mib for c in atlas if c.est_kld <= 0.05)
        self.assertLess(min_ship, min_kv8)
        self.assertLess(min_atlas, min_ship * 0.95)

    def test_pareto_frontier_has_no_dominated_points(self):
        cands = enumerate_candidates(ctx=16384, batch=2, include_atlas=False)
        front = pareto_frontier(cands)
        self.assertTrue(front)
        for a in front:
            for b in front:
                if a is b:
                    continue
                self.assertFalse(
                    b.est_kld <= a.est_kld
                    and b.total_vram_mib <= a.total_vram_mib
                    and b.decode_score >= a.decode_score
                    and b.prefill_score >= a.prefill_score
                    and (
                        b.est_kld < a.est_kld
                        or b.total_vram_mib < a.total_vram_mib
                        or b.decode_score > a.decode_score
                        or b.prefill_score > a.prefill_score
                    )
                )

    def test_l02f_beats_uniform_l02_on_kld(self):
        self.assertLess(
            estimate_kld("kv4", "l02f", "w1024", 0, False),
            estimate_kld("kv4", "l02", "w1024", 0, False),
        )

    def test_joint_subadditivity_table_loaded(self):
        # Measured joint l02f|w128|all48_kv4 (0.0252) is strongly sub-additive vs marginal sum (>0.05)
        k_joint = estimate_kld("all48_kv4", "l02f", "w128", 0, False)
        self.assertLess(k_joint, 0.030)
        self.assertGreater(k_joint, 0.015)


if __name__ == "__main__":
    unittest.main()
