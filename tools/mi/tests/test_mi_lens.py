"""CPU unit tests for `tools/mi/lens.py` (no GGUF or GPU required)."""
import unittest
from pathlib import Path
import sys
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi.lens import (
    NH, HD, E,
    situ, decode_sel, exec_to_layer_pass, loop_trajectory,
    analyze_probe, build_head_gate_cartridge, build_neuron_ternary_cartridge,
    make_res_probe_gate,
)
from tools.mi.qualia_io import BiasTarget, TernaryOp, TernaryTarget


class _DummyVocab:
    def encode(self, text: str) -> list[int]:
        return [abs(hash(w)) % 2000 for w in text.split()]


class TestLens(unittest.TestCase):
    def test_situ_matches_formula_and_linear_clamp(self):
        g = np.array([-10.0, 0.0, 1.0, 30.0], dtype=np.float32)
        u = np.array([2.0, 3.0, -4.0, 100.0], dtype=np.float32)
        y = situ(g, u, beta=4.0, lbeta=25.0)
        # g=-10 -> sigmoid(-10) ~ 4.5e-5, beta*tanh(-2.5)*sig*up ~ 0
        self.assertAlmostEqual(float(y[0]), 0.0, places=3)
        # g=0 -> 0
        self.assertAlmostEqual(float(y[1]), 0.0, places=6)
        # g=1, u=-4 -> beta*tanh(1/beta)*sigmoid(1) * lbeta*tanh(-4/lbeta)
        exp1 = (4.0 * np.tanh(0.25) / (1.0 + np.exp(-1.0))) * (25.0 * np.tanh(-4.0 / 25.0))
        self.assertAlmostEqual(float(y[2]), exp1, places=5)
        # large g, large u -> saturated near beta * lbeta = 100
        self.assertLess(float(y[3]), 4.0 * 25.0 + 1e-3)
        self.assertGreater(float(y[3]), 99.0)

    def test_exec_to_layer_pass_all_48(self):
        # Prelude 0..5 -> phys 0..5 pass 0
        for ex in range(6):
            self.assertEqual(exec_to_layer_pass(ex), (ex, 0))
        # Loop P0 6..17, P1 18..29, P2 30..41
        self.assertEqual(exec_to_layer_pass(6), (6, 0))
        self.assertEqual(exec_to_layer_pass(17), (17, 0))
        self.assertEqual(exec_to_layer_pass(18), (6, 1))
        self.assertEqual(exec_to_layer_pass(35), (11, 2))
        self.assertEqual(exec_to_layer_pass(41), (17, 2))
        # Coda 42..47 -> phys 18..23 pass 0
        self.assertEqual(exec_to_layer_pass(42), (18, 0))
        self.assertEqual(exec_to_layer_pass(47), (23, 0))

    def test_decode_sel_splits_ids_and_weights(self):
        row = np.array([7, 41, 73, 104, 1, 2, 3, 4, 0.5, 0.25, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01], dtype=np.float32)
        ids, wts = decode_sel(row[None, :])
        self.assertEqual(ids.shape, (1, 8))
        self.assertEqual(wts.shape, (1, 8))
        self.assertEqual(ids[0, 0], 7)
        self.assertAlmostEqual(float(wts[0, 0]), 0.5, places=6)

    def test_loop_trajectory_groups_stages(self):
        aucs = {e: 0.5 + 0.01 * e for e in range(48)}
        traj = loop_trajectory(aucs)
        self.assertEqual(traj["prelude_0_5"]["peak_exec"], 5)
        self.assertEqual(traj["loop_p0_6_17"]["peak_exec"], 17)
        self.assertEqual(traj["loop_p1_18_29"]["peak_exec"], 29)
        self.assertEqual(traj["loop_p2_30_41"]["peak_exec"], 41)
        self.assertEqual(traj["coda_42_47"]["peak_exec"], 47)

    def test_analyze_probe_signal_vs_shuffled(self):
        rng = np.random.default_rng(0)
        N, n_ex, D = 60, 4, 16
        y = np.array([0, 1] * (N // 2), dtype=np.int64)
        X = rng.normal(0, 1.0, size=(N, n_ex, D)).astype(np.float32)
        # Inject clean signal only at exec index 2
        X[:, 2, 0] += (y * 2 - 1) * 3.0
        texts = [f"shared prompt token {i // 2}" for i in range(N)]
        groups = [f"g{(i // 2) % 6}" for i in range(N)]
        res = analyze_probe(X, y, texts, _DummyVocab(), groups=groups, execs=[10, 20, 30, 40], n_shuffles=4, seed=0)
        m = res["metrics"]
        self.assertGreater(m["separation"], 0.95)
        self.assertGreater(m["new_groups"], 0.95)
        self.assertLess(m["shuffled"], 0.72)
        self.assertEqual(res["best_exec"], 30)

    def test_build_head_gate_and_ternary_cartridges_validate(self):
        gate = make_res_probe_gate(39, np.ones(E, dtype=np.float32), theta=1.5, gamma=2.0)
        qf = build_head_gate_cartridge([(39, 21, -60.0), (39, 23, -60.0), (42, 0, -60.0)], gate=gate)
        qf.validate(strict=True)
        # Exec 39 merges two heads into one BiasEdit; exec 42 is a second BiasEdit
        self.assertEqual(len(qf.biases), 2)
        self.assertEqual(qf.biases[0].target, BiasTarget.ATTN_GATE_PRE)
        b39 = np.array(qf.biases[0].data)
        self.assertAlmostEqual(float(b39[21 * HD]), -60.0)
        self.assertAlmostEqual(float(b39[23 * HD]), -60.0)
        self.assertAlmostEqual(float(b39[0]), 0.0)

        qf_t = build_neuron_ternary_cartridge([(19, 14, 189, int(TernaryOp.FLIP))], target=TernaryTarget.MOE_GATE)
        qf_t.validate(strict=True)
        self.assertEqual(qf_t.ternary[0].target, TernaryTarget.MOE_GATE)


if __name__ == "__main__":
    unittest.main()
