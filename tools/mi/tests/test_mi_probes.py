#!/usr/bin/env python3
"""`tools.mi.probes`: fitting must skip surfaces that cannot carry the condition, and the emitted
gate must round-trip through the QUALIA02 codec.

Synthetic captures only; the real fits run against `inkling probe` output.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import probes as PR  # noqa: E402
from tools.mi import weightspace as W  # noqa: E402
from tools.mi.probe_io import ProbeDump, write_probe_dir  # noqa: E402
from tools.mi.qualia_io import GateKind, ProbeParams, QualiaFile, RouteSoftParams  # noqa: E402


def _cap(root: Path, arr: np.ndarray, execs=(0, 1), samples=None) -> None:
    n = arr.shape[0]
    write_probe_dir(root, model="m", tokens=list(range(n)),
                    taps={"res_post_ffn": arr}, execs=list(execs),
                    samples=samples or [[i, 2] for i in range(0, n, 2)])


class FitTest(unittest.TestCase):
    def test_separable_surface_fits_and_a_constant_one_is_skipped(self):
        rng = np.random.default_rng(0)
        dim = 6
        pos = np.zeros((6, 2, dim), dtype="f4")
        neg = np.zeros((6, 2, dim), dtype="f4")
        pos[:, 0, 0], neg[:, 0, 0] = 1.0, -1.0                # exec 0 carries the condition
        pos[:, 0, 1:] += rng.normal(0, 0.01, (6, dim - 1))
        neg[:, 0, 1:] += rng.normal(0, 0.01, (6, dim - 1))
        # exec 1 stays all-zero in both captures (a tap that cannot fire, e.g. ctrl outside the loop)
        with tempfile.TemporaryDirectory() as tmp:
            p, n = Path(tmp) / "pos", Path(tmp) / "neg"
            _cap(p, pos)
            _cap(n, neg)
            arrays, gates, summary = PR.fit(p, n, "res_post_ffn", heldout=1)
        self.assertEqual([g.exec for g in gates], [0])
        self.assertEqual(gates[0].kind, GateKind.RES_PROBE)
        self.assertIsInstance(gates[0].params, ProbeParams)
        self.assertEqual(summary[0]["auroc_heldout"], 1.0)

    def test_emitted_gate_round_trips_through_the_codec(self):
        dim = 2304
        pos = np.zeros((4, 1, dim), dtype="f4")
        neg = np.zeros((4, 1, dim), dtype="f4")
        pos[:, 0, 2], neg[:, 0, 2] = 2.0, -2.0
        with tempfile.TemporaryDirectory() as tmp:
            p, n = Path(tmp) / "pos", Path(tmp) / "neg"
            _cap(p, pos, execs=(7,))
            _cap(n, neg, execs=(7,))
            _arrays, gates, _s = PR.fit(p, n, "res_post_ffn", heldout=1)
            q = Path(tmp) / "g.q2"
            QualiaFile(gates=gates, meta="{}").save(q, validate=True)
            back = QualiaFile.load(q, validate=True)
        self.assertEqual(len(back.gates), 1)
        self.assertEqual(back.gates[0].exec, 7)
        self.assertEqual(back.gates[0].kind, GateKind.RES_PROBE)
        self.assertEqual(back.gates[0].flags, 1)               # post-FFN residual

    def test_route_soft_terms_are_experts_not_features(self):
        dim, n_exp = 128, 128
        pos = np.zeros((4, 1, dim), dtype="f4")
        neg = np.zeros((4, 1, dim), dtype="f4")
        pos[:, 0, 17], neg[:, 0, 17] = 3.0, -3.0               # expert 17 separates the classes
        pos[:, 0, 40], neg[:, 0, 40] = 1.0, -1.0
        with tempfile.TemporaryDirectory() as tmp:
            p, n = Path(tmp) / "pos", Path(tmp) / "neg"
            spans = [[0, 1], [1, 1], [2, 1], [3, 1]]
            write_probe_dir(p, model="m", tokens=[0, 1, 2, 3], taps={"rlog": pos}, execs=[5],
                            samples=spans)
            write_probe_dir(n, model="m", tokens=[0, 1, 2, 3], taps={"rlog": neg}, execs=[5],
                            samples=spans)
            _a, gates, _s = PR.fit(p, n, "rlog", heldout=1, top=2, min_auroc=0.5)
        self.assertEqual(gates[0].kind, GateKind.ROUTE_SOFT)
        self.assertIsInstance(gates[0].params, RouteSoftParams)
        experts = [e for e, _t, _g in gates[0].params.exps]
        self.assertIn(17, experts)
        self.assertTrue(all(0 <= e < n_exp for e in experts))

    def test_tap_without_a_gate_kind_is_rejected(self):
        with self.assertRaises(KeyError):
            PR.kind_of("q")

    def test_tpr_fpr_describe_the_gate_that_is_written(self):
        # one short thinking span per sample (the engine's state is one span per reply) gives a ~20%
        # class prior with overlapping classes, which puts the ridge's p=0.5 crossing far from the
        # Youden cut; the summary must report the gate's operating point, not the ridge's
        rng = np.random.default_rng(0)
        dim, rows = 8, 10
        think = np.zeros(60, dtype=int)
        for s in range(6):
            start, length = int(rng.integers(0, 6)), int(rng.integers(1, 4))
            think[s * rows + start:s * rows + start + length] = 1
        arr = (rng.normal(size=(60, 1, dim)) * 0.2).astype("f4")
        arr[:, 0, 0] += 0.5 * (think - 0.2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            write_probe_dir(root, model="m", tokens=list(range(60)), taps={"res_post_ffn": arr},
                            execs=[0], samples=[[i * 10, 10] for i in range(6)],
                            think="".join(map(str, think)))
            _a, gates, summary = PR.fit(root, None, "res_post_ffn", heldout=2, labels=True)
            dump = ProbeDump.load(root)
        x = dump.tap("res_post_ffn")[:, 0, :].astype("float32")
        g = gates[0]
        # the same discovery / held-out split `fit` uses (last 2 samples held out)
        lab = PR.think_text_labels(dump)
        disc = lab[:40] >= 0
        probe = W.fit_linear_probe(x[:40][disc], (lab[:40][disc] == 1).astype("float32"))
        held, yh = x[40:].astype("float64"), lab[40:]

        def rates(theta):
            fire = 1 / (1 + np.exp(-probe.gamma * (held @ probe.w - theta))) > 0.5
            return float(fire[yh == 1].mean()), float(fire[yh == 0].mean())

        self.assertNotAlmostEqual(g.params.theta, probe.theta, places=3)   # the data tells the two cuts apart
        self.assertEqual(rates(g.params.theta), (summary[0]["tpr_heldout"], summary[0]["fpr_heldout"]))
        self.assertNotEqual(rates(probe.theta), rates(g.params.theta))


if __name__ == "__main__":
    unittest.main()


class LabelTest(unittest.TestCase):
    def _capture(self, root, think: str):
        dim = 4
        arr = np.zeros((len(think), 1, dim), dtype="f4")
        write_probe_dir(root, model="m", tokens=[0] * len(think), taps={"res_post_ffn": arr},
                        execs=[7], samples=[[0, len(think)]], think=think, mode="both")

    def test_think_text_labels_skip_the_prompt_and_the_span(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            self._capture(root, "001100")             # prompt, think, close, text
            lab = PR.think_text_labels(ProbeDump.load(root))
        self.assertEqual(lab.tolist(), [-1, -1, 1, 1, 0, 0])

    def test_a_sample_that_never_opens_stays_unlabelled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            self._capture(root, "0000")
            lab = PR.think_text_labels(ProbeDump.load(root))
        self.assertEqual(lab.tolist(), [-1, -1, -1, -1])

    def test_capture_without_think_bits_is_an_error_not_a_guess(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            write_probe_dir(root, model="m", tokens=[0, 1], taps={"res_post_ffn": np.zeros((2, 1, 4), "f4")},
                            execs=[7])
            with self.assertRaises(ValueError):
                PR.think_text_labels(ProbeDump.load(root))

    def test_route_calibration_moves_a_gate_that_fires_everywhere(self):
        # logits around -10, theta far below them: every row clears the fit's p=0.5 crossing
        z = np.array([[-9.0], [-11.0], [-12.0], [-14.0], [-15.0], [-16.0]])
        y = np.array([1, 1, 1, 0, 0, 0])
        bad = [(0, -40.0, 0.5, 0.5)]
        good = PR.calibrate_route_terms(bad, z, y)
        score = lambda th: 1 / (1 + np.exp(-0.5 * (z[:, 0] - th)))  # noqa: E731
        self.assertEqual(float((score(bad[0][1]) > 0.5).mean()), 1.0)
        self.assertLess(float((score(good[0][1]) > 0.5).mean()), 1.0)
        self.assertGreater(float((score(good[0][1])[y == 1] > 0.5).mean()), 0.5)

    def test_youden_threshold_separates_two_blocks(self):
        z = np.array([-3.0, -2.0, 2.0, 3.0])
        y = np.array([0, 0, 1, 1])
        t = PR.youden_threshold(z, y)
        self.assertTrue(-2.0 <= t < 2.0)
