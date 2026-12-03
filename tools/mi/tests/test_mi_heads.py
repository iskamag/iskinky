#!/usr/bin/env python3
"""CPU tests for `tools/mi/heads.py` (no GPU, no weights).

    python3 -m unittest discover -s tools/mi/tests -v
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import heads as H  # noqa: E402
from tools.mi import qualia_io as Q  # noqa: E402


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class HeadGateRecordTest(unittest.TestCase):
    def test_loop_layer_record_is_one_hot_and_pass_scoped(self):
        b = H.head_gate_bias(Q.exec_of(9, 2), 17)
        self.assertEqual((b.layer, b.pass_mask), (9, 0x04))
        self.assertEqual(b.target, Q.BiasTarget.ATTN_GATE_PRE)
        self.assertEqual(b.gate_id, Q.NO_GATE)
        self.assertEqual(b.scale, H.SUPPRESS)
        self.assertEqual(len(b.data), H.N_HEADS)
        self.assertEqual(b.data[17], 1.0)
        self.assertEqual(sum(b.data), 1.0)          # unit direction, magnitude in `scale`

    def test_prelude_and_coda_are_pass_zero(self):
        self.assertEqual(H.head_gate_bias(Q.exec_of(5, 0), 3).pass_mask, 0x01)
        coda = H.head_gate_bias(Q.exec_of(23, 0), 4)
        self.assertEqual((coda.layer, coda.pass_mask), (23, 0x01))

    def test_bad_head_and_exec_rejected(self):
        with self.assertRaises(ValueError):
            H.head_gate_bias(33, H.N_HEADS)
        with self.assertRaises(ValueError):
            H.head_gate_bias(Q.N_EXEC, 1)

    def test_record_validates_strict_and_round_trips(self):
        q = H.suppress_heads([(9, 2, 17)], meta_name="l9h17")
        q.validate(strict=True)
        again = Q.QualiaFile.from_bytes(q.to_bytes(), validate=True)
        self.assertEqual(again, q)
        self.assertEqual(json.loads(again.meta)["name"], "l9h17")

    def test_multiple_heads_are_separate_records(self):
        q = H.suppress_heads([(9, 2, 17), (9, 2, 3)])
        self.assertEqual([b.data.index(1.0) for b in q.biases], [17, 3])
        self.assertEqual({b.pass_mask for b in q.biases}, {0x04})


class HeadGateSemanticsTest(unittest.TestCase):
    """Mirror of `sigm(A[gate_off + i])` with `i = head * HD + dim`."""

    def test_suppressed_head_is_off_for_the_whole_gate_logit_range(self):
        mult = H.gate_multipliers(H.head_gate_bias(Q.exec_of(9, 2), 17), gate_pre=0.0)
        self.assertLess(mult[17], 1e-24)
        for head in range(H.N_HEADS):
            if head != 17:
                self.assertEqual(mult[head], _sigmoid(0.0))

    def test_dominates_positive_gate_logits(self):
        pre = 30.0                       # a generous trained gate logit
        mult = H.gate_multipliers(H.head_gate_bias(Q.exec_of(9, 2), 17), gate_pre=pre)
        self.assertLess(mult[17], 1e-12)  # sigmoid(-30) == 9.4e-14
        self.assertEqual(mult[0], _sigmoid(pre))

    def test_expansion_matches_engine_block_layout(self):
        b = H.head_gate_bias(Q.exec_of(9, 2), 17)
        vec = H.expand_gate_pre(b)
        self.assertEqual(len(vec), H.N_HEADS * H.HEAD_DIM)
        for i, v in enumerate(vec):
            self.assertEqual(v, H.SUPPRESS if i // H.HEAD_DIM == 17 else 0.0)

    def test_full_width_payload_is_passed_through(self):
        data = [0.0] * (H.N_HEADS * H.HEAD_DIM)
        data[5 * H.HEAD_DIM] = 1.0
        b = Q.BiasEdit(9, 0x04, Q.BiasTarget.ATTN_GATE_PRE, 0, Q.NO_GATE, -3.0, data)
        vec = H.expand_gate_pre(b)
        self.assertEqual(vec[5 * H.HEAD_DIM], -3.0)
        self.assertEqual(vec[5 * H.HEAD_DIM + 127], 0.0)
        self.assertEqual(H.touched_heads(Q.QualiaFile(biases=[b])), {(9, 2, 5)})

    def test_multiplier_helper_rejects_other_targets(self):
        b = Q.BiasEdit(9, 0x04, Q.BiasTarget.POST_FFN, 0, Q.NO_GATE, 1.0, [0.0] * Q.QUALIA_E)
        with self.assertRaises(ValueError):
            H.expand_gate_pre(b)


class InductionGuardTest(unittest.TestCase):
    def test_cartridge_of_every_protected_head_is_blocked(self):
        for layer, pass_idx, head in H.INDUCTION_HEADS:
            with self.subTest(head=(layer, pass_idx, head)):
                with self.assertRaises(H.ProtectedHeadError):
                    H.suppress_heads([(layer, pass_idx, head)])

    def test_l9h17_is_not_protected(self):
        self.assertNotIn((9, 2, 17), H.INDUCTION_HEADS)
        H.guard_induction_heads(H.suppress_heads([(9, 2, 17)]))

    def test_guard_is_pass_aware_on_shared_loop_layers(self):
        # L17/H10 is protected only on pass 2; the same head on P0 is a different execution.
        ok = Q.QualiaFile(biases=[H.head_gate_bias(Q.exec_of(17, 0), 10)])
        H.guard_induction_heads(ok)
        blocked = Q.QualiaFile(biases=[H.head_gate_bias(Q.exec_of(17, 2), 10)])
        with self.assertRaises(H.ProtectedHeadError):
            H.guard_induction_heads(blocked)

    def test_guard_accepts_a_protected_execution_when_the_pass_mask_excludes_it(self):
        q = Q.QualiaFile(biases=[Q.BiasEdit(17, 0x01, Q.BiasTarget.ATTN_GATE_PRE, 0,
                                            Q.NO_GATE, H.SUPPRESS,
                                            [1.0 if h == 10 else 0.0 for h in range(H.N_HEADS)])])
        H.guard_induction_heads(q)

    def test_row_addressed_head_edits_are_caught(self):
        cases = [
            (Q.TernaryEdit(23, Q.TernaryTarget.ATTN_Q, 0, 4 * H.HEAD_DIM + 7, Q.TernaryOp.ZERO),
             True),
            (Q.TernaryEdit(23, Q.TernaryTarget.ATTN_GATE, 0, 4 * H.HEAD_DIM, Q.TernaryOp.ZERO),
             True),
            (Q.TernaryEdit(23, Q.TernaryTarget.ATTN_SINK, 0, 4, Q.TernaryOp.FLIP), True),
            (Q.TernaryEdit(23, Q.TernaryTarget.ATTN_REL, 0, 4 * H.REL_FEATS + 3,
                           Q.TernaryOp.ZERO), True),
            # kv head 3 serves q heads 9..11, which contains the protected L17/H10
            (Q.TernaryEdit(17, Q.TernaryTarget.ATTN_K, 0, 3 * H.HEAD_DIM + 1, Q.TernaryOp.ZERO),
             True),
            (Q.TernaryEdit(17, Q.TernaryTarget.ATTN_V, 0, 7 * H.HEAD_DIM, Q.TernaryOp.FLIP),
             True),
            (Q.TernaryEdit(17, Q.TernaryTarget.ATTN_K, 0, 1 * H.HEAD_DIM, Q.TernaryOp.ZERO),
             False),
            # attn_o rows are output dims, not heads
            (Q.TernaryEdit(23, Q.TernaryTarget.ATTN_O, 0, 1234, Q.TernaryOp.ZERO), False),
            (Q.TernaryEdit(23, Q.TernaryTarget.MOE_UP, 3, 4 * H.HEAD_DIM, Q.TernaryOp.FLIP),
             False),
        ]
        for edit, blocked in cases:
            with self.subTest(edit=edit):
                q = Q.QualiaFile(ternary=[edit])
                if blocked:
                    with self.assertRaises(H.ProtectedHeadError):
                        H.guard_induction_heads(q)
                else:
                    H.guard_induction_heads(q)

    def test_gain_edits_are_checked_like_ternary(self):
        q = Q.QualiaFile(gains=[Q.GainEdit(23, Q.TernaryTarget.ATTN_Q, 0, 4 * H.HEAD_DIM,
                                           Q.f16_bits(0.5))])
        with self.assertRaises(H.ProtectedHeadError):
            H.guard_induction_heads(q)

    def test_touched_heads_reports_layer_pass_head(self):
        q = H.suppress_heads([(9, 2, 17), (14, 1, 2)])
        self.assertEqual(H.touched_heads(q), {(9, 2, 17), (14, 1, 2)})

    def test_guard_ignores_non_attention_targets(self):
        q = H.suppress_heads([(9, 2, 17)])
        q.biases.append(Q.BiasEdit(14, 0x07, Q.BiasTarget.POST_ATTN, 0, Q.NO_GATE, 1.0,
                                   [0.0] * Q.QUALIA_E))
        q.biases.append(Q.BiasEdit(15, 0x04, Q.BiasTarget.ROUTER_LOGIT, 0, Q.NO_GATE, 1.0,
                                   [0.0] * 128))
        H.guard_induction_heads(q)


class HeadsCliTest(unittest.TestCase):
    def test_suppress_then_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "l9h17.q2"
            rc = H._cli(["suppress", "--head", "9:2:17", "--name", "l9h17", "--out", str(out)])
            self.assertEqual(rc, 0)
            q = Q.QualiaFile.load(out)
            self.assertEqual(len(q.biases), 1)
            self.assertEqual(H._cli(["check", str(out)]), 0)
            self.assertEqual(H._cli(["check", str(out), "--json"]), 0)

    def test_check_rejects_a_blocked_cartridge(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bad.q2"
            q = Q.QualiaFile(biases=[H.head_gate_bias(Q.exec_of(23, 0), 4)])
            q.save(out)
            self.assertEqual(H._cli(["check", str(out)]), 1)

    def test_suppress_rejects_protected_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(H.ProtectedHeadError):
                H._cli(["suppress", "--head", "23:0:4", "--out", str(Path(tmp) / "x.q2")])

    def test_spec_parsing(self):
        self.assertEqual(H._parse_head_specs(["9:2:17"]), [(9, 2, 17)])
        with self.assertRaises(SystemExit):
            H._parse_head_specs(["9:2"])
        with self.assertRaises(SystemExit):
            H._parse_head_specs(["23:2:1"])   # coda has no pass 2


if __name__ == "__main__":
    unittest.main()
