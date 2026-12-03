#!/usr/bin/env python3
"""`tools.mi.levers` / `tools.mi.codebench` / the harness's new `slop` and `codebench` batteries."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import eval_harness as EH  # noqa: E402
from tools.mi import levers as L  # noqa: E402
from tools.mi import weightspace as W  # noqa: E402
from tools.mi.codebench import CODE_BENCH, grade_solution  # noqa: E402
from tools.mi.qualia_io import BIAS_FLAG_THINK_ONLY, BiasTarget, QualiaFile, TernaryOp, TernaryTarget  # noqa: E402

ARCHIVE = Path(os.environ.get("MI_ARTIFACTS", REPO / "ref/mechinterp-weightspace"))
HAVE_TENSORS = (ARCHIVE / "personality_vectors.npz").exists() and \
    (ARCHIVE.parent / "mechinterp-neuralese/d_prose_pair.npy").exists()


class _Art:
    """The slice of `W.Artifacts` the neuron-list builders touch."""

    def __init__(self, root: Path):
        self.root = root


class SlopHubTest(unittest.TestCase):
    def setUp(self):
        self.art = _Art(REPO / "ref/mechinterp-weightspace")

    def test_default_is_every_e20_slop_neuron_as_moe_up_zero(self):
        q = L.slop_hub(self.art)
        rows = json.loads((self.art.root / "aislop_neurons_2000.json").read_text())
        inside = {int(r[2]) for r in rows if (int(r[0]), int(r[1])) == (5, 20)}
        self.assertEqual(len(q.ternary), len(inside))
        self.assertEqual({t.key() for t in q.ternary},
                         {(5, TernaryTarget.MOE_UP, 20, n) for n in inside})
        self.assertTrue(all(t.op == TernaryOp.ZERO for t in q.ternary))
        self.assertEqual(json.loads(q.meta)["lever"]["row"], 16)

    def test_top_k_and_flip(self):
        q = L.slop_hub(self.art, op=TernaryOp.FLIP, k=3)
        self.assertEqual([t.index for t in q.ternary][:1], [871])    # the list's #1 slop neuron
        self.assertEqual(len(q.ternary), 3)
        self.assertTrue(all(t.op == TernaryOp.FLIP for t in q.ternary))

    def test_whole_expert_is_1152_rows(self):
        q = L.slop_hub(self.art, whole_expert=True)
        self.assertEqual(len(q.ternary), 1152)
        self.assertEqual({t.index for t in q.ternary}, set(range(1152)))

    def test_control_never_touches_e20_and_matches_the_count(self):
        q = L.slop_hub(self.art, other=True)
        full = L.slop_hub(self.art)
        self.assertEqual(len(q.ternary), len(full.ternary))
        self.assertFalse(any((t.layer, t.expert) == (5, 20) for t in q.ternary))


class VerboseExpertsTest(unittest.TestCase):
    def test_twenty_experts_off(self):
        q = L.verbose_experts()
        self.assertEqual(len(q.ternary), 20 * 1152)
        self.assertEqual(len({(t.layer, t.expert) for t in q.ternary}), 20)
        self.assertTrue(all(t.op == TernaryOp.ZERO and t.target == TernaryTarget.MOE_UP
                            for t in q.ternary))
        q.validate(strict=True)


@unittest.skipUnless(HAVE_TENSORS, "needs the archive's gitignored tensors")
class DirectionLeversTest(unittest.TestCase):
    def setUp(self):
        self.art = W.Artifacts(ARCHIVE)

    def test_neuralese_is_ungated_by_default_and_think_only_on_request(self):
        q = L.neuralese(self.art, alpha=0.35)
        self.assertEqual(len(q.biases), 24)
        self.assertEqual([b.flags for b in q.biases], [0] * 24)
        self.assertTrue(all(b.target == BiasTarget.POST_FFN for b in q.biases))
        d = self.art.prose_pair()
        first = next(b for b in q.biases if (b.layer, b.pass_mask) == (6, 1 << 1))   # exec 18
        self.assertAlmostEqual(first.scale, -0.35)
        self.assertAlmostEqual(max(abs(a - bb) for a, bb in zip(first.data, d[18])), 0.0, places=5)
        gated = L.neuralese(self.art, alpha=0.35, think_only=True)
        self.assertEqual({b.flags for b in gated.biases}, {BIAS_FLAG_THINK_ONLY})

    def test_loop_bold_scales_unit_outgoing_by_residual_norm(self):
        q = L.loop_bold(self.art, f=0.06, execs=(18, 41))
        u = self.art.personality()["u_outgoing"]
        rn = self.art.res_norm_ref()
        self.assertEqual(len(q.biases), 2)
        for b, ex in zip(q.biases, (18, 41)):
            self.assertAlmostEqual(b.scale, 0.06 * rn[ex])
            self.assertAlmostEqual(max(abs(a - bb) for a, bb in zip(b.data, u[ex])), 0.0, places=6)
        q.validate(strict=True)


class CodebenchTest(unittest.TestCase):
    def test_archive_battery_and_grader(self):
        self.assertEqual(len(CODE_BENCH), 12)
        good = "```python\ndef rle_encode(s):\n    import itertools\n    return ''.join(c + str(len(list(g))) for c, g in itertools.groupby(s))\n```"
        ok, msg = grade_solution(good, *CODE_BENCH[0][2:])
        self.assertTrue(ok, msg)
        ok, msg = grade_solution("```python\ndef rle_encode(s):\n    return s\n```", *CODE_BENCH[0][2:])
        self.assertFalse(ok)
        self.assertIn("AssertionError", msg)


class _Backend:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def batch(self, msgs, **kw):
        self.calls.append(kw)
        class R:
            thinking = ""
            text = self.text
            usage = {"completion_tokens_details": {"reasoning_tokens": 0}}
            finish_reason = "length"
        return [R() for _ in msgs]


class BatteryWiringTest(unittest.TestCase):
    def test_slop_and_codebench_batteries_are_summarised_and_paired(self):
        with tempfile.TemporaryDirectory() as d:
            rec = EH.run_battery(_Backend("In today's landscape, it's important to delve."), out=Path(d) / "r.json",
                                 tag="t", prompts=["slop", "codebench"])
            self.assertEqual(len(rec["slop"]), len(EH.SLOP_PROMPTS))
            self.assertEqual(rec["params"]["slop"]["effort"], "none")
            self.assertLessEqual(set(EH.METRIC_KEYS), set(rec["summary"]["slop"]))
            # a capped battery must say so instead of quietly rewarding the shorter arm
            self.assertEqual(rec["summary"]["slop"]["truncated"], float(len(EH.SLOP_PROMPTS)))
            self.assertEqual(rec["summary"]["codebench"]["truncated"], 12)
            self.assertGreater(rec["summary"]["slop"]["slop"], 0.0)
            self.assertEqual(rec["summary"]["codebench"]["passed"], 0)
            self.assertEqual(rec["summary"]["codebench"]["n"], 12)
            self.assertEqual(len(rec["codebench"]), 12)
            saved = json.loads((Path(d) / "r.json").read_text())
            self.assertIn("slop", saved["summary"])

    def test_paired_delta_by_section(self):
        row = lambda w: {"prompt": "p", "sample": 0, "metrics": {"slop": w}}  # noqa: E731
        d = EH.paired_delta({"slop": [row(1.0)]}, {"slop": [row(0.5)]}, keys=("slop",), section="slop")
        self.assertAlmostEqual(d["deltas"]["slop"]["mean"], -0.5)
        d0 = EH.paired_delta({"slop": [row(1.0)]}, {"slop": [row(0.5)]}, keys=("slop",))
        self.assertEqual(d0["n"], 0)                                  # the psych section is empty


if __name__ == "__main__":
    unittest.main()


class RoutePushTest(unittest.TestCase):
    def test_neuralese_pushes_up_on_the_measured_execs(self):
        q = L.route(delta=0.75, verbose=False)
        meta = json.loads(q.meta)["lever"]
        self.assertEqual(meta["kind"], "neuralese")
        self.assertEqual(meta["execs"], sorted(L.W.exec_of(l, p) for l, p in L.NEURALESE_EXPERTS))
        from tools.mi.qualia_io import BiasTarget
        for b in q.biases:
            self.assertEqual(b.target, BiasTarget.ROUTER_LOGIT)
            self.assertEqual(len(b.data), 128)
            nz = [i for i, v in enumerate(b.data) if v != 0.0]
            self.assertTrue(nz)
            self.assertAlmostEqual(min(b.data[i] for i in nz), 0.75)

    def test_verbose_pushes_down_on_pass_two_only(self):
        q = L.route(delta=0.75, verbose=True)
        self.assertEqual(len(q.biases), 4)                       # layers 14-17, pass 2
        nz = [v for b in q.biases for v in b.data if v != 0.0]
        self.assertEqual(len(nz), 20)
        self.assertAlmostEqual(max(nz), -0.75)
        q.validate(strict=True)


class LoopBoldPassesTest(unittest.TestCase):
    @unittest.skipUnless(HAVE_TENSORS, "needs the archive's gitignored tensors")
    def test_one_pass_at_a_time(self):
        art = W.Artifacts(ARCHIVE)
        p1 = L.loop_bold(art, f=0.06, execs=range(18, 30))
        p2 = L.loop_bold(art, f=0.06, execs=range(30, 42))
        self.assertEqual(len(p1.biases), 12)
        self.assertEqual({b.pass_mask for b in p1.biases}, {1 << 1})
        self.assertEqual({b.pass_mask for b in p2.biases}, {1 << 2})
        self.assertEqual(len(L.loop_bold(art, f=0.06).biases), 24)


class CodingBudgetTest(unittest.TestCase):
    def test_zero_means_the_window_not_zero_tokens(self):
        """`agent_bench` passes its --max-tokens verbatim, so 0 must be resolved before it."""
        import tools.mi.eval_harness as EH

        class _Srv:
            port = 8099
            ctx = 32768

        seen = {}

        def fake_run(argv, **kw):
            seen["argv"] = argv
            class R:
                stderr = ""
                stdout = ""
            return R()

        import subprocess
        real = subprocess.run
        subprocess.run = fake_run
        try:
            with tempfile.TemporaryDirectory() as d:
                out = Path(d) / "coding_1.json"
                out.write_text(json.dumps({"seed": 1, "passed": 1, "failed": 0, "score": 1.0,
                                           "compile_ok": True, "turns": []}))
                # the harness writes `out`; point its argv at that path
                EH.run_coding(_Srv(), seeds=(1,), max_tokens=0)
        finally:
            subprocess.run = real
        argv = seen["argv"]
        self.assertIn("--max-tokens", argv)
        self.assertEqual(argv[argv.index("--max-tokens") + 1], "8192")   # per turn, not the window


class TraceCompositionTest(unittest.TestCase):
    def test_narration_and_work_are_separated(self):
        from tools.mi.eval_harness import lexical_metrics
        text = ("The user asks for a sort. I should use quicksort. "
                "pivot = arr[0]; left = [x for x in arr if x < pivot]")
        m = lexical_metrics(text, thinking=True)
        self.assertEqual(m["think_narration_words"], 10.0)
        self.assertEqual(m["think_work_words"], 14.0)
        self.assertAlmostEqual(m["think_narration_share"], 10 / 24)

    def test_a_trace_with_no_narration_is_all_work(self):
        from tools.mi.eval_harness import lexical_metrics
        m = lexical_metrics("x = 3 * 7; y = x + 1", thinking=True)
        self.assertEqual(m["think_narration_share"], 0.0)
        self.assertGreater(m["think_work_words"], 0)


class MathBenchTest(unittest.TestCase):
    def test_answers_are_reproducible_and_grading_takes_the_last_integer(self):
        from tools.mi.mathbench import PROBLEMS, PROBLEMS_EASY, grade, score
        self.assertEqual(len(PROBLEMS), 8)
        self.assertEqual(len(PROBLEMS_EASY), 8)
        # the hard set's answers are re-derived here, not trusted
        by_id = {p[0]: p[2] for p in PROBLEMS}
        self.assertEqual(by_id["tower_mod"], pow(3, 27, 1000))
        self.assertEqual(by_id["m7k"], pow(7, 1000, 10000))
        self.assertEqual(by_id["m2p1009"], pow(2, 1000, 1009))
        self.assertEqual(by_id["binom_sum"], sum(__import__("math").comb(10, k) * 2 ** k
                                                 for k in range(11)))
        self.assertEqual(by_id["onto53"], 150)
        ok, _ = grade("We want 3^27 mod 1000. Working: phi(1000)=400, so the answer is 987.", 987)
        self.assertTrue(ok)
        ok, detail = grade("I computed 987 earlier but the final answer is 941.", 987)
        self.assertFalse(ok)                      # the last integer is the answer
        self.assertIn("941", detail)
        rows = [{"id": "a", "ok": True, "finish_reason": "stop"},
                {"id": "b", "ok": False, "finish_reason": "length"}]
        self.assertEqual(score(rows)["passed"], 1)
        self.assertEqual(score(rows)["truncated"], 1)

    def test_coding_harness_keeps_its_own_temperature(self):
        import tools.mi.eval_harness as EH
        import subprocess

        class _Srv:
            port = 8099
            ctx = 32768

        seen = {}

        def fake_run(argv, **kw):
            seen["argv"] = argv
            class R:
                stderr = stdout = ""
            return R()

        real = subprocess.run
        subprocess.run = fake_run
        try:
            EH.run_coding(_Srv(), seeds=(1,))
        finally:
            subprocess.run = real
        self.assertNotIn("--temp", seen["argv"])   # agent_bench's default (1.0) is the intent


class BatchDispatchTest(unittest.TestCase):
    def test_batch_uses_the_servers_streams_and_keeps_input_order(self):
        import threading
        import time
        from tools.mi.eval_harness import Backend, ChatResult

        live = {"now": 0, "peak": 0}
        lock = threading.Lock()

        class Slow(Backend):
            max_streams = 4

            def chat(self, messages, **kw):
                with lock:
                    live["now"] += 1
                    live["peak"] = max(live["peak"], live["now"])
                time.sleep(0.05)
                with lock:
                    live["now"] -= 1
                return ChatResult("", messages[0]["content"], {}, "stop")

        out = Slow().batch([[{"content": str(i)}] for i in range(8)])
        self.assertEqual([r.text for r in out], [str(i) for i in range(8)])   # order preserved
        self.assertGreater(live["peak"], 1)                                   # actually concurrent
        self.assertLessEqual(live["peak"], 4)                                 # capped at the streams

    def test_a_single_stream_backend_stays_serial(self):
        from tools.mi.eval_harness import Backend, ChatResult

        class One(Backend):
            max_streams = 1

            def chat(self, messages, **kw):
                return ChatResult("", messages[0]["content"], {}, "stop")

        self.assertEqual([r.text for r in One().batch([[{"content": "a"}], [{"content": "b"}]])],
                         ["a", "b"])


class PathologicalRowTest(unittest.TestCase):
    def test_a_timed_out_request_costs_its_row_not_the_battery(self):
        from tools.mi.eval_harness import Backend, ChatResult

        class Flaky(Backend):
            max_streams = 2

            def chat(self, messages, **kw):
                if messages[0]["content"] == "bad":
                    raise TimeoutError("timed out")
                return ChatResult("", "fine", {}, "stop")

        out = Flaky().batch([[{"content": "a"}], [{"content": "bad"}], [{"content": "c"}]])
        self.assertEqual([r.text for r in out], ["fine", "", "fine"])
        self.assertEqual(out[1].finish_reason, "timeout")
