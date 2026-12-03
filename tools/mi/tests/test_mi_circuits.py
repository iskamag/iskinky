#!/usr/bin/env python3
"""`tools.mi.circuits`: stimulus construction, copy scoring and influence arithmetic on synthetic
captures (the engine runs are `circuits run`; no GPU here)."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import circuits as C  # noqa: E402
from tools.mi import heads as H  # noqa: E402
from tools.mi.probe_io import ProbeDump, write_probe_dir  # noqa: E402
from tools.mi.qualia_io import BiasTarget, QualiaFile  # noqa: E402

GGUF = os.environ.get("MI_GGUF_HOST")          # optional: a checkpoint for the real-tokenizer check


class FakeVocab:
    """` digit` / ` word` tokens with a trivial encoder, enough for the generator's round trip."""

    def __init__(self, words, digits):
        self.text = list(digits) + list(words)
        self.tokens = self.text

    def decode_token(self, i):
        return self.text[i]

    def decode(self, ids):
        return "".join(self.text[i] for i in ids)

    def encode(self, text):
        ids = {t: i for i, t in enumerate(self.text)}
        return [ids[p] for p in re.findall(r"[0-9]+| [a-z]+", text)]


def _dump(root: Path, tokens, samples, arr):
    write_probe_dir(root, model="m", tokens=tokens, taps={"sink": np.zeros((len(tokens), 2, 24), "f4"),
                                                          "res_post_ffn": arr},
                    execs=[0, 1], samples=samples, mode="both")
    return ProbeDump.load(root)


class StimulusTest(unittest.TestCase):
    def test_sequences_round_trip_and_trials_split_by_copy(self):
        vocab = FakeVocab(words=[" alpha", " beta", " gamma", " delta", " epsilon"], digits=["7", "42"])
        lines, trials = C.induction_trials(vocab, n_seq=3, length=4, seed=1)
        self.assertEqual(len(lines), 3 * 3 * 2)                        # 3 sequences x 3 positions x 2 copies
        self.assertEqual([t["kind"] for t in trials[:2]], ["second", "first"])
        seqs = {}
        for line, t in zip(lines, trials):
            ids = vocab.encode(line.strip())
            if t["seq"] not in seqs:                                  # the first line of a sequence is S S[0]
                self.assertEqual((t["kind"], t["j"]), ("second", 0))
                seqs[t["seq"]] = ids[:4]
            seq = seqs[t["seq"]]
            self.assertEqual(len(set(seq)), 4)
            self.assertEqual(len(ids), (4 if t["kind"] == "second" else 0) + t["j"] + 1)
            self.assertEqual(ids[:t["j"] + 1], seq[:t["j"] + 1])      # the first copy is the prefix
            self.assertEqual(ids[-1], seq[t["j"]])                    # ... and the line ends at S[j]
            self.assertEqual(t["expect"], seq[t["j"] + 1])
        for seq in seqs.values():
            self.assertEqual(vocab.encode(vocab.decode(seq + seq).strip()), seq + seq)

    @unittest.skipUnless(GGUF, "MI_GGUF_HOST not set")
    def test_tracked_stimuli_re_encode_to_their_trials(self):
        from tools.mi import vocab as V
        tok = V.Vocab.load(GGUF)
        meta = json.loads((REPO / "ref/mi/circuits/induction_trials.json").read_text())
        lines = (REPO / "ref/mi/circuits/induction_prompts.txt").read_text().split("\n")[:-1]
        self.assertEqual(len(lines), len(meta["trials"]))
        for line, t in zip(lines, meta["trials"]):
            n = len(tok.encode(line.strip()))
            self.assertEqual(n, (meta["length"] if t["kind"] == "second" else 0) + t["j"] + 1, line)


class CopyScoreTest(unittest.TestCase):
    def test_rates_split_by_copy_and_position(self):
        # four trials: second j=0 hit, first j=0 miss, second j=1 miss, first j=1 hit
        trials = [{"seq": 0, "j": 0, "kind": "second", "expect": 10}, {"seq": 0, "j": 0, "kind": "first", "expect": 10},
                  {"seq": 0, "j": 1, "kind": "second", "expect": 11}, {"seq": 0, "j": 1, "kind": "first", "expect": 11}]
        gen = [10, 99, 99, 11]
        tokens, samples = [], []
        for i, g in enumerate(gen):
            samples.append([len(tokens), 3])
            tokens += [1, 2, g]                                      # two prompt rows + the decode row
        with tempfile.TemporaryDirectory() as tmp:
            d = _dump(Path(tmp) / "d", tokens, samples, np.zeros((12, 2, 4), "f4"))
            self.assertEqual(C.generated_tokens(d), gen)
            r = C.score_copy(d, trials)
        self.assertEqual((r["second"], r["first"], r["n"]), (0.5, 0.5, 4))
        self.assertEqual(r["per_position"], {0: 1.0, 1: 0.0})

    def test_a_capture_without_decode_rows_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = _dump(Path(tmp) / "d", [1], [[0, 1]], np.zeros((1, 2, 4), "f4"))
            with self.assertRaises(ValueError):
                C.generated_tokens(d)


class InfluenceTest(unittest.TestCase):
    def test_relative_change_per_exec_and_alignment(self):
        rng = np.random.default_rng(0)
        base = rng.normal(size=(5, 2, 4)).astype("f4")
        arm = base.copy()
        arm[:, 0, 0] += 2.0                                            # exec 0: a shift along dim 0
        arm[:, 1, :] *= 3.0                                             # exec 1: scaled by 3 -> rel 2
        with tempfile.TemporaryDirectory() as tmp:
            b = _dump(Path(tmp) / "b", [1, 2, 3, 4, 5], [[0, 5]], base)
            a = _dump(Path(tmp) / "a", [1, 2, 3, 4, 5], [[0, 5]], arm)
            prof = C.influence(b, a)
            dirs = np.zeros((48, 4)); dirs[0, 0] = 1.0
            aligned = C.influence(b, a, dirs)
            with self.assertRaises(ValueError):
                C.influence(b, _dump(Path(tmp) / "c", [1, 2, 3, 4, 6], [[0, 5]], arm))
        self.assertAlmostEqual(prof[1]["rel"], 2.0, places=5)
        self.assertGreater(prof[0]["rel"], 0.0)
        self.assertAlmostEqual(aligned[0]["cos_dir"], 1.0, places=5)
        s = C.influence_summary(prof, own_execs=[0])
        self.assertEqual((s["own_max"], s["max_downstream_exec"], s["reach_5pct"]), (prof[0]["rel"], 1, 1))
        self.assertEqual(C.influence_summary(prof, own_execs=[0, 1])["max_downstream_exec"], None)


class GpuLockTest(unittest.TestCase):
    def test_the_run_wide_hold_excludes_another_taker_until_released(self):
        import fcntl
        self.assertEqual(C.gpu_lock().path, REPO.parent / ".inkling-gpu.lock")   # the container's /w lock
        with tempfile.TemporaryDirectory() as tmp:                   # never the real lock in a unit test
            path = Path(tmp) / "lock"
            path.touch()
            lock = C.gpu_lock(lock=path)
            with lock:
                with open(path, "r") as other:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with open(path, "r") as other:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)   # released


class CartridgeTest(unittest.TestCase):
    def test_protected_heads_can_be_switched_off_together_for_research(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = C.arm_cartridge([(23, 0, 4), (17, 2, 10)], Path(tmp) / "q.q2")
            back = QualiaFile.load(p)
        self.assertEqual(len(back.biases), 2)
        b = back.biases[0]
        self.assertEqual((b.layer, b.pass_mask, b.target, b.scale), (23, 1, BiasTarget.ATTN_GATE_PRE, H.SUPPRESS))
        self.assertEqual(H.expand_gate_pre(b)[4 * H.HEAD_DIM], H.SUPPRESS)
        self.assertEqual(sum(1 for v in H.expand_gate_pre(b) if v != 0.0), H.HEAD_DIM)
        self.assertEqual((back.biases[1].layer, back.biases[1].pass_mask), (17, 4))
        with self.assertRaises(H.ProtectedHeadError):
            H.guard_induction_heads(back)                            # the guard still sees it

    def test_arm_specs_parse_and_dedupe(self):
        self.assertEqual(C.parse_arms(["9:2:17,23:0:4+17:2:10", "23:0:4+17:2:10"]),
                         [[(9, 2, 17)], [(23, 0, 4), (17, 2, 10)]])
        self.assertEqual(C.arm_name([(23, 0, 4), (17, 2, 10)]), "L23P0H4+L17P2H10")
        with self.assertRaises(SystemExit):
            C.parse_arms(["9:3:17"])


if __name__ == "__main__":
    unittest.main()
