#!/usr/bin/env python3
"""`tools.mi.diversity`: sample-set diversity and base-relative novelty, on synthetic replies."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import diversity as D  # noqa: E402

SAME = "In today's world a journey of growth unlocks the fullest potential of every team."
VAR = ["Corner shops anchor a block: regulars claim the same stools at seven.",
       "Frost crusts the porch railings by October and woodsmoke hangs over the creek.",
       "Three engineers sharing one whiteboard ship faster than a committee."]


class GrammarTest(unittest.TestCase):
    def test_ngrams_and_distinct(self):
        self.assertEqual(D.ngrams("a b c d", 2), [("a", "b"), ("b", "c"), ("c", "d")])
        self.assertEqual(D.ngrams("a b", 3), [])
        # four copies of one text reuse the same trigrams; four distinct texts do not
        four = VAR + ["A second language breaks open a new set of jokes and habits."]
        self.assertLess(D._distinct([SAME] * 4, 3), D._distinct(four, 3))


class SummariseTest(unittest.TestCase):
    def test_repeats_are_similar_and_distinct_texts_are_not(self):
        rows = [{"prompt": "p", "sample": k, "reply": SAME} for k in range(4)]
        s = D.summarise(rows)
        self.assertAlmostEqual(s["per_prompt"]["p"]["sim4"], 1.0)
        self.assertAlmostEqual(s["mean"]["distinct3"], 1 / 4)   # one text, four copies
        rows = [{"prompt": "p", "sample": k, "reply": t} for k, t in enumerate(VAR)]
        s = D.summarise(rows)
        self.assertEqual(s["per_prompt"]["p"]["sim4"], 0.0)
        self.assertGreater(s["mean"]["distinct3"], 0.9)

    def test_prompts_are_summarised_separately(self):
        rows = ([{"prompt": "a", "sample": k, "reply": SAME} for k in range(3)] +
                [{"prompt": "b", "sample": k, "reply": t} for k, t in enumerate(VAR)])
        s = D.summarise(rows)
        self.assertAlmostEqual(s["per_prompt"]["a"]["sim4"], 1.0)
        self.assertEqual(s["per_prompt"]["b"]["sim4"], 0.0)
        self.assertAlmostEqual(s["per_prompt"]["a"]["distinct2"], 1 / 3)


class CrossPromptTest(unittest.TestCase):
    def test_a_shared_template_is_boilerplate_and_a_bespoke_answer_is_not(self):
        boiler = [{"prompt": f"q{i}", "sample": 0,
                   "reply": "It is important to note that this is a nuanced topic worth exploring."}
                  for i in range(4)]
        bespoke = [{"prompt": "q0", "sample": 0, "reply": "Corner shops anchor a block at seven."},
                   {"prompt": "q1", "sample": 0, "reply": "Frost crusts the porch railings by October."},
                   {"prompt": "q2", "sample": 0, "reply": "Three engineers share one whiteboard."},
                   {"prompt": "q3", "sample": 0, "reply": "The kettle hisses two cars back."}]
        self.assertGreater(D.cross_prompt(boiler)["boilerplate"], 0.9)
        self.assertEqual(D.cross_prompt(bespoke)["boilerplate"], 0.0)
        self.assertGreater(D.cross_prompt(boiler)["sim4_cross"], D.cross_prompt(bespoke)["sim4_cross"])

    def test_summary_carries_it_and_compare_deltas_it(self):
        rows = [{"prompt": f"q{i}", "sample": 0, "reply": "same words every single time here"}
                for i in range(3)]
        s = D.summarise(rows)
        self.assertIn("boilerplate", s["cross"])
        got = D.compare(s, s)
        self.assertAlmostEqual(got["boilerplate"], 0.0)


class CompareTest(unittest.TestCase):
    def test_identical_arm_has_no_novelty(self):
        base = [{"prompt": "p", "sample": k, "reply": SAME} for k in range(3)]
        got = D.compare(D.summarise(base), D.summarise(base), base, base)
        self.assertAlmostEqual(got["novelty3"], 0.0)
        self.assertEqual(got["new_texts"], 0)
        self.assertAlmostEqual(got["distinct3"], 0.0)   # same distribution, same numbers

    def test_new_wording_is_novel(self):
        base = [{"prompt": "p", "sample": 0, "reply": SAME}]
        arm = [{"prompt": "p", "sample": k, "reply": t} for k, t in enumerate(VAR)]
        got = D.compare(D.summarise(base), D.summarise(arm), base, arm)
        self.assertGreater(got["novelty3"], 0.9)
        self.assertEqual(got["new_texts"], 3)
        self.assertIn("distinct3", got)     # both sides are maximally distinct here, so only novelty moves


class _Backend:
    def __init__(self):
        self.seeds = []

    def batch(self, msgs, **kw):
        self.seeds.append(kw.get("seed"))
        class R:
            thinking = ""

            def __init__(self, k):
                self.text = f"reply {k} about {msgs[0][-1]['content'][:10]}"
        return [R(i) for i in range(len(msgs))]


class SampleTest(unittest.TestCase):
    def test_each_sample_gets_its_own_seed(self):
        b = _Backend()
        rows = D.sample(b, prompts=["a", "b"], samples=3, max_tokens=10, effort="none", temp=1.0)
        self.assertEqual(len(rows), 6)
        self.assertEqual(b.seeds, [1000, 1001, 1002])
        D.sample(b, prompts=["a"], samples=2, max_tokens=10, effort="none", temp=1.0, seed_base=2000)
        self.assertEqual(b.seeds[-2:], [2000, 2001])
        self.assertEqual({r["sample"] for r in rows}, {0, 1, 2})


if __name__ == "__main__":
    unittest.main()
