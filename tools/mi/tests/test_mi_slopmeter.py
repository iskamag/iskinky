#!/usr/bin/env python3
"""What the slop lexicon can and cannot see (`ref/mi/corpus/aislop_pairs.json`)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi.eval_harness import lexical_metrics  # noqa: E402

PAIRS = json.loads((REPO / "ref/mi/corpus/aislop_pairs.json").read_text())["pairs"]


class CalibrationTest(unittest.TestCase):
    def test_separates_the_texts_the_direction_was_mined_from(self):
        sloppy = [lexical_metrics(p["sloppy"])["slop"] for p in PAIRS]
        crisp = [lexical_metrics(p["crisp"])["slop"] for p in PAIRS]
        self.assertGreater(sum(sloppy) / len(sloppy), 5.0)
        self.assertEqual(max(crisp), 0.0)

    def test_is_blind_to_the_register_without_the_words(self):
        # the base model's own replies score 0.0 while carrying the register ("a new era",
        # "vote of confidence", "compass and spark"); the lexicon counts canned phrases only, so
        # 0.0 is not "no slop" and a lever cannot be shown to remove slop with this number alone.
        for text in ("Healthcare is entering a new era—one where AI is a practical force.",
                     "This funding is a vote of confidence in our mission and the team behind it.",
                     "Leadership is both compass and spark."):
            self.assertEqual(lexical_metrics(text)["slop"], 0.0)


if __name__ == "__main__":
    unittest.main()
