#!/usr/bin/env python3
"""`tools.mi.sauce` renders stored arm records side by side; it must never invent text."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import sauce  # noqa: E402


def _rec(rows, slop=None):
    return {"eval": {"rows": rows, "slop": slop or []}}


def _row(prompt, reply, thinking="", sample=0):
    return {"prompt": prompt, "sample": sample, "reply": reply, "thinking": thinking}


class SauceTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _write(self, name, rec):
        p = self.dir / f"{name}.json"
        p.write_text(json.dumps(rec))
        return p

    def test_side_by_side_per_prompt_and_sample_zero_only(self):
        a = self._write("a", _rec([_row("p1", "alpha"), _row("p1", "second sample", sample=1),
                                   _row("p2", "beta")]))
        b = self._write("b", _rec([_row("p1", "ALPHA")]))
        out = sauce.render([("base", a), ("arm", b)])
        self.assertIn("## `p1`", out)
        self.assertIn("> alpha", out)
        self.assertIn("> ALPHA", out)
        self.assertNotIn("second sample", out)          # sample 0 only
        self.assertIn("**arm** — 0 words", out)         # a prompt the arm lacks is shown empty
        self.assertIn("_(empty)_", out)

    def test_slop_section_and_thinking(self):
        a = self._write("a", _rec([_row("p1", "x")], slop=[_row("s1", "post", thinking="plan it")]))
        out = sauce.render([("base", a)], section="slop", thinking=True)
        self.assertIn("## `s1`", out)
        self.assertIn("<sub>thinking (2 words): plan it</sub>", out)

    def test_only_filter(self):
        a = self._write("a", _rec([_row("keep me", "x"), _row("drop me", "y")]))
        out = sauce.render([("base", a)], only=["keep"])
        self.assertIn("keep me", out)
        self.assertNotIn("drop me", out)


if __name__ == "__main__":
    unittest.main()
