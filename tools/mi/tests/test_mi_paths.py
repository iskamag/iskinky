#!/usr/bin/env python3
"""`tools/mi.paths`: a checkout's files map into the `ink` container by the checkout's own name, so
a worktree (`/w/<name>`) never resolves into the main checkout (`/w/erisinky`)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import paths  # noqa: E402


class ContainerPathTest(unittest.TestCase):
    def test_a_worktree_maps_under_its_own_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp) / "wt-mi2"
            (wt / "ref" / "x").mkdir(parents=True)
            self.assertEqual(paths.container_path("ref/x/a.q2", wt), "/w/wt-mi2/ref/x/a.q2")
            self.assertEqual(paths.container_path(wt / "ref" / "x" / "a.q2", wt), "/w/wt-mi2/ref/x/a.q2")

    def test_the_main_checkout_keeps_its_path(self):
        # whichever checkout runs the tests, the default root is that one
        self.assertEqual(paths.container_path("ref/mi/corpus/code_kl.txt"),
                         f"/w/{paths.REPO.name}/ref/mi/corpus/code_kl.txt")
        with tempfile.TemporaryDirectory() as tmp:
            main = Path(tmp) / "erisinky"
            main.mkdir()
            self.assertEqual(paths.container_path("ref/mi/corpus/code_kl.txt", main),
                             "/w/erisinky/ref/mi/corpus/code_kl.txt")

    def test_paths_outside_the_checkout_pass_through(self):
        self.assertEqual(paths.container_path("/models/x.gguf"), "/models/x.gguf")
        self.assertEqual(paths.container_path("/w/already/there.q2"), "/w/already/there.q2")

    def test_a_relative_path_cannot_escape_the_checkout(self):
        with self.assertRaises(ValueError):                 # whatever the checkout is named
            paths.container_path("../x.q2")
        self.assertEqual(paths.container_path("ref/../ref/x.q2"), f"/w/{paths.REPO.name}/ref/x.q2")


class EngineBinaryTest(unittest.TestCase):
    def test_mi_bin_wins(self):
        with tempfile.TemporaryDirectory() as tmp, _env("MI_BIN", "/custom/inkling"):
            self.assertEqual(paths.engine_binary(Path(tmp)), "/custom/inkling")

    def test_own_build_else_the_main_checkouts(self):
        with tempfile.TemporaryDirectory() as tmp, _env("MI_BIN", None):
            wt = Path(tmp) / "wt-mi2"
            self.assertEqual(paths.engine_binary(wt), "/w/erisinky/target/release/inkling")
            own = wt / "target" / "release"
            own.mkdir(parents=True)
            (own / "inkling").write_bytes(b"\x7fELF")
            self.assertEqual(paths.engine_binary(wt), "/w/wt-mi2/target/release/inkling")


class _env:
    """Set (or unset) one environment variable for the duration of a `with`."""

    def __init__(self, name: str, value: str | None):
        self.name, self.value = name, value

    def __enter__(self):
        self.before = os.environ.get(self.name)
        if self.value is None:
            os.environ.pop(self.name, None)
        else:
            os.environ[self.name] = self.value

    def __exit__(self, *exc) -> None:
        if self.before is None:
            os.environ.pop(self.name, None)
        else:
            os.environ[self.name] = self.before


if __name__ == "__main__":
    unittest.main()
