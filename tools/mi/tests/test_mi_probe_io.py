#!/usr/bin/env python3
"""Containers read from disk must match their metadata before any consumer indexes them.

All of these are CPU fixtures: `.npy` headers, a probe directory and a 2-row safetensors
file. No model, GPU or network.
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.mi import probe_io as PIO  # noqa: E402
from tools.mi.qualia_io import N_EXEC  # noqa: E402


def _npy_with_header(path: Path, *, header: str, payload: bytes) -> Path:
    pad = 64 - (10 + len(header) + 1) % 64
    padded = header + " " * pad + "\n"
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(padded))
                     + padded.encode("latin1") + payload)
    return path


class NpyTest(unittest.TestCase):
    def test_fortran_order_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _npy_with_header(Path(tmp) / "f.npy",
                                 header="{'descr': '<f4', 'fortran_order': True, 'shape': (2, 3), }",
                                 payload=np.arange(6, dtype="<f4").tobytes())
            with self.assertRaises(ValueError):
                PIO.read_npy(p)
            with self.assertRaises(ValueError):
                PIO.read_npy_header(p)

    def test_round_trip_is_writable(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.npy"
            PIO.write_npy(p, np.arange(6, dtype="<f4").reshape(2, 3))
            arr = PIO.read_npy(p)
            arr -= 1.0                     # `GgufFile.read` returns copies; keep that property
            self.assertEqual(PIO.read_npy(p)[0, 0], 0.0)


class ProbeDirTest(unittest.TestCase):
    def test_write_rejects_token_row_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                PIO.write_probe_dir(tmp, model="m", tokens=[1, 2, 3],
                                    taps={"res_post_ffn": np.zeros((2, 1, 4), dtype="f4")},
                                    execs=[0])

    def test_load_rejects_a_tap_that_never_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            PIO.write_npy(root / "res_post_ffn.npy", np.zeros((2, 1, 4), dtype="f4"))
            (root / "meta.json").write_text(json.dumps(
                {"model": "m", "taps": ["res_post_ffn"], "execs": [0],
                 "n_tokens": 3, "tokens": [100, 101, 102]}))
            with self.assertRaises(ValueError):
                PIO.ProbeDump.load(root)

    def test_load_rejects_exec_count_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            PIO.write_npy(root / "res_post_ffn.npy", np.zeros((2, 2, 4), dtype="f4"))
            (root / "meta.json").write_text(json.dumps(
                {"model": "m", "taps": ["res_post_ffn"], "execs": [0],
                 "n_tokens": 2, "tokens": [1, 2]}))
            with self.assertRaises(ValueError):
                PIO.ProbeDump.load(root)

    def test_valid_dir_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = PIO.write_probe_dir(tmp, model="m", tokens=[1, 2],
                                    taps={"res_post_ffn": np.arange(16, dtype="f4").reshape(2, 1, 8)},
                                    execs=[0])
            self.assertEqual(d.tap("res_post_ffn").shape, (2, 1, 8))
            self.assertEqual(d.by_exec("res_post_ffn")[0].shape, (2, 8))
            self.assertEqual(d.mode, "prefill")

    def test_mode_round_trips_and_is_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            taps = {"res_post_ffn": np.zeros((2, 1, 4), dtype="f4")}
            d = PIO.write_probe_dir(tmp, model="m", tokens=[1, 2], taps=taps, execs=[0], mode="both")
            self.assertEqual(d.mode, "both")
            with self.assertRaises(ValueError):
                PIO.write_probe_dir(tmp, model="m", tokens=[1, 2], taps=taps, execs=[0], mode="full")

    def test_samples_split_the_rows_and_must_cover_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            taps = {"res_post_ffn": np.arange(24, dtype="f4").reshape(6, 1, 4)}
            d = PIO.write_probe_dir(tmp, model="m", tokens=list(range(6)), taps=taps, execs=[0],
                                    samples=[[0, 2], [2, 1], [3, 3]])
            self.assertEqual(d.samples, [(0, 2), (2, 1), (3, 3)])
            rows = d.sample_rows("res_post_ffn")
            self.assertEqual([r.shape[0] for r in rows], [2, 1, 3])
            self.assertEqual(float(rows[1][0, 0, 0]), 8.0)
            with self.assertRaises(ValueError):                     # rows do not add up
                PIO.write_probe_dir(tmp, model="m", tokens=list(range(6)), taps=taps, execs=[0],
                                    samples=[[0, 2], [2, 1]])
            with self.assertRaises(ValueError):                     # gap between samples
                PIO.write_probe_dir(tmp, model="m", tokens=list(range(6)), taps=taps, execs=[0],
                                    samples=[[0, 2], [3, 3]])

    def test_a_single_prompt_is_one_implicit_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = PIO.write_probe_dir(tmp, model="m", tokens=[1, 2, 3],
                                    taps={"res_post_ffn": np.zeros((3, 1, 4), dtype="f4")}, execs=[0])
            self.assertEqual(d.samples, [(0, 3)])


class RouteTextTest(unittest.TestCase):
    def test_prompt_only_file_loads_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "routes.txt"
            p.write_text("P 1\nP 2\nP 3\n")
            r = PIO.RouteText.load(p)
            self.assertEqual(r.prompt_tokens, [1, 2, 3])
            self.assertEqual(r.gen_tokens, [])
            self.assertEqual(r.top8.shape, (0, N_EXEC, 8))


class SafetensorsTest(unittest.TestCase):
    def _write(self, tmp: str, dtype: str) -> Path:
        data = np.arange(4, dtype="<f4").tobytes()
        header = {"w": {"dtype": dtype, "shape": [4], "data_offsets": [0, len(data)]}}
        blob = json.dumps(header).encode()
        p = Path(tmp) / "m.safetensors"
        p.write_bytes(struct.pack("<Q", len(blob)) + blob + data)
        return p

    def test_unknown_dtype_has_a_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with PIO.SafetensorsFile(self._write(tmp, "F8_E4M3")) as s:
                with self.assertRaises(ValueError):
                    s.read("w")

    def test_read_is_writable(self):
        with tempfile.TemporaryDirectory() as tmp:
            with PIO.SafetensorsFile(self._write(tmp, "F32")) as s:
                arr = s.read("w")
                arr -= 1.0
                self.assertEqual(arr[0], -1.0)


if __name__ == "__main__":
    unittest.main()


class CliTest(unittest.TestCase):
    def test_inspect_prints_the_capture_contract(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            PIO.write_probe_dir(tmp, model="m", tokens=[1, 2, 3],
                                taps={"res_post_ffn": np.zeros((3, 1, 4), dtype="f4")}, execs=[0],
                                samples=[[0, 3]], think="011")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(PIO._cli(["inspect", tmp]), 0)
        out = buf.getvalue()
        self.assertIn("mode prefill", out)
        self.assertIn("think: 2/3", out)
        self.assertIn("(3, 1, 4)", out)
