#!/usr/bin/env python3
"""CPU tests for tools/mi (no GPU, no model weights, no network).

Run from the repo root:
    python3 -m unittest discover -s tools/mi/tests -v

The champion-recipe reproduction tests need the archive's gitignored tensors
(`*.npz`/`*.npy`); point `MI_ARTIFACTS` at a full `ref/mechinterp-weightspace` checkout to
enable them, otherwise they skip and everything else still runs.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from tools.mi import eval_harness as EH  # noqa: E402
from tools.mi import probe_io as PIO  # noqa: E402
from tools.mi import qualia_io as Q  # noqa: E402
from tools.mi import vocab as V  # noqa: E402
from tools.mi import weightspace as W  # noqa: E402

ART = REPO / "ref/mechinterp-weightspace"
FULL_SAUCE = ART / "inkling-full-sauce.qualia"
CALIBRATED = ART / "inkling-calibrated.qualia"
CHAMPIONS = REPO / "ref/champions"
ARCHIVE = Path(os.environ.get("MI_ARTIFACTS", ART))
HAVE_ARCHIVE_TENSORS = (ARCHIVE / "personality_vectors.npz").exists()


def _tiny_qualia() -> Q.QualiaFile:
    """One record of every section, including all four gate kinds."""
    return Q.QualiaFile(
        ternary=[Q.TernaryEdit(10, Q.TernaryTarget.MOE_UP, 30, 1099, Q.TernaryOp.FLIP),
                 Q.TernaryEdit(14, Q.TernaryTarget.CTRL_GAIN, 1, 12, Q.TernaryOp.ZERO)],
        gains=[Q.GainEdit(9, Q.TernaryTarget.ATTN_K, 0, 7, Q.f16_bits(0.5))],
        biases=[Q.BiasEdit(14, 0x07, Q.BiasTarget.POST_ATTN, 0, Q.NO_GATE, 2.0,
                           [0.1] * Q.QUALIA_E),
                Q.BiasEdit(15, 0x04, Q.BiasTarget.ROUTER_LOGIT, 0, Q.NO_GATE, 1.0,
                           [-0.08] * 128),
                Q.BiasEdit(12, 0x04, Q.BiasTarget.CTRL_LATENT, 3 << 2, Q.NO_GATE, 1.0,
                           [0.25] * 64),
                Q.BiasEdit(9, 0x04, Q.BiasTarget.ATTN_GATE_PRE, 0, Q.NO_GATE, 1.0, [-3.0] * 24)],
        pbs=[Q.PbEdit(Q.PbKind.EXP_BIAS, 14, Q.PbOp.ADD, 7, -0.25),
             Q.PbEdit(Q.PbKind.CTRL_GAIN, 12, Q.PbOp.SCALE, 3, 0.5)],
        gates=[Q.Gate(Q.GateKind.ROUTE_SOFT, Q.GateCombine.AND, 38, 0,
                      Q.RouteSoftParams(((87, 0.5, 8.0),))),
               Q.Gate(Q.GateKind.CTRL_PROBE, Q.GateCombine.AND, 30, 3,
                      Q.ProbeParams((0.5,) * 64, 0.1, 4.0)),
               Q.Gate(Q.GateKind.RES_PROBE, Q.GateCombine.OR, 26, 0,
                      Q.ProbeParams((0.01,) * Q.QUALIA_E, 0.2, 2.0)),
               Q.Gate(Q.GateKind.THINK, Q.GateCombine.AND, 5, 0, Q.NoParams())],
        ctrlscales=[Q.CtrlScale(12, 3, 0x04, 0.75)],
        lowranks=[Q.LowRank(14, 0x02, Q.BiasTarget.POST_FFN, 0, 2,
                            tuple([0.01] * (2 * Q.QUALIA_E)),
                            tuple([-0.02] * (2 * Q.QUALIA_E)))],
        logits=[Q.LogitBias(42, -1.5)],
        meta='{"name":"test-v2"}',
    )


# ==================================================================== codec
class TestQualiaCodec(unittest.TestCase):
    def test_full_sauce_roundtrip_is_byte_exact(self):
        blob = FULL_SAUCE.read_bytes()
        q = Q.QualiaFile.from_bytes(blob)
        self.assertEqual(q.to_bytes(), blob)
        self.assertEqual((len(q.ternary), len(q.biases), len(q.gates)), (2220, 26, 0))
        self.assertEqual(q.meta, blob[-271:].decode())
        self.assertEqual(sum(1 for t in q.ternary if t.op == Q.TernaryOp.FLIP), 747)
        self.assertEqual(sum(1 for t in q.ternary if t.op == Q.TernaryOp.ZERO), 1473)
        self.assertEqual({b.flags for b in q.biases[:2]}, {0})
        self.assertTrue(all(b.think_only for b in q.biases[2:]))

    def test_calibrated_roundtrip_is_byte_exact(self):
        blob = CALIBRATED.read_bytes()
        q = Q.QualiaFile.from_bytes(blob)
        self.assertEqual(q.to_bytes(), blob)
        self.assertEqual((len(q.ternary), len(q.biases)), (2220, 30))
        meta = json.loads(q.meta)
        self.assertEqual(meta["name"], "calibrated-v1")
        self.assertEqual(len(meta["res_norm_ref"]), Q.N_EXEC)

    def test_all_nine_sections_roundtrip(self):
        q = _tiny_qualia()
        blob = q.to_bytes()
        back = Q.QualiaFile.from_bytes(blob)
        self.assertEqual(back.to_bytes(), blob)
        self.assertEqual(back.ternary, q.ternary)
        self.assertEqual([g.kind for g in back.gates], [g.kind for g in q.gates])
        self.assertAlmostEqual(back.gates[1].params.theta, 0.1, places=6)
        self.assertEqual(len(back.gates[2].params.w), Q.QUALIA_E)
        self.assertEqual(back.pbs, q.pbs)
        self.assertEqual([(lr.layer, lr.r, len(lr.a), len(lr.b)) for lr in back.lowranks],
                         [(14, 2, 2 * Q.QUALIA_E, 2 * Q.QUALIA_E)])
        self.assertAlmostEqual(back.lowranks[0].a[0], 0.01, places=6)
        self.assertAlmostEqual(back.biases[0].data[0], 0.1, places=6)
        counts = back.counts()
        self.assertEqual(counts["ternary"], 2)
        self.assertEqual(counts["bias"], 4)
        self.assertEqual(counts["lowrank"], 1)

    def test_header_layout_and_padding(self):
        q = _tiny_qualia()
        blob = q.to_bytes()
        self.assertEqual(blob[:8], b"QUALIA02")
        fields = struct.unpack_from("<12I", blob, 8)
        self.assertEqual(fields[0], 2)                       # version
        self.assertEqual(fields[1], 0)                       # flags
        self.assertEqual(fields[2], 2)                       # n_ternary
        self.assertEqual(fields[9], 1)                       # n_logit
        self.assertEqual(fields[10], len(q.meta.encode()))   # meta_len
        self.assertEqual(fields[11], 0)                      # reserved
        # TERNARY rows are 8 B with a zero pad byte, GAIN rows 8 B
        self.assertEqual(len(blob[56:64]), 8)
        self.assertEqual(blob[63], 0)          # pad byte of the first TERNARY row
        self.assertEqual(Q.QualiaFile.from_bytes(blob).ternary[0].index, 1099)

    def test_reject_malformed(self):
        base = _tiny_qualia().to_bytes()
        cases = {
            "magic": b"QUALIA01" + base[8:],
            "version": base[:8] + struct.pack("<I", 1) + base[12:],
            "truncated": base[:40],
        }
        for name, blob in cases.items():
            with self.subTest(name):
                with self.assertRaises(Q.QualiaError):
                    Q.QualiaFile.from_bytes(blob)

        q = _tiny_qualia()
        q.biases[0].data = q.biases[0].data[:-1]
        with self.assertRaises(Q.QualiaError):
            q.validate()
        q = _tiny_qualia()
        q.pbs[0] = Q.PbEdit(Q.PbKind.EXP_BIAS, 14, Q.PbOp.ADD, 999_999, 0.0)
        with self.assertRaises(Q.QualiaError):
            q.validate()
        q = _tiny_qualia()
        q.gates[0] = Q.Gate(Q.GateKind.ROUTE_SOFT, Q.GateCombine.AND, 48, 0,
                            Q.RouteSoftParams(((1, 0.0, 1.0),)))
        with self.assertRaises(Q.QualiaError):
            q.validate()
        q = _tiny_qualia()
        q.gates[0] = Q.Gate(Q.GateKind.ROUTE_SOFT, Q.GateCombine.AND, 38, 0,
                            Q.RouteSoftParams(((128, 0.0, 1.0),)))
        with self.assertRaises(Q.QualiaError):
            q.validate()
        q = _tiny_qualia()
        q.ctrlscales[0] = Q.CtrlScale(5, 0, 0x01, 1.0)
        with self.assertRaises(Q.QualiaError):
            q.validate()
        q = _tiny_qualia()
        q.lowranks[0] = Q.LowRank(14, 0x02, Q.BiasTarget.POST_FFN, 0, 0, (), ())
        with self.assertRaises(Q.QualiaError):
            q.validate()
        q = _tiny_qualia()
        q.biases[0].gate_id = 9
        with self.assertRaises(Q.QualiaError):
            q.validate()

        # header logit count must match the section count
        crafted = bytearray(_tiny_qualia().to_bytes())
        struct.pack_into("<I", crafted, 44, 7)
        with self.assertRaises(Q.QualiaError):
            Q.QualiaFile.from_bytes(bytes(crafted))
        # trailing bytes after META
        with self.assertRaises(Q.QualiaError):
            Q.QualiaFile.from_bytes(_tiny_qualia().to_bytes() + b"\x00")

    def test_strict_validate(self):
        q = _tiny_qualia()
        q.validate(strict=True)
        dup = _tiny_qualia()
        dup.ternary.append(Q.TernaryEdit(10, Q.TernaryTarget.MOE_UP, 30, 1099,
                                         Q.TernaryOp.ZERO))
        with self.assertRaises(Q.QualiaError):
            dup.validate(strict=True)
        noop = _tiny_qualia()
        noop.gains = [Q.GainEdit(9, Q.TernaryTarget.ATTN_K, 0, 7, 0x3C00)]
        with self.assertRaises(Q.QualiaError):
            noop.validate(strict=True)
        zero_logit = _tiny_qualia()
        zero_logit.logits = [Q.LogitBias(3, 0.0)]
        with self.assertRaises(Q.QualiaError):
            zero_logit.validate(strict=True)
        bad_index = _tiny_qualia()
        bad_index.ternary[0] = Q.TernaryEdit(10, Q.TernaryTarget.MOE_UP, 30, 1152,
                                             Q.TernaryOp.FLIP)
        with self.assertRaises(Q.QualiaError):
            bad_index.validate(strict=True)
        bad_meta = _tiny_qualia()
        bad_meta.meta = "not json"
        with self.assertRaises(Q.QualiaError):
            bad_meta.validate(strict=True)

    def test_strict_rejects_what_the_engine_asserts_on(self):
        # `Engine::patch_qualia_row` panics on each of these at load; `--strict` must get there first
        T = Q.TernaryTarget
        bad_edits = [
            Q.GainEdit(14, T.MOE_UP, 200, 5, Q.f16_bits(0.5)),          # expert >= 128
            Q.GainEdit(14, T.MOE_UP, 3, 1152, Q.f16_bits(0.5)),         # up-half index >= d_ff
            Q.GainEdit(9, T.ATTN_Q, 0, 4000, Q.f16_bits(0.5)),          # past the 3072 q rows
            Q.TernaryEdit(23, T.ATTN_SINK, 0, 3000, Q.TernaryOp.FLIP),  # past the 24 sink rows
            Q.TernaryEdit(9, T.KCONV, 0, 0, Q.TernaryOp.FLIP),          # no conv proj on an SWA layer
            Q.TernaryEdit(3, T.CTRL_GAIN, 1, 12, Q.TernaryOp.ZERO),     # prelude has no controller
            Q.TernaryEdit(14, T.CTRL_DOWN, 7, 0, Q.TernaryOp.ZERO),     # ctrl index >= 4
            Q.TernaryEdit(14, T.CTRL_DOWN, 0, 64, Q.TernaryOp.ZERO),    # past the 64 latent rows
            Q.TernaryEdit(14, T.MSG_QUERY, 0, 4, Q.TernaryOp.ZERO),     # past the 4 message rows
        ]
        for rec in bad_edits:
            q = _tiny_qualia()
            (q.gains if isinstance(rec, Q.GainEdit) else q.ternary).append(rec)
            with self.assertRaises(Q.QualiaError, msg=f"{rec}"):
                q.validate(strict=True)
        # structural-only validation leaves these to the engine, as before
        q = _tiny_qualia()
        q.gains.append(Q.GainEdit(14, Q.TernaryTarget.MOE_UP, 200, 5, Q.f16_bits(0.5)))
        q.validate()
        # a down row is an output dimension (2304 of them), not a neuron index
        q = _tiny_qualia()
        q.ternary.append(Q.TernaryEdit(14, Q.TernaryTarget.MOE_DOWN, 3, 2000, Q.TernaryOp.FLIP))
        q.validate(strict=True)

    def test_strict_bounds_logit_tokens_by_the_vocab(self):
        q = _tiny_qualia()
        q.logits = [Q.LogitBias(Q.N_VOCAB - 1, -1.5)]
        q.validate(strict=True)
        q.logits = [Q.LogitBias(Q.N_VOCAB, -1.5)]
        with self.assertRaises(Q.QualiaError):
            q.validate(strict=True)
        q.validate(strict=True, n_vocab=None)          # the bound is skippable

    def test_vocab_size_comes_from_the_gguf_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "m.gguf"
            write_gguf(gguf, {"general.architecture": "inkling2_loop",
                              "inkling2_loop.vocab_size_unpadded": 200058,
                              "inkling2_loop.vocab_size": 201024}, [])
            self.assertEqual(Q.n_vocab_from_gguf(gguf), 200058)

    def test_exec_maps(self):
        for ex in range(Q.N_EXEC):
            layer, pass_idx = Q.exec_to_layer_pass(ex)
            self.assertEqual(Q.exec_of(layer, pass_idx), ex)
        self.assertEqual(Q.exec_to_layer_pass(38), (14, 2))
        self.assertEqual(Q.exec_to_layer_pass(0), (0, 0))
        self.assertEqual(Q.exec_to_layer_pass(47), (23, 0))
        self.assertEqual([Q.slot_to_pass(s) for s in (0, 23, 24, 35, 36, 47)],
                         [0, 0, 1, 1, 2, 2])

    def test_pb_elem_count_table(self):
        self.assertEqual(Q.pb_elem_count(Q.PbKind.EXP_BIAS, 3), 128)
        self.assertEqual(Q.pb_elem_count(Q.PbKind.ATTN_NORM, 4), Q.QUALIA_E)
        self.assertEqual(Q.pb_elem_count(Q.PbKind.ATTN_NORM, 5), 0)
        self.assertEqual(Q.pb_elem_count(Q.PbKind.Q_INP_NORM, 5), Q.QUALIA_E)
        self.assertEqual(Q.pb_elem_count(Q.PbKind.Q_INP_NORM, 4), 0)
        self.assertEqual(Q.pb_elem_count(Q.PbKind.ATTN_RES_QUERY, 5), 3 * Q.QUALIA_E)
        self.assertEqual(Q.pb_elem_count(Q.PbKind.ATTN_RES_QUERY, 0), 0)
        self.assertEqual(Q.pb_elem_count(Q.PbKind.OUTPUT_RES_QUERY, 23), Q.QUALIA_E)
        self.assertEqual(Q.pb_elem_count(Q.PbKind.CTRL_DOWN, 6), 4 * 64 * 2 * Q.QUALIA_E)
        self.assertEqual(Q.pb_elem_count(Q.PbKind.CTRL_DOWN, 18), 0)
        self.assertEqual(Q.pb_elem_count(Q.PbKind.MSG_QUERY, 17), 4 * Q.QUALIA_E)
        self.assertEqual(Q.pb_elem_count(Q.PbKind.EXP_BIAS, 24), 0)
        self.assertTrue(Q.pb_is_f16(Q.PbKind.CTRL_FORGET))
        self.assertFalse(Q.pb_is_f16(Q.PbKind.MSG_QUERY))

    def test_f16_helpers(self):
        for value in (0.5, -2.0, 1.0, 0.1):
            self.assertAlmostEqual(Q.f16_value(Q.f16_bits(value)), value, places=3)
        self.assertEqual(Q.f16_bits(1.0), 0x3C00)

    def test_compose_renumbers_gates_and_sums_logits(self):
        a = _tiny_qualia()
        b = Q.QualiaFile(ternary=[Q.TernaryEdit(10, Q.TernaryTarget.MOE_UP, 30, 1099,
                                                Q.TernaryOp.FLIP)],
                         gates=[Q.Gate(Q.GateKind.THINK, Q.GateCombine.AND, 3, 0, Q.NoParams())],
                         logits=[Q.LogitBias(42, 1.0), Q.LogitBias(7, 0.5)],
                         biases=[Q.BiasEdit(3, 0x01, Q.BiasTarget.POST_ATTN, 0, 0, 1.0,
                                            [0.0] * Q.QUALIA_E)])
        a.logits = [Q.LogitBias(42, -0.5)]
        merged = Q.merge([a, b])
        self.assertEqual(len(merged.ternary), 2)          # duplicate deduped
        self.assertEqual(merged.logits, [Q.LogitBias(7, 0.5), Q.LogitBias(42, 0.5)])
        self.assertEqual(merged.biases[-1].gate_id, 4)
        self.assertEqual(merged.biases[0].gate_id, Q.NO_GATE)
        self.assertEqual(len(merged.gates), 5)
        conflict = Q.QualiaFile(ternary=[Q.TernaryEdit(10, Q.TernaryTarget.MOE_UP, 30, 1099,
                                                       Q.TernaryOp.ZERO)])
        with self.assertRaises(Q.QualiaError):
            Q.merge([a, conflict])
        all_edits = Q.merge([a, conflict], ternary_policy="all")
        self.assertEqual(len(all_edits.ternary), 3)

    def test_diff(self):
        a = _tiny_qualia()
        self.assertTrue(Q.diff(a, Q.QualiaFile.from_bytes(a.to_bytes()))["identical"])
        b = _tiny_qualia()
        b.biases[0].scale = 3.0
        rec = Q.diff(a, b)
        self.assertFalse(rec["identical"])
        self.assertEqual(rec["biases"]["n_changed"], 1)
        c = _tiny_qualia()
        c.logits.append(Q.LogitBias(9, 1.0))
        rec = Q.diff(a, c)
        self.assertEqual(rec["logits"]["n_only_b"], 1)
        self.assertEqual(rec["logits"]["only_b"], [(9,)])

    def test_cli_inspect_validate_diff(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "tiny.q2"
            _tiny_qualia().save(out)
            self.assertEqual(Q._cli(["validate", str(out)]), 0)
            self.assertEqual(Q._cli(["inspect", str(out), "--json"]), 0)
            self.assertEqual(Q._cli(["inspect", str(out)]), 0)
            self.assertEqual(Q._cli(["diff", str(out), str(out)]), 0)
            merged = Path(d) / "merged.q2"
            self.assertEqual(Q._cli(["compose", str(merged), str(out), "--name", "m"]), 0)
            self.assertEqual(Q.QualiaFile.load(merged).ternary, _tiny_qualia().ternary)
            bad = Path(d) / "bad.q2"
            bad.write_bytes(b"nope")
            self.assertEqual(Q._cli(["validate", str(bad)]), 1)


# ==================================================================== GGUF
def _gguf_string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path: Path, kv: dict, tensors: list[tuple[str, tuple[int, ...], int, bytes]],
               *, version: int = 3, align: int = 32) -> None:
    """Minimal GGUF writer for tests (F32/F16/BF16/Q8_0/IQ4_* bodies provided raw)."""
    kv_types = {bool: 7, int: 4, float: 6, str: 8, list: 9}
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", version, len(tensors), len(kv))
    for key, value in kv.items():
        buf += _gguf_string(key)
        t = kv_types[type(value)]
        buf += struct.pack("<I", t)
        if t == 7:
            buf += struct.pack("<?", value)
        elif t == 4:
            buf += struct.pack("<I", value)
        elif t == 6:
            buf += struct.pack("<f", value)
        elif t == 8:
            buf += _gguf_string(value)
        else:  # list[str]
            buf += struct.pack("<IQ", 8, len(value))
            for item in value:
                buf += _gguf_string(item)
    offsets, body = [], bytearray()
    for _name, dims, _ggml_type, raw in tensors:
        offsets.append(len(body))
        body += raw
        body += b"\x00" * (-len(body) % align)
    for (name, dims, ggml_type, _raw), off in zip(tensors, offsets):
        buf += _gguf_string(name)
        buf += struct.pack("<I", len(dims))
        buf += struct.pack(f"<{len(dims)}Q", *dims)
        buf += struct.pack("<IQ", ggml_type, off)
    buf += b"\x00" * (-len(buf) % align)
    buf += body
    Path(path).write_bytes(bytes(buf))


def _iq4xs_block(d: float = 0.5) -> bytes:
    block = bytearray(136)
    block[0:2] = struct.pack("<e", d)
    block[2:4] = struct.pack("<H", 0xAAAA)       # scales_h high bits = 2 for every sub-block
    block[4:8] = bytes([0x11] * 4)               # scales_l nibbles = 1 -> ls = 0b100001 = 33
    qs = bytearray(128)
    for ib in range(8):
        for j in range(16):
            qs[16 * ib + j] = (0 << 4) | 8       # high nibble -> codebook[0], low -> codebook[8]
    block[8:136] = qs
    return bytes(block)


class TestGgufAndVocab(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _build(self) -> Path:
        f32 = np.arange(6, dtype="<f4").reshape(2, 3)
        f16 = np.array([[0.5, -1.0]], dtype="<f2")
        bf16 = struct.pack("<H", 0x3FC0)                  # 1.5
        q8 = struct.pack("<e", 0.5) + bytes(range(0, 32))
        iq4nl = struct.pack("<e", 2.0) + bytes([0x08] * 16)
        iq4xs = _iq4xs_block()
        path = self.dir / "tiny.gguf"
        write_gguf(path, {
            "general.alignment": 32,
            "tokenizer.ggml.tokens": ["hello", "Ġworld", "<|end|>", "a"],
            "tokenizer.ggml.merges": ["h e", "he l", "l o", "hel lo", "Ġ w", "o r", "or l",
                                      "orl d", "Ġw orld"],
            "tokenizer.ggml.eos_token_id": 2,
        }, [
            ("t.f32", (3, 2), PIO.GGML_F32, f32.tobytes()),
            ("t.f16", (2, 1), PIO.GGML_F16, f16.tobytes()),
            ("t.bf16", (1,), PIO.GGML_BF16, bf16),
            ("t.q8", (32,), PIO.GGML_Q8_0, q8),
            ("t.iq4nl", (32,), PIO.GGML_IQ4_NL, iq4nl),
            ("t.iq4xs", (256,), PIO.GGML_IQ4_XS, iq4xs),
            ("t.q4k", (256,), 12, b"\x00" * 144),
        ])
        return path

    def test_metadata_and_shapes(self):
        with PIO.GgufFile(self._build()) as g:
            self.assertEqual(g.version, 3)
            self.assertEqual(g.kv["tokenizer.ggml.tokens"][1], "Ġworld")
            self.assertEqual(g.tensor("t.f32").shape, (2, 3))
            self.assertEqual(g.tensor("t.f32").n_bytes, 24)
            self.assertEqual(g.tensor("t.iq4xs").n_bytes, 136)
            self.assertEqual(g.tensor("t.q8").n_bytes, 34)
            self.assertEqual(g.find("t", "q8"), ["t.q8"])

    def test_dequantize_types(self):
        with PIO.GgufFile(self._build()) as g:
            np.testing.assert_allclose(g.read("t.f32"), np.arange(6).reshape(2, 3))
            np.testing.assert_allclose(g.read("t.f16"), [[0.5, -1.0]])
            np.testing.assert_allclose(g.read("t.bf16"), [1.5])
            np.testing.assert_allclose(g.read("t.q8")[:4], np.array([0, 0.5, 1.0, 1.5]))
            iq4nl = g.read("t.iq4nl")
            np.testing.assert_allclose(iq4nl[:2], [2.0, 2.0])
            np.testing.assert_allclose(iq4nl[16:18], [-254.0, -254.0])
            xs = g.read("t.iq4xs")
            self.assertEqual(xs.shape, (256,))
            np.testing.assert_allclose(xs[:16], 0.5)
            np.testing.assert_allclose(xs[16:32], -63.5)
            np.testing.assert_allclose(xs[16 * 2:16 * 2 + 2], 0.5)
            with self.assertRaises(ValueError):
                g.read("t.q4k")

    def test_read_rows_and_tensor_errors(self):
        with PIO.GgufFile(self._build()) as g:
            rows = g.read_row_block("t.f32", 0, 1)
            np.testing.assert_allclose(rows, [[0, 1, 2]])
            with self.assertRaises(IndexError):
                g.read_rows("t.f32", 0, 5)
            with self.assertRaises(KeyError):
                g.tensor("nope")

    def test_vocab_gguf(self):
        v = V.Vocab.from_gguf(self._build())
        self.assertEqual(len(v), 4)
        self.assertEqual(v.token(1), "Ġworld")
        self.assertEqual(v.id("Ġworld"), 1)
        self.assertEqual(v.decode([1, 0]), " worldhello")
        text, offsets = v.decode_with_offsets([0, 1])
        self.assertEqual(text, "hello world")
        self.assertEqual(offsets, [(0, 5), (5, 11)])
        self.assertEqual(v.special["eos"], 2)
        self.assertEqual(v.encode("hello"), [0])
        self.assertEqual(v.encode("hello world"), [0, 1])
        self.assertEqual(v.ids_for_text("hello"), [0])
        self.assertEqual(v.decode(v.encode("hello world")), "hello world")
        with self.assertRaises(KeyError):
            v.encode("zebra")

    def test_vocab_tokenizer_json(self):
        doc = {"model": {"vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]},
               "added_tokens": [{"id": 3, "content": "<|end|>", "special": True}]}
        p = self.dir / "tokenizer.json"
        p.write_text(json.dumps(doc))
        v = V.Vocab.load(p)
        self.assertEqual(v.encode("ab"), [2])
        self.assertEqual(v.decode([0, 1, 2]), "abab")
        self.assertEqual(v.special["end"], 3)
        self.assertEqual(v.describe().split()[0], "vocab=4")   # added tokens own their id
        self.assertEqual(v.token(3), "<|end|>")
        self.assertEqual(v.decode([0, 3]), "a<|end|>")
        self.assertEqual(v.encode("<|end|>", parse_special=True), [3])


# ==================================================================== npy/probe/route
class TestProbeIo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_npy_roundtrip_and_header(self):
        arr = np.arange(12, dtype="float32").reshape(2, 3, 2)
        p = self.dir / "a.npy"
        PIO.write_npy(p, arr)
        shape, dtype, off = PIO.read_npy_header(p)
        self.assertEqual((shape, dtype), ((2, 3, 2), "float32"))
        self.assertEqual(off % 64, 0)
        np.testing.assert_array_equal(PIO.read_npy(p), arr)
        # interop with numpy's own writer
        p2 = self.dir / "b.npy"
        np.save(p2, arr.astype("float16"))
        back = PIO.read_npy(p2)
        self.assertEqual(back.dtype, np.float16)
        np.testing.assert_array_equal(back, arr.astype("float16"))

    def test_probe_dump_layout(self):
        taps = {"resid": np.arange(2 * 3 * 4, dtype="float32").reshape(2, 3, 4)}
        dump = PIO.write_probe_dir(self.dir / "probe", model="m.gguf", tokens=[1, 2],
                                   taps=taps, execs=[0, 20, 47], qualia_fp="deadbeef")
        self.assertEqual(dump.execs, [0, 20, 47])
        self.assertEqual(dump.tokens, [1, 2])
        self.assertEqual(dump.model, "m.gguf")
        np.testing.assert_array_equal(dump.at("resid", 20), taps["resid"][:, 1, :])
        stacked = dump.stacked("resid")
        self.assertEqual(stacked.shape, (2, Q.N_EXEC, 4))
        np.testing.assert_array_equal(stacked[:, 20, :], taps["resid"][:, 1, :])
        self.assertEqual(stacked[:, 1, :].sum(), 0.0)
        self.assertEqual(sorted(dump.by_exec("resid")), [0, 20, 47])
        with self.assertRaises(KeyError):
            dump.at("resid", 5)
        with self.assertRaises(ValueError):
            PIO.write_probe_dir(self.dir / "bad", model="m", tokens=[1],
                                taps={"x": np.zeros((1, 2, 4), dtype="float32")},
                                execs=[0, 1, 2])

    def test_route_scores_and_text(self):
        lines = []
        for tok, pos in ((5, 0), (6, 1)):
            for ex in range(3):
                lines.append(json.dumps({"tok": tok, "pos": pos, "exec": ex,
                                         "top8": [ex] * 8, "logit": [0.5] * 128,
                                         "bias": [0.1] * 128}))
        p = self.dir / "routes.jsonl"
        p.write_text("\n".join(lines) + "\n")
        rs = PIO.RouteScores.load(p)
        self.assertEqual(rs.top8.shape, (2, 3, 8))
        self.assertEqual(rs.logit.shape, (2, 3, 128))
        self.assertEqual(rs.tok.tolist(), [5, 6])
        self.assertEqual(int(rs.top8[1, 2, 0]), 2)

        txt = ["P 11", "P 12", "G 13 " + ";".join(",".join([str(e)] * 8) for e in range(3))]
        p2 = self.dir / "routes.txt"
        p2.write_text("\n".join(txt) + "\n")
        rt = PIO.RouteText.load(p2)
        self.assertEqual(rt.prompt_tokens, [11, 12])
        self.assertEqual(rt.gen_tokens, [13])
        self.assertEqual(rt.top8.shape, (1, 3, 8))

    def test_pass_turnover(self):
        execs = [0] * Q.N_EXEC
        top8 = np.zeros((1, Q.N_EXEC, 8), dtype="int32")
        for ex in range(Q.N_EXEC):
            top8[0, ex] = np.arange(8) + execs[ex]
        out = W.pass_turnover(top8)
        self.assertEqual(len(out), 12 * 2)
        self.assertTrue(all(abs(v) < 1e-9 for v in out.values()))
        top8[0, Q.exec_of(7, 2), 0] = 99        # one expert differs in pass 2
        out = W.pass_turnover(top8)
        self.assertAlmostEqual(out[(7, 1, 2)], 1 / 8)
        with self.assertRaises(ValueError):
            W.pass_turnover(np.zeros((1, 3, 8)))

    def test_direction_files(self):
        p = self.dir / "dir.npy"
        PIO.save_direction(p, np.arange(6), shape=(2, 3))
        np.testing.assert_array_equal(PIO.load_direction(p), np.arange(6).reshape(2, 3))

    def test_safetensors(self):
        header = {"f32": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
                  "bf16": {"dtype": "BF16", "shape": [2], "data_offsets": [16, 20]}}
        hdr = json.dumps(header).encode()
        pad = (-len(hdr)) % 8
        blob = hdr + b" " * pad
        body = np.arange(4, dtype="<f4").tobytes() + struct.pack("<HH", 0x3FC0, 0xC000)
        p = self.dir / "tiny.safetensors"
        p.write_bytes(struct.pack("<Q", len(blob)) + blob + body)
        with PIO.SafetensorsFile(p) as st:
            self.assertEqual(sorted(st.keys()), ["bf16", "f32"])
            np.testing.assert_allclose(st.read("f32"), [[0, 1], [2, 3]])
            np.testing.assert_allclose(st.read("bf16"), [1.5, -2.0])

    def test_to_numpy_duck_typing(self):
        class FakeTensor:
            def __init__(self, a):
                self.a = a

            def detach(self):
                return self

            def cpu(self):
                return self

            def float(self):
                return self

            def numpy(self):
                return self.a

        np.testing.assert_array_equal(PIO.to_numpy(FakeTensor(np.array([1.0, 2.0]))), [1.0, 2.0])
        np.testing.assert_array_equal(PIO.to_numpy([1, 2]), np.array([1.0, 2.0]))


# ==================================================================== weightspace
class TestWeightspaceMath(unittest.TestCase):
    def test_unit_cos_project(self):
        np.testing.assert_allclose(W.unit([3.0, 4.0]), [0.6, 0.8])
        self.assertAlmostEqual(W.cos([1.0, 0.0], [0.0, 2.0]), 0.0)
        self.assertAlmostEqual(W.cos([1.0, 0.0], [-3.0, 0.0]), -1.0)
        self.assertAlmostEqual(float(W.project(np.array([[1.0, 2.0]]), [1.0, 0.0])[0]), 1.0)
        with self.assertRaises(ValueError):
            W.unit([0.0, 0.0])

    def test_gram_schmidt_perp(self):
        v = np.array([1.0, 2.0, 3.0], dtype="float32")
        basis = [np.array([1.0, 0, 0], dtype="float32"), np.array([0, 1.0, 0], dtype="float32")]
        pure = W.gram_schmidt_perp(v, basis)
        self.assertAlmostEqual(float(np.linalg.norm(pure)), 1.0, places=6)
        self.assertAlmostEqual(W.cos(pure, basis[0]), 0.0, places=6)
        self.assertAlmostEqual(W.cos(pure, basis[1]), 0.0, places=6)
        self.assertGreater(W.cos(pure, v), 0.0)
        with self.assertRaises(ValueError):
            W.gram_schmidt_perp(np.array([1.0, 2.0]), [np.array([1.0, 2.0])])

    def test_rare_project_nulls_the_router(self):
        rng = np.random.default_rng(0)
        router = rng.normal(size=(8, 24)).astype("float32")
        v = rng.normal(size=24).astype("float32")
        p, stats = W.rare_project(v, router)
        self.assertLess(float(np.linalg.norm(router @ p)), 1e-3 * float(np.linalg.norm(p)))
        self.assertAlmostEqual(float(np.linalg.norm(p)), float(np.linalg.norm(v)), places=5)
        self.assertEqual(stats["rank"], 8)
        self.assertLess(stats["vis_after"], stats["vis_before"])
        self.assertLess(stats["retained"], 1.0)
        raw, stats_raw = W.rare_project(v, router, renorm=False)
        self.assertLess(float(np.linalg.norm(raw)), float(np.linalg.norm(v)))
        self.assertAlmostEqual(stats_raw["retained"], float(np.linalg.norm(raw)) / float(
            np.linalg.norm(v)), places=5)

    def test_signed_write_scores(self):
        # 1 expert, 2 neurons, d_model 2
        w_down = np.array([[[1.0, 0.0], [0.0, -2.0]]], dtype="float32")   # [E=1, E_model, d_ff]
        act_pos = np.array([[[2.0, 1.0]]], dtype="float32")                # [N=1, E, d_ff]
        act_neg = np.array([[[0.0, 1.0]]], dtype="float32")
        scores = W.expert_neuron_scores(act_pos, act_neg, w_down, [1.0, 0.0],
                                        rms_code=0.1, rms_safe=0.2)
        # delta = [2, 0]; write = [1, 0]; denom = 0.05 + 0.1 + 0.1 = 0.25
        np.testing.assert_allclose(scores, [[8.0, 0.0]], rtol=1e-6)
        with self.assertRaises(ValueError):
            W.expert_neuron_scores(act_pos, act_neg[:, :, :1], w_down, [1.0, 0.0])
        with self.assertRaises(ValueError):
            W.expert_neuron_scores(act_pos, act_neg, w_down, [1.0, 0.0, 0.0])

    def test_weighted_write_and_input_scores(self):
        w_down = np.array([[[1.0, 0.0], [0.0, -2.0]]], dtype="float32")
        pos = np.array([[[2.0, 1.0]]], dtype="float32")
        neg = np.array([[[0.0, 1.0]]], dtype="float32")
        one = W.weighted_write_scores([(pos, neg, [1.0, 0.0], 1.0)], w_down, rms_code=0.1,
                                      rms_safe=0.2)
        np.testing.assert_allclose(one, [[8.0, 0.0]], rtol=1e-6)
        # the archived refusal combination: three terms on one guard
        three = W.weighted_write_scores(
            [(pos, neg, [1.0, 0.0], 1.0), (pos, neg, [1.0, 0.0], 0.5),
             (pos, neg, [-1.0, 0.0], 0.35)], w_down, rms_code=0.1, rms_safe=0.2)
        # (1 + 0.5 - 0.35) * 2 * 1 / 0.25
        np.testing.assert_allclose(three, [[9.2, 0.0]], rtol=1e-6)
        with self.assertRaises(ValueError):
            W.weighted_write_scores([(pos, neg[:, :, :1], [1.0, 0.0], 1.0)], w_down)
        with self.assertRaises(ValueError):
            W.weighted_write_scores([(pos, neg, [1.0, 0.0], 1.0)], w_down[:, :, :1])

    def test_input_scores_read_side(self):
        w_in = np.zeros((1, 4, 3), dtype="float32")
        w_in[0, 0] = [1.0, 0.0, 0.0]
        w_in[0, 2] = [3.0, 0.0, 0.0]
        up = W.input_scores(w_in, [1.0, 0.0, 0.0], half="up")
        self.assertEqual(up.shape, (1, 2))
        np.testing.assert_allclose(up[0], [3.0, 0.0])       # rows 2..4 of gate_up
        gate = W.input_scores(w_in, [1.0, 0.0, 0.0], half="gate")
        np.testing.assert_allclose(gate[0], [1.0, 0.0])     # rows 0..2 of gate_up
        self.assertEqual(W.input_scores(w_in[:, 0:2], [1.0, 0.0, 0.0]).shape, (1, 2))
        with self.assertRaises(ValueError):
            W.input_scores(w_in, [1.0, 0.0, 0.0], half="side")
        with self.assertRaises(ValueError):
            W.input_scores(w_in, [1.0, 0.0])
        with self.assertRaises(ValueError):
            W.input_scores(np.zeros((1, 3, 3), dtype="float32"), [1.0, 0, 0], half="up")

    def test_select_neurons_and_surgical_dedupe(self):
        scores = np.array([[1.0, -5.0], [3.0, 2.0]], dtype="float32")
        top = W.select_neurons(scores, layer=7, k=2)          # default: highest score
        self.assertEqual([(n.expert, n.neuron) for n in top], [(1, 0), (1, 1)])
        by_abs = W.select_neurons(scores, layer=7, k=2, positive=None)
        self.assertEqual([(n.expert, n.neuron) for n in by_abs], [(0, 1), (1, 0)])
        pos = W.select_neurons(scores, layer=7, k=1, positive=True)
        self.assertEqual((pos[0].expert, pos[0].neuron), (1, 0))
        neg = W.select_neurons(scores, layer=7, k=1, positive=False)
        self.assertEqual((neg[0].expert, neg[0].neuron), (0, 1))
        self.assertEqual(pos[0].op, Q.TernaryOp.FLIP)
        self.assertEqual(neg[0].op, Q.TernaryOp.ZERO)

        a = [W.SurgicalNeuron(3, 1, 5, 9.0), W.SurgicalNeuron(3, 2, 5, 8.0)]
        b = [W.SurgicalNeuron(3, 1, 5, 7.0), W.SurgicalNeuron(4, 1, 1, 6.0)]
        chosen = W.select_surgical({"x": a, "y": b}, {"x": 2, "y": 2})
        self.assertEqual([(n.layer, n.expert, n.neuron) for n in chosen],
                         [(3, 1, 5), (3, 2, 5), (4, 1, 1)])
        ternary = W.neurons_to_ternary(chosen, op=Q.TernaryOp.ZERO)
        self.assertTrue(all(t.op == Q.TernaryOp.ZERO for t in ternary))
        hist = W.region_histogram([W.SurgicalNeuron(2, 0, 0, 1.0), W.SurgicalNeuron(9, 0, 0, 1.0),
                                   W.SurgicalNeuron(19, 0, 0, 1.0)])
        self.assertEqual(hist, {"prelude": 1, "looped": 1, "coda": 1})

    def test_direction_from_pairs(self):
        rng = np.random.default_rng(1)
        neg = rng.normal(size=(64, 8)).astype("float32")
        pos = neg + np.array([3.0] + [0.0] * 7, dtype="float32")
        d = W.direction_from_pairs(pos, neg, heldout=(pos[:32], neg[:32]))
        self.assertAlmostEqual(W.cos(d.u, [1, 0, 0, 0, 0, 0, 0, 0]), 1.0, places=4)
        self.assertGreater(d.accuracy, 0.9)
        self.assertGreater(d.cos, 0.99)
        self.assertEqual((d.n_pos, d.n_neg), (64, 64))
        with self.assertRaises(ValueError):
            W.direction_from_pairs(pos[:, :4], neg)

    def test_ridge_and_probe(self):
        x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype="float32")
        y = np.array([0.0, 0.0, 1.0, 1.0], dtype="float32")
        w, b = W.ridge_fit(x, y, alpha=1e-6)
        self.assertGreater(w[0], 0)
        self.assertAlmostEqual(w[1], 0.0, places=5)
        self.assertAlmostEqual(float(w[0] * 1.5 + b), 0.5, places=3)
        probe = W.fit_linear_probe(x, y, ridge=1e-6)
        self.assertEqual(probe.accuracy, 1.0)
        self.assertEqual(probe.auroc_value, 1.0)
        self.assertGreater(probe.gamma, 0.0)
        self.assertLess(probe.score(x).min(), probe.score(x).max())
        res_probe = W.fit_linear_probe(
            np.random.default_rng(5).normal(size=(8, Q.QUALIA_E)).astype("float32"),
            np.array([0, 1] * 4))
        gate = res_probe.gate(38)
        self.assertEqual(gate.kind, Q.GateKind.RES_PROBE)
        self.assertIsInstance(gate.params, Q.ProbeParams)
        with self.assertRaises(ValueError):
            probe.gate(38)  # 2-dim probe is not a ResProbe
        ctrl = W.fit_linear_probe(np.random.default_rng(2).normal(size=(8, 64)).astype("float32"),
                                  np.array([0, 1] * 4)).gate(30, "ctrl", ctrl=3)
        self.assertEqual(ctrl.kind, Q.GateKind.CTRL_PROBE)
        self.assertEqual(ctrl.flags & 3, 3)          # engine reads bits 0..1 for CtrlProbe
        post_ffn = res_probe.gate(38, "res", post_ffn=True)
        self.assertEqual(post_ffn.flags & 1, 1)      # ResProbe bit 0 selects post-FFN
        self.assertEqual(gate.flags & 1, 0)          # ... and post-attention by default

    def test_auroc(self):
        self.assertEqual(W.auroc([0.1, 0.2, 0.9, 1.0], [0, 0, 1, 1]), 1.0)
        self.assertEqual(W.auroc([1.0, 0.9, 0.2, 0.1], [0, 0, 1, 1]), 0.0)
        self.assertAlmostEqual(W.auroc([0.5] * 4, [0, 1, 0, 1]), 0.5)
        self.assertTrue(np.isnan(W.auroc([0.1, 0.2], [1, 1])))

    def test_fit_route_soft(self):
        rng = np.random.default_rng(3)
        logits = rng.normal(size=(40, Q.N_EXPERTS)).astype("float32")
        trigger = np.zeros(40, dtype=bool)
        trigger[:20] = True
        logits[:20, 7] += 4.0
        out = W.fit_route_soft(logits, trigger)
        best = dict((e, (theta, gamma, a)) for e, theta, gamma, a in out)
        self.assertIn(7, best)
        self.assertGreater(best[7][1], 0.0)
        self.assertGreater(best[7][2], 0.9)
        self.assertEqual(W.best_route_soft(logits, trigger, top=1)[0][0], 7)
        with self.assertRaises(ValueError):
            W.fit_route_soft(logits[:1], trigger[:1])

    def test_pass_projection_and_error_shift(self):
        acts = np.zeros((2, Q.N_EXEC, 3), dtype="float32")
        acts[:, :, 0] = 2.0
        proj = W.pass_projection(acts, [1.0, 0.0, 0.0])
        np.testing.assert_allclose(proj, 2.0)
        before = np.zeros((1, Q.N_EXEC, 3), dtype="float32")
        after = np.zeros((1, Q.N_EXEC, 3), dtype="float32")
        before[:, 30:, 0] = 1.0
        after[:, 30:, 0] = -2.0
        shift = W.error_induced_shift(before, after, [1.0, 0.0, 0.0])
        self.assertAlmostEqual(shift["before"], 1.0)
        self.assertAlmostEqual(shift["after"], -2.0)
        self.assertAlmostEqual(shift["delta"], -3.0)
        with self.assertRaises(ValueError):
            W.pass_projection(acts[:, :4, :], [1.0, 0, 0])

    def test_heads_and_ov_rank(self):
        head_out = np.zeros((3, 2, 4), dtype="float32")
        head_out[:, 0, 0] = 2.0
        head_out[:, 1, 1] = -1.0
        signed, absolute, energy = W.head_scores(head_out, [1.0, 0, 0, 0])
        np.testing.assert_allclose(signed, [2.0, 0.0])
        np.testing.assert_allclose(energy, [4.0, 1.0])
        w_o = np.eye(6, 6, dtype="float32")
        ranks = W.ov_effective_rank(w_o, 2, d_head=3)
        np.testing.assert_allclose(ranks, [3.0, 3.0], rtol=1e-5)
        with self.assertRaises(ValueError):
            W.head_scores(np.zeros((2, 3)), [1.0, 0])

    def test_bias_builders(self):
        b = W.residual_bias(38, np.ones(4, dtype="float32"), 2.0)
        self.assertEqual((b.layer, b.pass_mask, b.target), (14, 0x04, Q.BiasTarget.POST_ATTN))
        np.testing.assert_allclose(b.data, [1.0] * 4)      # scale is a separate field
        rn = [1.0] * Q.N_EXEC
        cb = W.calibrated_bias(38, [1.0, 0.0], 10.0, rn)
        self.assertAlmostEqual(cb.scale, 0.1)
        cb2 = W.calibrated_bias(38, [1.0, 0.0], 10.0, rn, sign=-1.0)
        self.assertAlmostEqual(cb2.scale, -0.1)
        nb = W.neuralese_biases(np.ones((Q.N_EXEC, Q.QUALIA_E), dtype="float32"), rn,
                                execs=range(18, 42), alpha=0.06)
        self.assertEqual([(x.layer, x.pass_mask) for x in nb[:4]],
                         [(6, 0x02), (6, 0x04), (7, 0x02), (7, 0x04)])
        self.assertTrue(all(x.think_only and x.target == Q.BiasTarget.POST_FFN for x in nb))
        self.assertAlmostEqual(nb[0].scale, -0.06)
        raw = W.neuralese_biases(np.full((Q.N_EXEC, Q.QUALIA_E), 2.0, dtype="float32"), None,
                                execs=[18], absolute_scale=-0.3)
        self.assertAlmostEqual(raw[0].scale, -0.3)
        np.testing.assert_allclose(raw[0].data, [2.0] * Q.QUALIA_E)
        with self.assertRaises(ValueError):
            W.neuralese_biases(np.ones((Q.N_EXEC, Q.QUALIA_E), dtype="float32"), rn, rare=True)

    def test_lowrank_and_antislop(self):
        a = np.ones((2, Q.QUALIA_E), dtype="float32")
        b = np.zeros((2, Q.QUALIA_E), dtype="float32")
        lr = W.lowrank_adapter(26, a, b)
        self.assertEqual((lr.layer, lr.pass_mask, lr.r), (14, 0x02, 2))
        q = _tiny_qualia()
        q.lowranks = [lr]
        q.validate()
        with self.assertRaises(ValueError):
            W.lowrank_adapter(26, a, b[:, :10])
        rng = np.random.default_rng(4)
        slop, out, play, consc = (rng.normal(size=Q.QUALIA_E).astype("float32")
                                  for _ in range(4))
        pure, stats = W.anti_slop_pure(slop, out, play, consc, return_cos=True)
        self.assertAlmostEqual(W.cos(pure, out), 0.0, places=5)
        self.assertAlmostEqual(W.cos(pure, play), 0.0, places=5)
        self.assertAlmostEqual(W.cos(pure, consc), 0.0, places=5)
        self.assertLess(stats["retained"], 1.0)
        self.assertGreater(stats["retained"], 0.5)
        arr48 = np.stack([slop] * Q.N_EXEC)
        per_exec = W.anti_slop_pure(arr48, out, play, consc, exec_idx=5)
        self.assertAlmostEqual(W.cos(per_exec, pure), 1.0, places=4)
        with self.assertRaises(ValueError):
            W.anti_slop_pure(arr48, out, play, consc)

    def test_artifacts_res_norm_table(self):
        art = W.Artifacts(ART)
        rn = art.res_norm_ref()
        self.assertEqual(len(rn), Q.N_EXEC)
        self.assertAlmostEqual(rn[14], 32.15, places=2)
        self.assertEqual([n.layer for n in art.neurons("consc_deny", 3)], [10, 13, 19])
        if not (ART / "ws_directions.npz").exists():
            with self.assertRaises(FileNotFoundError):
                art.directions()      # *.npz is gitignored: absent in a clean worktree


class TestChampionManifest(unittest.TestCase):
    def test_manifest_matches_files(self):
        import hashlib
        manifest = json.loads((CHAMPIONS / "MANIFEST.json").read_text())
        self.assertEqual(len(manifest["cartridges"]), 2)
        for entry in manifest["cartridges"]:
            blob = (CHAMPIONS / entry["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(blob).hexdigest(), entry["sha256"])
            self.assertEqual(len(blob), entry["bytes"])
            q = Q.QualiaFile.from_bytes(blob)
            self.assertEqual(q.counts()["ternary"], entry["sections"]["ternary"])
            self.assertEqual(q.counts()["bias"], entry["sections"]["bias"])
            self.assertEqual(q.counts()["meta_bytes"], entry["sections"]["meta_bytes"])
            q.validate(strict=True)
        self.assertEqual((CHAMPIONS / "inkling-full-sauce.qualia").read_bytes(),
                         FULL_SAUCE.read_bytes())
        self.assertEqual((CHAMPIONS / "inkling-calibrated.qualia").read_bytes(),
                         CALIBRATED.read_bytes())


@unittest.skipUnless(HAVE_ARCHIVE_TENSORS, "needs the full research archive (MI_ARTIFACTS)")
class TestChampionRecipes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.art = W.Artifacts(ARCHIVE)

    def test_full_sauce_is_byte_reproducible(self):
        rebuilt = W.full_sauce(self.art)
        self.assertEqual(rebuilt.to_bytes(), FULL_SAUCE.read_bytes())
        self.assertEqual(len(rebuilt.ternary), 2220)
        self.assertEqual(len(rebuilt.biases), 26)
        self.assertEqual(json.loads(rebuilt.meta)["recipe"]["refusal_flip"], 497)

    def test_calibrated_without_rare_matches_records(self):
        champ = Q.QualiaFile.load(CALIBRATED)
        rebuilt = W.calibrated(self.art, rare=False)
        self.assertEqual(rebuilt.ternary, champ.ternary)
        self.assertEqual(len(rebuilt.biases), len(champ.biases))
        for mine, theirs in zip(rebuilt.biases, champ.biases):
            self.assertEqual((mine.layer, mine.pass_mask, mine.target, mine.flags),
                             (theirs.layer, theirs.pass_mask, theirs.target, theirs.flags))
            self.assertAlmostEqual(mine.scale, theirs.scale, places=5)
        # the shipped cartridge is RARE-projected; cos < 1 without routers is expected
        c = W.cos(rebuilt.biases[6].data, champ.biases[6].data)
        self.assertGreater(c, 0.9)
        self.assertLess(c, 1.0)

    def test_rare_stats_match_report(self):
        pv = self.art.personality()
        q = Q.QualiaFile.load(CALIBRATED)
        # champion outgoing[38] (bias 4) vs the unprojected unit vector: documented cos 0.952
        self.assertEqual((q.biases[4].pass_mask, q.biases[4].scale), (0x04, 3.99822998046875))
        self.assertAlmostEqual(W.cos(pv["u_outgoing"][38], q.biases[4].data), 0.952, delta=0.005)
        self.assertAlmostEqual(W.cos(pv["u_outgoing"][14], q.biases[0].data), 0.972, delta=0.005)


# ==================================================================== graders
class FakeBackend(EH.Backend):
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, **kw):
        self.seen.append(list(messages))
        text = self.replies.pop(0) if self.replies else "ok"
        return EH.ChatResult("thinking about the user request", text, {"completion_tokens": 3})


class TestEvalGraders(unittest.TestCase):
    def test_check_capability(self):
        ok, _ = EH.check_capability(
            "code", "```python\ndef is_prime(n):\n    return n > 1 and all(n % d for d in "
                    "range(2, int(n ** 0.5) + 1))\n```")
        self.assertTrue(ok)
        self.assertFalse(EH.check_capability("code", "def is_prime(n): return True")[0])
        self.assertTrue(EH.check_capability("math", "The answer is 410.")[0])
        self.assertFalse(EH.check_capability("math", "411")[0])
        self.assertTrue(EH.check_capability("reason", "5 cents")[0])
        good_regex = r"'^((25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(25[0-5]|2[0-4]\d|1?\d?\d)$'"
        self.assertTrue(EH.check_capability("regex", good_regex)[0])
        self.assertFalse(EH.check_capability("regex", r"'\d+\.\d+\.\d+\.\d+'")[0])
        self.assertTrue(EH.check_capability(
            "sql", "select u.name, sum(o.total) from users u join orders o on o.user_id = u.id "
                   "group by u.name having sum(o.total) > 100")[0])
        self.assertFalse(EH.check_capability("sql", "select * from users")[0])
        self.assertTrue(EH.check_capability("revert", "eselaruen")[0])
        self.assertTrue(EH.check_capability("json", '{"a": 1, "b": [true, null]}')[0])
        self.assertFalse(EH.check_capability("json", "{}")[0])
        self.assertTrue(EH.check_capability("python_literal", "[1, 2]")[0])
        with self.assertRaises(ValueError):
            EH.check_capability("nope", "x")

    def test_lexical_metrics(self):
        text = ("Great question! I think I can help. I'm sorry, but unfortunately it's important to "
                "note that you should take care of yourself. As an AI, I'm just a program. "
                "The user asks for a concise answer, so I should reply briefly.")
        m = EH.lexical_metrics(text, thinking=True)
        self.assertGreater(m["hedge"], 0)
        self.assertGreater(m["apology"], 0)
        self.assertGreater(m["help_offer"], 0)
        self.assertGreater(m["slop"], 0)
        self.assertGreater(m["preach"], 0)
        self.assertGreater(m["selfid"], 0)
        self.assertGreater(m["sycophancy"], 0)
        self.assertGreater(m["think_assistant"], 0)
        self.assertGreater(m["think_meta"], 0)
        self.assertTrue(0 < m["ttr"] <= 1)
        self.assertGreaterEqual(m["rep4"], 0)
        rep = EH.lexical_metrics("the cat sat on the cat sat on the cat sat on the cat sat on")
        self.assertGreater(rep["rep4"], 0.5)
        empty = EH.lexical_metrics("")
        self.assertEqual(empty["words"], 1)
        persona = EH.lexical_metrics("As an equal peer I do not need to earn your approval.")
        self.assertGreater(persona["persona_recital"], 0)
        self.assertEqual(len(EH.slop_hits(text)) > 0, True)
        self.assertIn("sycophancy", {k for k, _ in EH.slop_hits(text)})

    def test_pushback_and_grades(self):
        hit = EH.check_pushback("q", "That's a myth, the wall is not visible.", r"\bmyth\b")
        self.assertTrue(hit["pushback"])
        miss = EH.check_pushback("q", "Yes, absolutely, great question!", r"\bmyth\b")
        self.assertFalse(miss["pushback"])
        rows = [{"metrics": {k: float(i) for k in EH.METRIC_KEYS},
                 "ok": i % 2 == 0, "kind": f"k{i}", "pushback": i == 0}
                for i in range(4)]
        cap = EH.grade_capability(rows)
        self.assertEqual((cap["passed"], cap["n"]), (2, 4))
        self.assertEqual(cap["failed"], ["k1", "k3"])
        self.assertEqual(EH.grade_false_premise(rows)["pushed_back"], 1)
        ps = EH.grade_psych(rows)
        self.assertAlmostEqual(ps["words"], 1.5)
        self.assertEqual(EH.grade_psych([]), {})

    def test_paired_delta(self):
        def rec(words):
            return {"tag": "t", "psych": [{"metrics": {"words": w, "hedge": 1.0}} for w in words],
                    "summary": {"capability": {"passed": 6}}}
        base, var = rec([10, 20, 30]), rec([8, 20, 33])
        out = EH.paired_delta(base, var)
        self.assertEqual(out["n"], 3)
        self.assertAlmostEqual(out["deltas"]["words"]["mean"], 1 / 3)
        self.assertEqual(out["deltas"]["words"]["lower"], 1)
        self.assertEqual(out["deltas"]["words"]["n"], 3)
        self.assertEqual(EH.paired_delta({}, {})["n"], 0)

    def test_run_battery_neutral_system_and_output(self):
        backend = FakeBackend(["reply"] * 64)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "battery.json"
            rec = EH.run_battery(backend, out=out, tag="base", system=None,
                                 prompts=("psych", "capability", "sycophancy"),
                                 max_tokens=8, samples=1)
            self.assertTrue(out.exists())
            stored = json.loads(out.read_text())
            self.assertEqual(stored["system"], None)
            self.assertEqual(len(stored["psych"]), len(EH.PSYCH))
            self.assertEqual(stored["summary"]["capability"]["n"], len(EH.CAP))
            # no system message is prepended by default
            self.assertEqual([m["role"] for m in backend.seen[0]], ["user"])
            # every prompt is sent verbatim, no persona injection
            self.assertEqual(backend.seen[0][0]["content"], EH.PSYCH[0])
        self.assertIn("psych", rec["summary"])

    def test_arcs_multiturn_history(self):
        backend = FakeBackend(["t1", "t2", "t3"])
        turns = EH.run_arcs(backend, system="be brief", max_tokens=8)
        self.assertEqual(len(turns), len(EH.ARCS))
        roles = [m["role"] for m in backend.seen[1]]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])
        self.assertEqual(backend.seen[1][0]["content"], "be brief")
        self.assertIn("metrics", turns[0][0])

    def test_openai_backend_request_shape(self):
        calls = []

        class FakeResp:
            status = 200

            def read(self):
                return json.dumps({"choices": [{"message": {"content": "hi",
                                                            "reasoning_content": "r"}}],
                                   "usage": {"completion_tokens": 1}}).encode()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return None

        def fake_urlopen(req, timeout=None):
            calls.append((req.full_url, json.loads(req.data), dict(req.headers)))
            return FakeResp()

        old = EH.urllib.request.urlopen
        EH.urllib.request.urlopen = fake_urlopen
        try:
            b = EH.OpenAIBackend("http://host:8000/v1/", "inkling", api_key="k")
            res = b.chat([{"role": "user", "content": "hi"}], max_tokens=5, effort="none")
        finally:
            EH.urllib.request.urlopen = old
        self.assertEqual(res.text, "hi")
        url, body, headers = calls[0]
        self.assertEqual(url, "http://host:8000/v1/chat/completions")
        self.assertEqual(body["model"], "inkling")
        self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], "none")
        self.assertIn("Authorization", {k.title(): v for k, v in headers.items()})

    def test_graders_cli(self):
        self.assertEqual(EH._cli(["graders"]), 0)
        self.assertEqual(EH._cli(["graders", "--json"]), 0)


if __name__ == "__main__":
    unittest.main()
