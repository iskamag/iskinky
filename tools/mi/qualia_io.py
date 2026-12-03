#!/usr/bin/env python3
"""QUALIA02 cartridge codec, inspector and composer.

Byte-compatible with `src/qualia.rs` (the engine's only loader): 56-byte header, then
TERNIARY -> GAIN -> BIAS -> PB -> GATE -> CTRLSCALE -> LOWRANK -> LOGIT_BIAS -> META.
`decode(encode(q)) == q` and `encode(decode(b)) == b` for canonical files. The decoder
enforces the same structural limits as the Rust loader (dims, bounds, gate references),
so a cartridge that validates here cannot fail at engine load for a structural reason.
`validate --strict` adds the checks the engine only `assert!`s at load (`Engine::patch_qualia_row`,
`Engine::apply_qualia`): row-edit ranges per target and the logit-bias token bound.

CLI:
  python3 -m tools.mi.qualia_io inspect  PATH [--json] [--meta] [--gguf M]
  python3 -m tools.mi.qualia_io compose  OUT PART [PART ...] [--ternary-policy dedupe|all]
  python3 -m tools.mi.qualia_io diff     A B [--json]
  python3 -m tools.mi.qualia_io validate PATH [--strict] [--gguf M]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Iterable, Sequence

MAGIC = b"QUALIA02"
VERSION = 2
QUALIA_E = 2304          # d_model
N_LAYERS = 24            # physical layers
N_EXEC = 48              # 6 prelude + 3*12 loop + 6 coda
N_EXPERTS = 128
D_FF = 1152
N_VOCAB = 200058          # `inkling2_loop.vocab_size_unpadded`; LogitBias.tok is asserted below it
NO_GATE = 0xFFFF
MAX_LOWRANK_R = 64

BIAS_FLAG_THINK_ONLY = 0x01
BIAS_FLAG_NO_CD_TAIL = 0x02
BIAS_CTRL_SHIFT = 2      # bits 2..3 hold the controller index for BiasTarget.CTRL_LATENT

SECTIONS = ("ternary", "gain", "bias", "pb", "gate", "ctrlscale", "lowrank", "logit", "meta")


class QualiaError(ValueError):
    """Structural .qualia violation (same conditions the engine rejects)."""


# ---------------------------------------------------------------- enums
class TernaryTarget(IntEnum):
    MOE_UP = 0
    MOE_GATE = 1
    MOE_DOWN = 2
    ATTN_Q = 3
    ATTN_O = 4
    ATTN_GATE = 5
    ATTN_K = 6
    ATTN_V = 7
    ATTN_SINK = 8
    ATTN_REL = 9
    KCONV = 10
    VCONV = 11
    CTRL_DOWN = 12
    CTRL_GAIN = 13
    CTRL_FORGET = 14
    MSG_QUERY = 15


class TernaryOp(IntEnum):
    FLIP = -1
    ZERO = 0
    KEEP = 1


class BiasTarget(IntEnum):
    POST_ATTN = 0
    POST_FFN = 1
    ATTN_GATE_PRE = 2
    CTRL_LATENT = 3
    ROUTER_LOGIT = 4
    MIX_IN = 5


class PbKind(IntEnum):
    EXP_BIAS = 0
    ATTN_NORM = 1
    Q_INP_NORM = 2
    K_INP_NORM = 3
    V_INP_NORM = 4
    FFN_NORM = 5
    ATTN_RES_QUERY = 6
    FFN_RES_QUERY = 7
    OUTPUT_RES_QUERY = 8
    Q_CLIP = 9
    REL_CLIP = 10
    REL_BIAS_TABLE = 11
    K_CONV = 12
    V_CONV = 13
    ATTN_POST_CONV = 14
    FFN_POST_CONV = 15
    CTRL_DOWN = 16
    CTRL_GAIN = 17
    CTRL_FORGET = 18
    MSG_QUERY = 19


class PbOp(IntEnum):
    ADD = 0
    SCALE = 1


class GateKind(IntEnum):
    THINK = 0
    ROUTE_SOFT = 1
    CTRL_PROBE = 2
    RES_PROBE = 3
    MIX_WEIGHT = 4


class GateCombine(IntEnum):
    AND = 0
    OR = 1


BIAS_TARGET_DIMS = {
    BiasTarget.POST_ATTN: QUALIA_E,
    BiasTarget.POST_FFN: QUALIA_E,
    BiasTarget.MIX_IN: QUALIA_E,
    BiasTarget.ATTN_GATE_PRE: (24, 3072),
    BiasTarget.CTRL_LATENT: 64,
    BiasTarget.ROUTER_LOGIT: N_EXPERTS,
}


def exec_of(layer: int, pass_idx: int) -> int:
    if layer < 6:
        return layer
    if layer < 18:
        return layer if pass_idx == 0 else (18 + layer - 6 if pass_idx == 1 else 30 + layer - 6)
    return 24 + layer


def exec_to_layer_pass(exec_idx: int) -> tuple[int, int]:
    if exec_idx < 6:
        return exec_idx, 0
    if exec_idx < 18:
        return exec_idx, 0
    if exec_idx < 30:
        return 6 + exec_idx - 18, 1
    if exec_idx < 42:
        return 6 + exec_idx - 30, 2
    return exec_idx - 24, 0


def slot_to_pass(slot: int) -> int:
    return 0 if slot < 24 else 1 + (slot - 24) // 12


def pb_elem_count(kind: PbKind, layer: int) -> int:
    """Payload length of `(kind, layer)` in the engine's PB buffer (0 = absent)."""
    is_full = layer % 6 == 5
    is_loop = 6 <= layer < 18
    if kind == PbKind.OUTPUT_RES_QUERY:
        return QUALIA_E
    if layer >= N_LAYERS:
        return 0
    if kind == PbKind.EXP_BIAS:
        return N_EXPERTS
    if kind == PbKind.ATTN_NORM:
        return 0 if is_full else QUALIA_E
    if kind in (PbKind.Q_INP_NORM, PbKind.K_INP_NORM, PbKind.V_INP_NORM):
        return QUALIA_E if is_full else 0
    if kind in (PbKind.FFN_NORM, PbKind.FFN_RES_QUERY):
        return QUALIA_E
    if kind == PbKind.ATTN_RES_QUERY:
        return 0 if layer == 0 else (3 * QUALIA_E if is_full else QUALIA_E)
    if kind == PbKind.Q_CLIP:
        return 24 * 128
    if kind == PbKind.REL_CLIP:
        return 24 * 16
    if kind == PbKind.REL_BIAS_TABLE:
        return 1024 * 16
    if kind in (PbKind.K_CONV, PbKind.V_CONV):
        return 8 * 128 * 4
    if kind in (PbKind.ATTN_POST_CONV, PbKind.FFN_POST_CONV):
        return QUALIA_E * 4
    if kind == PbKind.CTRL_DOWN:
        return 4 * 64 * 2 * QUALIA_E if is_loop else 0
    if kind in (PbKind.CTRL_GAIN, PbKind.CTRL_FORGET):
        return 4 * QUALIA_E * 64 if is_loop else 0
    if kind == PbKind.MSG_QUERY:
        return 4 * QUALIA_E if is_loop else 0
    raise QualiaError(f"unhandled PB kind {kind}")


def pb_is_f16(kind: PbKind) -> bool:
    return kind in (PbKind.CTRL_DOWN, PbKind.CTRL_GAIN, PbKind.CTRL_FORGET)


# Rows of every row-addressed target, as `Engine::patch_qualia_row` indexes them (`l.gu` holds the
# gate half then the up half, so MOE_UP is `FF + index`). MOE_GATE keeps the tighter `D_FF` bound:
# the engine would accept an index into the up half for it, but that is not a gate row.
ROW_TARGET_ROWS = {
    TernaryTarget.MOE_UP: D_FF, TernaryTarget.MOE_GATE: D_FF, TernaryTarget.MOE_DOWN: QUALIA_E,
    TernaryTarget.ATTN_Q: 3072, TernaryTarget.ATTN_O: QUALIA_E, TernaryTarget.ATTN_GATE: 3072,
    TernaryTarget.ATTN_K: 1024, TernaryTarget.ATTN_V: 1024, TernaryTarget.ATTN_SINK: 24,
    TernaryTarget.ATTN_REL: 384, TernaryTarget.KCONV: 32, TernaryTarget.VCONV: 32,
}
# `expert` is the controller index 0..3 for these; all live on the loop layers only.
CTRL_TARGET_ROWS = {
    TernaryTarget.CTRL_DOWN: 64, TernaryTarget.CTRL_GAIN: QUALIA_E,
    TernaryTarget.CTRL_FORGET: QUALIA_E, TernaryTarget.MSG_QUERY: 4,
}
FULL_ATTN_LAYERS = (5, 11, 17, 23)   # the only layers with `attn_{k,v}_conv_proj` (KCONV/VCONV rows)


def row_edit_error(rec: TernaryEdit | GainEdit) -> str | None:
    """Why the engine would panic applying this row edit, or None (`src/engine/batch.rs`).

    The engine `assert!`s these at load instead of rejecting the file, so a record that gets past
    here cannot be loaded at all.
    """
    if rec.layer >= N_LAYERS:
        return f"layer {rec.layer} >= {N_LAYERS}"
    t = rec.target
    if t in CTRL_TARGET_ROWS:
        if not 6 <= rec.layer < 18:
            return f"{t.name} needs a loop layer 6..17, got L{rec.layer}"
        if rec.expert >= 4:
            return f"{t.name} ctrl index {rec.expert} >= 4"
        limit = CTRL_TARGET_ROWS[t]
    else:
        if t in (TernaryTarget.MOE_UP, TernaryTarget.MOE_GATE, TernaryTarget.MOE_DOWN) and rec.expert >= N_EXPERTS:
            return f"{t.name} expert {rec.expert} >= {N_EXPERTS}"
        if t in (TernaryTarget.KCONV, TernaryTarget.VCONV) and rec.layer not in FULL_ATTN_LAYERS:
            return f"{t.name} L{rec.layer} has no conv projection (full-attention layers only)"
        limit = ROW_TARGET_ROWS[t]
    if not 0 <= rec.index < limit:
        return f"{t.name} L{rec.layer} index {rec.index} >= {limit} rows"
    return None


def n_vocab_from_gguf(path: str | Path) -> int:
    """`<arch>.vocab_size_unpadded` (the engine's `n_vocab`) from a checkpoint's metadata header."""
    from tools.mi.probe_io import GgufFile
    with GgufFile(path) as g:
        arch = str(g.kv["general.architecture"])
        for key in (f"{arch}.vocab_size_unpadded", f"{arch}.vocab_size"):
            if key in g.kv:
                return int(g.kv[key])
    raise QualiaError(f"{path}: no vocab_size in the GGUF metadata")


def f16_bits(value: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(value)))[0]


def f16_value(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", int(bits)))[0]


# ---------------------------------------------------------------- records
@dataclass(frozen=True)
class TernaryEdit:
    layer: int
    target: TernaryTarget
    expert: int
    index: int
    op: TernaryOp

    def key(self) -> tuple:
        return (self.layer, self.target, self.expert, self.index)


@dataclass(frozen=True)
class GainEdit:
    layer: int
    target: TernaryTarget
    expert: int
    index: int
    scale_f16: int

    def key(self) -> tuple:
        return (self.layer, self.target, self.expert, self.index)

    @property
    def scale(self) -> float:
        return f16_value(self.scale_f16)


@dataclass
class BiasEdit:
    layer: int
    pass_mask: int
    target: BiasTarget
    flags: int
    gate_id: int
    scale: float
    data: list[float]

    def key(self) -> tuple:
        return (self.layer, self.pass_mask, self.target, self.flags, self.gate_id, len(self.data))

    @property
    def think_only(self) -> bool:
        return bool(self.flags & BIAS_FLAG_THINK_ONLY)

    @property
    def ctrl_index(self) -> int | None:
        return (self.flags >> BIAS_CTRL_SHIFT) & 3 if self.target == BiasTarget.CTRL_LATENT else None


@dataclass(frozen=True)
class PbEdit:
    kind: PbKind
    layer: int
    op: PbOp
    idx: int
    value: float

    def key(self) -> tuple:
        return (self.kind, self.layer, self.op, self.idx)


@dataclass(frozen=True)
class RouteSoftParams:
    """`(expert_id, theta, gamma)` logistic terms."""

    exps: tuple[tuple[int, float, float], ...]

    def to_dict(self) -> dict:
        return {"exps": [list(e) for e in self.exps]}


@dataclass(frozen=True)
class ProbeParams:
    """`sigmoid(gamma * (dot(w, x) - theta))`."""

    w: tuple[float, ...]
    theta: float
    gamma: float

    def to_dict(self) -> dict:
        return {"w": list(self.w), "theta": self.theta, "gamma": self.gamma}


@dataclass(frozen=True)
class NoParams:
    def to_dict(self) -> dict:
        return {}


@dataclass(frozen=True)
class Gate:
    kind: GateKind
    combine: GateCombine
    exec: int
    flags: int
    params: RouteSoftParams | ProbeParams | NoParams

    def to_dict(self) -> dict:
        return {"kind": int(self.kind), "combine": int(self.combine), "exec": self.exec,
                "flags": self.flags, "params": self.params.to_dict()}


@dataclass(frozen=True)
class CtrlScale:
    layer: int
    ctrl: int
    pass_mask: int
    kappa: float

    def key(self) -> tuple:
        return (self.layer, self.ctrl, self.pass_mask)


@dataclass(frozen=True)
class LowRank:
    layer: int
    pass_mask: int
    target: BiasTarget
    gate_id: int
    r: int
    a: tuple[float, ...]
    b: tuple[float, ...]

    def key(self) -> tuple:
        return (self.layer, self.pass_mask, self.target, self.gate_id, self.r)


@dataclass(frozen=True)
class LogitBias:
    tok: int
    delta: float

    def key(self) -> tuple:
        return (self.tok,)


@dataclass
class QualiaFile:
    ternary: list[TernaryEdit] = field(default_factory=list)
    gains: list[GainEdit] = field(default_factory=list)
    biases: list[BiasEdit] = field(default_factory=list)
    pbs: list[PbEdit] = field(default_factory=list)
    gates: list[Gate] = field(default_factory=list)
    ctrlscales: list[CtrlScale] = field(default_factory=list)
    lowranks: list[LowRank] = field(default_factory=list)
    logits: list[LogitBias] = field(default_factory=list)
    meta: str = ""

    # ------------------------------------------------------------ codec
    @classmethod
    def from_bytes(cls, b: bytes, *, validate: bool = True) -> "QualiaFile":
        if len(b) < 56:
            raise QualiaError(f"file truncated ({len(b)} B < 56 B QUALIA02 header)")
        if b[0:8] != MAGIC:
            raise QualiaError(f"invalid magic {b[0:8]!r} (expected b'QUALIA02')")
        (version, _flags, n_ternary, n_gain, n_bias, n_pb, n_gate, n_ctrlscale,
         n_lowrank, n_logit_hdr, meta_len, _reserved) = struct.unpack_from("<12I", b, 8)
        if version != VERSION:
            raise QualiaError(f"unsupported version {version} (expected {VERSION})")

        off = 56

        def need(n: int, label: str) -> None:
            if off + n > len(b):
                raise QualiaError(f"truncated in {label} (want {n} B at {off}, have {len(b)})")

        q = cls()
        need(8 * n_ternary, "TERNARY")
        for _ in range(n_ternary):
            layer, target, expert, index, op, _pad = struct.unpack_from("<BBHHbB", b, off)
            off += 8
            q.ternary.append(TernaryEdit(layer, _enum(TernaryTarget, target, "weight target"),
                                         expert, index, _enum(TernaryOp, op, "ternary op")))

        need(8 * n_gain, "GAIN")
        for _ in range(n_gain):
            layer, target, expert, index, scale_f16 = struct.unpack_from("<BBHHH", b, off)
            off += 8
            q.gains.append(GainEdit(layer, _enum(TernaryTarget, target, "weight target"),
                                    expert, index, scale_f16))

        if n_bias > (len(b) - off) // 16:
            raise QualiaError(f"n_bias={n_bias} exceeds remaining bytes")
        for _ in range(n_bias):
            need(16, "BIAS header")
            layer, pass_mask, target, flags, gate_id, _pad, scale, dim = struct.unpack_from(
                "<BBBBHHfI", b, off)
            off += 16
            bt = _enum(BiasTarget, target, "bias target")
            if layer >= N_LAYERS:
                raise QualiaError(f"bias layer {layer} >= {N_LAYERS}")
            want = BIAS_TARGET_DIMS[bt]
            if isinstance(want, tuple):
                if dim not in want:
                    raise QualiaError(f"AttnGatePre bias dim {dim} not in {{24, 3072}}")
            elif dim != want:
                raise QualiaError(f"{bt.name} bias dim {dim} != {want}")
            need(4 * dim, "BIAS payload")
            data = list(struct.unpack_from(f"<{dim}f", b, off))
            off += 4 * dim
            q.biases.append(BiasEdit(layer, pass_mask, bt, flags, gate_id, scale, data))

        need(12 * n_pb, "PB")
        for _ in range(n_pb):
            kind, layer, op, _pad, idx, value = struct.unpack_from("<BBBBIf", b, off)
            off += 12
            pk = _enum(PbKind, kind, "PB kind")
            valid = pb_elem_count(pk, layer)
            if valid == 0 or idx >= valid:
                raise QualiaError(f"PB {pk.name} layer={layer} idx={idx} out of bounds "
                                  f"(valid len={valid})")
            q.pbs.append(PbEdit(pk, layer, _enum(PbOp, op, "PB op"), idx, value))

        if n_gate > (len(b) - off) // 12:
            raise QualiaError(f"n_gate={n_gate} exceeds remaining bytes")
        for _ in range(n_gate):
            need(12, "GATE header")
            kind, combine, exec_idx, _pad, n, flags, _rsv = struct.unpack_from("<BBBBIHH", b, off)
            off += 12
            gk = _enum(GateKind, kind, "gate kind")
            gc = _enum(GateCombine, combine, "gate combine")
            if exec_idx >= N_EXEC:
                raise QualiaError(f"gate exec {exec_idx} >= {N_EXEC}")
            if gk == GateKind.ROUTE_SOFT:
                need(10 * n, "GATE route_soft")
                exps = []
                for _ in range(n):
                    e, theta, gamma = struct.unpack_from("<Hff", b, off)
                    off += 10
                    if e >= N_EXPERTS:
                        raise QualiaError(f"RouteSoft expert id {e} >= {N_EXPERTS}")
                    exps.append((e, theta, gamma))
                params = RouteSoftParams(tuple(exps))
            elif gk in (GateKind.CTRL_PROBE, GateKind.RES_PROBE):
                need(12, "GATE probe header")
                dim, theta, gamma = struct.unpack_from("<Iff", b, off)
                off += 12
                expect = 64 if gk == GateKind.CTRL_PROBE else QUALIA_E
                if dim != expect:
                    raise QualiaError(f"{gk.name} dim {dim} != {expect}")
                need(4 * dim, "GATE probe payload")
                w = struct.unpack_from(f"<{dim}f", b, off)
                off += 4 * dim
                params = ProbeParams(tuple(w), theta, gamma)
            else:
                params = NoParams()
            q.gates.append(Gate(gk, gc, exec_idx, flags, params))

        need(8 * n_ctrlscale, "CTRLSCALE")
        for _ in range(n_ctrlscale):
            layer, ctrl, pass_mask, _pad, kappa = struct.unpack_from("<BBBBf", b, off)
            off += 8
            if not (6 <= layer < 18) or ctrl >= 4:
                raise QualiaError(f"ctrlscale invalid layer={layer} ctrl={ctrl}")
            q.ctrlscales.append(CtrlScale(layer, ctrl, pass_mask, kappa))

        min_lr = 8 + QUALIA_E * 8
        if n_lowrank > (len(b) - off) // min_lr:
            raise QualiaError(f"n_lowrank={n_lowrank} exceeds remaining bytes")
        for _ in range(n_lowrank):
            need(8, "LOWRANK header")
            layer, pass_mask, target, r, gate_id, _pad = struct.unpack_from("<BBBBHH", b, off)
            off += 8
            if layer >= N_LAYERS:
                raise QualiaError(f"lowrank layer {layer} >= {N_LAYERS}")
            if not 1 <= r <= MAX_LOWRANK_R:
                raise QualiaError(f"lowrank r={r} out of 1..={MAX_LOWRANK_R}")
            n_vals = r * QUALIA_E
            need(8 * n_vals, "LOWRANK payload")
            a = tuple(struct.unpack_from(f"<{n_vals}f", b, off))
            off += 4 * n_vals
            bmat = tuple(struct.unpack_from(f"<{n_vals}f", b, off))
            off += 4 * n_vals
            q.lowranks.append(LowRank(layer, pass_mask, _enum(BiasTarget, target, "lowrank target"),
                                      gate_id, r, a, bmat))

        need(4, "LOGIT count")
        (n_logit,) = struct.unpack_from("<I", b, off)
        off += 4
        if n_logit != n_logit_hdr:
            raise QualiaError(f"logit count mismatch: header {n_logit_hdr} != section {n_logit}")
        need(8 * n_logit, "LOGIT payload")
        for _ in range(n_logit):
            tok, delta = struct.unpack_from("<If", b, off)
            off += 8
            q.logits.append(LogitBias(tok, delta))

        need(meta_len, "META")
        try:
            q.meta = b[off:off + meta_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise QualiaError(f"invalid UTF-8 metadata: {exc}") from exc
        off += meta_len
        if off != len(b):
            raise QualiaError(f"{len(b) - off} trailing bytes after META")

        if validate:
            q.validate()
        return q

    @classmethod
    def load(cls, path: str | Path, *, validate: bool = True) -> "QualiaFile":
        return cls.from_bytes(Path(path).read_bytes(), validate=validate)

    def to_bytes(self) -> bytes:
        out = bytearray()
        out += MAGIC
        out += struct.pack("<12I", VERSION, 0, len(self.ternary), len(self.gains), len(self.biases),
                           len(self.pbs), len(self.gates), len(self.ctrlscales), len(self.lowranks),
                           len(self.logits), len(self.meta.encode()), 0)
        for t in self.ternary:
            out += struct.pack("<BBHHbB", t.layer, int(t.target), t.expert, t.index, int(t.op), 0)
        for g in self.gains:
            out += struct.pack("<BBHHH", g.layer, int(g.target), g.expert, g.index, g.scale_f16)
        for b in self.biases:
            out += struct.pack("<BBBBHHfI", b.layer, b.pass_mask, int(b.target), b.flags,
                               b.gate_id, 0, b.scale, len(b.data))
            out += struct.pack(f"<{len(b.data)}f", *b.data)
        for p in self.pbs:
            out += struct.pack("<BBBBIf", int(p.kind), p.layer, int(p.op), 0, p.idx, p.value)
        for g in self.gates:
            err = gate_params_error(g)
            if err is not None:
                raise QualiaError(f"cannot encode GATE record: {err}")
            n = len(g.params.exps) if isinstance(g.params, RouteSoftParams) else 0
            out += struct.pack("<BBBBIHH", int(g.kind), int(g.combine), g.exec, 0, n, g.flags, 0)
            if isinstance(g.params, RouteSoftParams):
                for e, theta, gamma in g.params.exps:
                    out += struct.pack("<Hff", e, theta, gamma)
            elif isinstance(g.params, ProbeParams):
                out += struct.pack("<Iff", len(g.params.w), g.params.theta, g.params.gamma)
                out += struct.pack(f"<{len(g.params.w)}f", *g.params.w)
        for cs in self.ctrlscales:
            out += struct.pack("<BBBBf", cs.layer, cs.ctrl, cs.pass_mask, 0, cs.kappa)
        for lr in self.lowranks:
            out += struct.pack("<BBBBHH", lr.layer, lr.pass_mask, int(lr.target), lr.r, lr.gate_id, 0)
            out += struct.pack(f"<{len(lr.a)}f", *lr.a)
            out += struct.pack(f"<{len(lr.b)}f", *lr.b)
        out += struct.pack("<I", len(self.logits))
        for lg in self.logits:
            out += struct.pack("<If", lg.tok, lg.delta)
        out += self.meta.encode()
        return bytes(out)

    def save(self, path: str | Path, *, validate: bool = True) -> None:
        if validate:
            self.validate()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.to_bytes())

    # ------------------------------------------------------------ checks
    def validate(self, *, strict: bool = False, n_vocab: int | None = N_VOCAB) -> None:
        """Raise `QualiaError` on structural problems; `strict` adds consistency checks.

        `n_vocab` bounds the strict logit-bias token check (None skips it).
        """
        gate_count = len(self.gates)
        for b in self.biases:
            if b.layer >= N_LAYERS:
                raise QualiaError(f"bias layer {b.layer} >= {N_LAYERS}")
            want = BIAS_TARGET_DIMS[b.target]
            if isinstance(want, tuple):
                if len(b.data) not in want:
                    raise QualiaError(f"AttnGatePre dim {len(b.data)} not in {want}")
            elif len(b.data) != want:
                raise QualiaError(f"{b.target.name} dim {len(b.data)} != {want}")
            if b.gate_id != NO_GATE and b.gate_id >= gate_count:
                raise QualiaError(f"bias references missing gate_id {b.gate_id} "
                                  f"(have {gate_count})")
        for lr in self.lowranks:
            if lr.layer >= N_LAYERS:
                raise QualiaError(f"lowrank layer {lr.layer} >= {N_LAYERS}")
            if not 1 <= lr.r <= MAX_LOWRANK_R:
                raise QualiaError(f"lowrank r={lr.r} out of 1..={MAX_LOWRANK_R}")
            if len(lr.a) != lr.r * QUALIA_E or len(lr.b) != lr.r * QUALIA_E:
                raise QualiaError(f"lowrank payload is not 2 x {lr.r} x {QUALIA_E} floats")
            if lr.gate_id != NO_GATE and lr.gate_id >= gate_count:
                raise QualiaError(f"lowrank references missing gate_id {lr.gate_id}")
        for p in self.pbs:
            valid = pb_elem_count(p.kind, p.layer)
            if valid == 0 or p.idx >= valid:
                raise QualiaError(f"PB {p.kind.name} layer={p.layer} idx={p.idx} out of bounds "
                                  f"(valid len={valid})")
        for cs in self.ctrlscales:
            if not (6 <= cs.layer < 18) or cs.ctrl >= 4:
                raise QualiaError(f"ctrlscale invalid layer={cs.layer} ctrl={cs.ctrl}")
        for g in self.gates:
            if g.exec >= N_EXEC:
                raise QualiaError(f"gate exec {g.exec} >= {N_EXEC}")
            err = gate_params_error(g)
            if err is not None:
                raise QualiaError(err)
        if strict:
            self._validate_strict(n_vocab)

    def _validate_strict(self, n_vocab: int | None) -> None:
        def dupes(records: Sequence, label: str) -> None:
            seen = {}
            for rec in records:
                key = rec.key()
                if key in seen and rec != seen[key]:
                    raise QualiaError(f"conflicting duplicate {label}: {key} "
                                      f"{seen[key]} vs {rec}")
                seen[key] = rec

        dupes(self.ternary, "ternary edit")
        dupes(self.gains, "gain edit")
        dupes(self.pbs, "PB edit")
        dupes(self.ctrlscales, "ctrlscale")
        for t in self.ternary:
            err = row_edit_error(t)
            if err is not None:
                raise QualiaError(f"ternary edit: {err}")
        for g in self.gains:
            err = row_edit_error(g)
            if err is not None:
                raise QualiaError(f"gain edit: {err}")
            if g.scale_f16 == 0x3C00:
                raise QualiaError("gain scale 1.0 is a no-op (drop the record)")
        for lg in self.logits:
            if lg.delta == 0.0:
                raise QualiaError(f"logit bias for token {lg.tok} is 0.0 (no-op)")
            if n_vocab is not None and lg.tok >= n_vocab:
                raise QualiaError(f"logit bias token {lg.tok} >= vocab size {n_vocab}")
        if not _valid_meta(self.meta):
            raise QualiaError("META is not valid UTF-8 JSON")

    # ------------------------------------------------------------ views
    def counts(self) -> dict[str, int]:
        return {"ternary": len(self.ternary), "gain": len(self.gains),
                "bias": len(self.biases), "pb": len(self.pbs), "gate": len(self.gates),
                "ctrlscale": len(self.ctrlscales), "lowrank": len(self.lowranks),
                "logit": len(self.logits), "meta_bytes": len(self.meta.encode())}

    def to_dict(self) -> dict:
        return {
            "ternary": [{"layer": t.layer, "target": int(t.target), "expert": t.expert,
                         "index": t.index, "op": int(t.op)} for t in self.ternary],
            "gain": [{"layer": g.layer, "target": int(g.target), "expert": g.expert,
                      "index": g.index, "scale_f16": g.scale_f16, "scale": g.scale}
                     for g in self.gains],
            "bias": [{"layer": b.layer, "pass_mask": b.pass_mask, "target": int(b.target),
                      "flags": b.flags, "gate_id": b.gate_id, "scale": b.scale,
                      "dim": len(b.data), "data": list(b.data)} for b in self.biases],
            "pb": [{"kind": int(p.kind), "layer": p.layer, "op": int(p.op), "idx": p.idx,
                    "value": p.value} for p in self.pbs],
            "gate": [g.to_dict() for g in self.gates],
            "ctrlscale": [{"layer": c.layer, "ctrl": c.ctrl, "pass_mask": c.pass_mask,
                           "kappa": c.kappa} for c in self.ctrlscales],
            "lowrank": [{"layer": lr.layer, "pass_mask": lr.pass_mask, "target": int(lr.target),
                         "gate_id": lr.gate_id, "r": lr.r, "a": list(lr.a), "b": list(lr.b)}
                        for lr in self.lowranks],
            "logit": [{"tok": lg.tok, "delta": lg.delta} for lg in self.logits],
            "meta": _meta_dict(self.meta),
        }


def _enum(enum_cls, value: int, label: str):
    try:
        return enum_cls(value)
    except ValueError:
        raise QualiaError(f"unknown .qualia {label} {value}") from None


def _meta_dict(meta: str):
    try:
        return json.loads(meta) if meta else {}
    except json.JSONDecodeError:
        return meta


def _valid_meta(meta: str) -> bool:
    if not meta:
        return True
    try:
        json.loads(meta)
        return True
    except json.JSONDecodeError:
        return False


def gate_params_error(g: Gate) -> str | None:
    """Payload/kind mismatch in a `GATE` record (the format keys the payload on `kind`)."""
    kind, params = g.kind, g.params
    if kind in (GateKind.THINK, GateKind.MIX_WEIGHT):
        if not isinstance(params, NoParams):
            return f"{kind.name} gate carries {type(params).__name__} (the format has no payload)"
        return None
    if kind == GateKind.ROUTE_SOFT:
        if not isinstance(params, RouteSoftParams):
            return f"ROUTE_SOFT gate needs RouteSoftParams, got {type(params).__name__}"
        if any(e >= N_EXPERTS for e, _, _ in params.exps):
            return f"ROUTE_SOFT expert id >= {N_EXPERTS}"
        return None
    if not isinstance(params, ProbeParams):
        return f"{kind.name} gate needs ProbeParams, got {type(params).__name__}"
    expect = 64 if kind == GateKind.CTRL_PROBE else QUALIA_E
    if len(params.w) != expect:
        return f"{kind.name} dim {len(params.w)} != {expect}"
    return None


# ---------------------------------------------------------------- compose
def merge(parts: Iterable[QualiaFile], *, meta: str | None = None,
          ternary_policy: str = "dedupe") -> QualiaFile:
    """Concatenate cartridges in order.

    Gate ids are renumbered, logit deltas sum per token and ternary edits dedupe on
    `(layer, target, expert, index)` (a conflicting op is an error). Bias/PB/ctrlscale
    records are appended: the engine merges biases by `(layer, pass_mask, target, flags,
    gate_id)` and applies PB edits in list order.
    """
    if ternary_policy not in ("dedupe", "all"):
        raise QualiaError(f"ternary_policy must be 'dedupe' or 'all', got {ternary_policy!r}")
    out = QualiaFile()
    gate_base = 0
    ternary_seen: dict[tuple, TernaryOp] = {}
    logit_acc: dict[int, float] = {}
    for part in parts:
        part.validate()
        for t in part.ternary:
            if ternary_policy == "dedupe" and t.key() in ternary_seen:
                if ternary_seen[t.key()] != t.op:
                    raise QualiaError(f"conflicting ternary op for {t.key()}: "
                                      f"{ternary_seen[t.key()]!r} vs {t.op!r}")
                continue
            ternary_seen[t.key()] = t.op
            out.ternary.append(t)
        out.gains.extend(part.gains)
        out.pbs.extend(part.pbs)
        out.ctrlscales.extend(part.ctrlscales)
        for b in part.biases:
            gate_id = b.gate_id if b.gate_id == NO_GATE else b.gate_id + gate_base
            out.biases.append(BiasEdit(b.layer, b.pass_mask, b.target, b.flags, gate_id,
                                       b.scale, list(b.data)))
        for lr in part.lowranks:
            gate_id = lr.gate_id if lr.gate_id == NO_GATE else lr.gate_id + gate_base
            out.lowranks.append(LowRank(lr.layer, lr.pass_mask, lr.target, gate_id, lr.r, lr.a, lr.b))
        out.gates.extend(part.gates)
        gate_base += len(part.gates)
        for lg in part.logits:
            logit_acc[lg.tok] = logit_acc.get(lg.tok, 0.0) + lg.delta
    out.logits = [LogitBias(tok, delta) for tok, delta in sorted(logit_acc.items()) if delta != 0.0]
    if meta is not None:
        out.meta = meta
    out.validate()
    return out


def merge_paths(paths: Sequence[str | Path], *, meta: str | None = None,
                ternary_policy: str = "dedupe") -> QualiaFile:
    return merge([QualiaFile.load(p) for p in paths], meta=meta, ternary_policy=ternary_policy)


# ---------------------------------------------------------------- diff
def diff(a: QualiaFile, b: QualiaFile, *, max_items: int = 8) -> dict:
    """Sectional diff: counts plus the first `max_items` element differences.

    Records that share a `key()` (the engine's merge key: two `PostAttn` biases on the same
    layer/pass differ only by `scale`/payload) are grouped and paired in a deterministic
    order, so a diff cannot silently collapse or cross-pair them.
    """
    rec = {}
    for name in ("ternary", "gains", "biases", "pbs", "gates", "ctrlscales", "lowranks", "logits"):
        left, right = getattr(a, name), getattr(b, name)
        left_by, right_by = _diff_groups(left), _diff_groups(right)
        only_a, only_b, changed = [], [], []
        for key in sorted(set(left_by) | set(right_by), key=repr):
            la, lb = list(left_by.get(key, [])), list(right_by.get(key, []))
            # exact matches first: a dropped/added record is not a "change" of another one
            for x in list(la):
                for i, y in enumerate(lb):
                    if x == y:
                        la.remove(x)
                        lb.pop(i)
                        break
            for x, y in zip(la, lb):
                changed.append({"key": key, "a": _rec_dict(x), "b": _rec_dict(y)})
            only_a.extend([key] * (len(la) - len(lb)))
            only_b.extend([key] * (len(lb) - len(la)))
        rec[name] = {
            "n_a": len(left), "n_b": len(right),
            "only_a": only_a[:max_items], "n_only_a": len(only_a),
            "only_b": only_b[:max_items], "n_only_b": len(only_b),
            "changed": changed[:max_items],
            "n_changed": len(changed),
        }
    rec["meta"] = {"equal": a.meta == b.meta,
                   "a": _meta_dict(a.meta) if a.meta != b.meta else None,
                   "b": _meta_dict(b.meta) if a.meta != b.meta else None}
    rec["identical"] = a.to_bytes() == b.to_bytes()
    return rec


def _diff_groups(records: Sequence) -> dict[tuple, list]:
    """`{key: [records]}` with each group in `(scale, payload)` order for stable pairing."""
    groups: dict[tuple, list] = {}
    for rec in records:
        groups.setdefault(_diff_key(rec), []).append(rec)
    for group in groups.values():
        group.sort(key=lambda r: (float(getattr(r, "scale", 0.0)),
                                  repr(getattr(r, "data", None))))
    return groups


def _diff_key(rec) -> tuple:
    if isinstance(rec, Gate):
        return (rec.kind, rec.exec, rec.flags, rec.combine,
                json.dumps(rec.params.to_dict(), sort_keys=True))
    if isinstance(rec, LogitBias):
        return rec.key()
    if isinstance(rec, BiasEdit):
        return rec.key()
    if isinstance(rec, tuple):
        return rec
    return rec.key()


def _rec_dict(rec) -> dict:
    if isinstance(rec, Gate):
        return rec.to_dict()
    if isinstance(rec, (BiasEdit,)):
        return {"layer": rec.layer, "pass_mask": rec.pass_mask, "target": int(rec.target),
                "flags": rec.flags, "gate_id": rec.gate_id, "scale": rec.scale,
                "dim": len(rec.data), "norm": _norm(rec.data),
                "data_sha": hashlib.sha256(
                    struct.pack(f"<{len(rec.data)}f", *rec.data)).hexdigest()[:12]}
    if isinstance(rec, LowRank):
        return {"layer": rec.layer, "pass_mask": rec.pass_mask, "target": int(rec.target),
                "gate_id": rec.gate_id, "r": rec.r, "norm_a": _norm(rec.a), "norm_b": _norm(rec.b)}
    if isinstance(rec, TernaryEdit):
        return {"layer": rec.layer, "target": int(rec.target), "expert": rec.expert,
                "index": rec.index, "op": int(rec.op)}
    if isinstance(rec, GainEdit):
        return {"layer": rec.layer, "target": int(rec.target), "expert": rec.expert,
                "index": rec.index, "scale": rec.scale}
    if isinstance(rec, (PbEdit, CtrlScale, LogitBias)):
        return {k: getattr(rec, k) for k in rec.__dataclass_fields__}
    return repr(rec)


def _norm(vec: Sequence[float]) -> float:
    return sum(float(v) * float(v) for v in vec) ** 0.5


# ---------------------------------------------------------------- inspect
def describe(q: QualiaFile, *, tokenizer=None, top_logits: int = 12) -> str:
    c = q.counts()
    lines = [f"QUALIA02: {c['ternary']} ternary, {c['gain']} gain, {c['bias']} bias, "
             f"{c['pb']} pb, {c['gate']} gate, {c['ctrlscale']} ctrlscale, "
             f"{c['lowrank']} lowrank, {c['logit']} logit, {c['meta_bytes']} B meta"]

    if q.ternary:
        by_op: dict[str, int] = {}
        by_target: dict[str, int] = {}
        for t in q.ternary:
            by_op[t.op.name] = by_op.get(t.op.name, 0) + 1
            by_target[t.target.name] = by_target.get(t.target.name, 0) + 1
        layers = sorted({t.layer for t in q.ternary})
        lines.append("  ternary ops: " + ", ".join(f"{k}={v}" for k, v in sorted(by_op.items())))
        lines.append("  ternary targets: " + ", ".join(f"{k}={v}" for k, v in sorted(by_target.items())))
        lines.append("  ternary layers: " + _ranges(layers))
    if q.gains:
        lines.append("  gains: " + ", ".join(
            f"L{g.layer}/{g.target.name}/E{g.expert}[{g.index}]x{g.scale:g}" for g in q.gains[:8]))
    if q.biases:
        groups: dict[tuple, int] = {}
        for b in q.biases:
            groups[(b.layer, b.target.name, b.pass_mask, b.flags)] = \
                groups.get((b.layer, b.target.name, b.pass_mask, b.flags), 0) + 1
        lines.append("  biases (layer/target/pass_mask/flags -> n):")
        for (layer, target, pm, flags), n in sorted(groups.items()):
            extra = []
            if flags & BIAS_FLAG_THINK_ONLY:
                extra.append("think_only")
            if flags & BIAS_FLAG_NO_CD_TAIL:
                extra.append("no_cd_tail")
            if target == "CTRL_LATENT":
                extra.append(f"ctrl={(flags >> BIAS_CTRL_SHIFT) & 3}")
            lines.append(f"    L{layer:<2} {target:<13} pass=0x{pm:02x} flags=0x{flags:02x}"
                         f"{(' [' + ','.join(extra) + ']') if extra else ''} n={n}")
    if q.pbs:
        groups = {}
        for p in q.pbs:
            groups[(p.kind.name, p.layer, p.op.name)] = groups.get((p.kind.name, p.layer, p.op.name), 0) + 1
        lines.append("  pb: " + ", ".join(f"{k[0]}@L{k[1]}/{k[2]}x{v}" for k, v in sorted(groups.items())))
    if q.gates:
        for i, g in enumerate(q.gates):
            lp = exec_to_layer_pass(g.exec)
            extra = ""
            if isinstance(g.params, RouteSoftParams):
                extra = f" exps={[e for e, _, _ in g.params.exps]}"
            elif isinstance(g.params, ProbeParams):
                extra = f" dim={len(g.params.w)} theta={g.params.theta:g} gamma={g.params.gamma:g}"
            lines.append(f"  gate[{i}] {g.kind.name} exec={g.exec} (L{lp[0]}/P{lp[1]}) "
                         f"combine={g.combine.name} flags=0x{g.flags:02x}{extra}")
    if q.ctrlscales:
        lines.append("  ctrlscale: " + ", ".join(
            f"L{c.layer}/ctrl{c.ctrl}/pass0x{c.pass_mask:02x} k={c.kappa:g}" for c in q.ctrlscales))
    if q.lowranks:
        lines.append("  lowrank: " + ", ".join(
            f"L{lr.layer}/{lr.target.name} r={lr.r} pass=0x{lr.pass_mask:02x}" for lr in q.lowranks))
    if q.logits:
        ranked = sorted(q.logits, key=lambda lg: -abs(lg.delta))[:top_logits]
        names = []
        for lg in ranked:
            name = tokenizer.token(lg.tok) if tokenizer is not None else None
            shown = repr(name) if name is not None else str(lg.tok)
            names.append(f"{shown}{lg.delta:+.3f}")
        lines.append("  logit: " + " ".join(names))
    if q.meta:
        lines.append("  meta: " + json.dumps(_meta_dict(q.meta), sort_keys=True))
    return "\n".join(lines)


def _ranges(values: list[int]) -> str:
    if not values:
        return "-"
    out, start, prev = [], values[0], values[0]
    for v in values[1:]:
        if v == prev + 1:
            prev = v
            continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = v
    out.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(out)


def fingerprint(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- CLI
def _cli(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qualia_io", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="print sections, flags and records")
    p_ins.add_argument("path")
    p_ins.add_argument("--json", action="store_true", help="dump every record as JSON")
    p_ins.add_argument("--meta", action="store_true", help="only the META block")
    p_ins.add_argument("--gguf", help="GGUF/tokenizer.json for logit token names")

    p_com = sub.add_parser("compose", help="merge cartridges in order")
    p_com.add_argument("out")
    p_com.add_argument("parts", nargs="+")
    p_com.add_argument("--ternary-policy", choices=("dedupe", "all"), default="dedupe")
    p_com.add_argument("--meta", help="META JSON string or @file")
    p_com.add_argument("--name", help="shorthand for a META {name: ...} block")

    p_dif = sub.add_parser("diff", help="compare two cartridges")
    p_dif.add_argument("a")
    p_dif.add_argument("b")
    p_dif.add_argument("--json", action="store_true")
    p_dif.add_argument("--max-items", type=int, default=8)

    p_val = sub.add_parser("validate", help="structural (and optionally strict) checks")
    p_val.add_argument("path")
    p_val.add_argument("--strict", action="store_true")
    p_val.add_argument("--gguf", help="checkpoint GGUF: bound logit-bias tokens by its vocab size")
    p_val.add_argument("--quiet", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "inspect":
        q = QualiaFile.load(args.path)
        if args.meta:
            print(json.dumps(_meta_dict(q.meta), indent=1, sort_keys=True))
        elif args.json:
            print(json.dumps({**q.to_dict(), "path": str(args.path),
                              "sha256": fingerprint(args.path)}, indent=1))
        else:
            tok = None
            if args.gguf:
                from tools.mi import vocab as _vocab
                tok = _vocab.Vocab.load(args.gguf)
            print(describe(q, tokenizer=tok))
        return 0
    if args.cmd == "compose":
        meta = None
        if args.meta:
            meta = Path(args.meta[1:]).read_text() if args.meta.startswith("@") else args.meta
            if not _valid_meta(meta):
                raise QualiaError("--meta is not valid JSON")
        elif args.name:
            meta = json.dumps({"name": args.name}, separators=(",", ":"))
        q = merge_paths(args.parts, meta=meta, ternary_policy=args.ternary_policy)
        q.save(args.out)
        print(f"wrote {args.out} ({len(q.to_bytes()):,} B): {describe(q).splitlines()[0]}")
        return 0
    if args.cmd == "diff":
        rec = diff(QualiaFile.load(args.a), QualiaFile.load(args.b), max_items=args.max_items)
        if args.json:
            print(json.dumps(rec, indent=1, default=str))
            return 0 if rec["identical"] else 1
        print(f"a={args.a}\nb={args.b}")
        for name, sec in rec.items():
            if name in ("identical", "meta"):
                continue
            print(f"  {name:<10} n={sec['n_a']}/{sec['n_b']} only_a={sec['n_only_a']} "
                  f"only_b={sec['n_only_b']} changed={sec['n_changed']}")
            for item in sec["changed"]:
                print(f"    ~ {item['a']} -> {item['b']}")
            for key in sec["only_a"]:
                print(f"    - {key}")
            for key in sec["only_b"]:
                print(f"    + {key}")
        if not rec["meta"]["equal"]:
            print("  meta differs")
        print("identical" if rec["identical"] else "different")
        return 0 if rec["identical"] else 1
    if args.cmd == "validate":
        try:
            q = QualiaFile.load(args.path, validate=False)
            n_vocab = n_vocab_from_gguf(args.gguf) if args.gguf else N_VOCAB
            q.validate(strict=args.strict, n_vocab=n_vocab)
        except QualiaError as exc:
            print(f"{args.path}: INVALID: {exc}", file=sys.stderr)
            return 1
        if not args.quiet:
            print(f"{args.path}: OK (strict={args.strict}, sha256={fingerprint(args.path)[:16]})")
        return 0
    return 2


if __name__ == "__main__":
    if __package__ in (None, ""):        # python3 tools/mi/qualia_io.py
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        __package__ = "tools.mi"
    sys.exit(_cli())
