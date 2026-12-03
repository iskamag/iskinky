#!/usr/bin/env python3
"""Activation / route / weight-space I/O for MI on both backends.

Local `erisinky` (RX 6800) and cloud PyTorch/JAX runs write the same logical objects:

  * `inkling probe`  -> DIR/<tap>.npy ([n_tokens, n_execs, dim]) + DIR/meta.json
  * `inkling routes --ref F`      -> text (`P tok` / `G tok e0,...;...`, 48 execs per row)
  * `inkling routes --scores --ref F.jsonl` -> per-token per-exec top8 + raw router logits
  * cloud (`fast_loader.capture_batched_residuals`) -> {exec: [B*T, E]} or [T, 48, E]
  * weights: GGUF (IQ4_XS/IQ4_NL/Q8_0/F16/BF16/F32) or HF safetensors

`fast_loader.EXEC_MAP` order is `exec` order (prelude 0-5, loop P0/P1/P2, coda 42-47);
`src/qualia.rs::exec_of` is the single source of truth and is re-exported here as
`exec_of` / `exec_to_layer_pass`. Route dumps are in execution order, never slot order.

Numpy is imported lazily: the GGUF metadata reader and the npy header parser work
without it, so `vocab.py` stays dependency-free.
"""
from __future__ import annotations

import json
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

try:  # package import; the fallback keeps `python3 tools/mi/probe_io.py` working
    from tools.mi.qualia_io import N_EXEC, QUALIA_E, exec_of, exec_to_layer_pass
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.mi.qualia_io import N_EXEC, QUALIA_E, exec_of, exec_to_layer_pass

__all__ = [
    "GgufFile", "TensorInfo", "SafetensorsFile", "ProbeDump", "RouteScores", "RouteText",
    "read_npy", "write_npy", "read_npy_header", "write_probe_dir", "save_direction",
    "load_direction", "dequantize", "to_numpy", "exec_of", "exec_to_layer_pass", "GGML_TYPES",
]


def _np():
    import numpy as np
    return np


# ================================================================ GGUF
GGML_F32, GGML_F16, GGML_Q8_0, GGML_IQ4_NL, GGML_IQ4_XS, GGML_BF16 = 0, 1, 8, 20, 23, 30
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
    27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 39: "MXFP4",
}
# (values per block, bytes per block)
GGML_BLOCK = {GGML_F32: (1, 4), GGML_F16: (1, 2), GGML_BF16: (1, 2), GGML_Q8_0: (32, 34),
              GGML_IQ4_NL: (32, 18), GGML_IQ4_XS: (256, 136), 28: (1, 8)}
# llama.cpp kvalues_iq4nl, identical to src/hip_iq4.hip:KV_IQ4NL
IQ4_CODEBOOK = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
                 10: "<Q", 11: "<q", 12: "<d"}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]        # ggml order: dims[0] is the contiguous row length
    ggml_type: int
    offset: int

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(reversed(self.dims))

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.ggml_type, str(self.ggml_type))

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        per, size = self._block()
        if self.n_elements % per:
            raise ValueError(f"{self.name}: {self.n_elements} elements not a multiple of {per}")
        return self.n_elements // per * size

    def _block(self) -> tuple[int, int]:
        try:
            return GGML_BLOCK[self.ggml_type]
        except KeyError:
            raise ValueError(f"{self.name}: unsupported ggml type {self.type_name} "
                             f"({self.ggml_type}); dequantize it upstream") from None


class GgufFile:
    """Streaming GGUF reader: metadata, tensor table, raw and dequantized slices."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._f = open(self.path, "rb")
        try:
            self._parse()
        except Exception:
            self._f.close()
            raise

    # ------------------------------------------------------------ metadata
    def _parse(self) -> None:
        f = self._f
        if f.read(4) != b"GGUF":
            raise ValueError(f"{self.path}: not a GGUF file")
        (self.version,) = struct.unpack("<I", f.read(4))
        if self.version not in (2, 3):
            raise ValueError(f"{self.path}: unsupported GGUF version {self.version}")
        self.n_tensors, self.n_kv = struct.unpack("<QQ", f.read(16))
        self.kv: dict[str, object] = {}
        for _ in range(self.n_kv):
            key = self._string()
            self.kv[key] = self._value(struct.unpack("<I", f.read(4))[0])
        self.tensors: dict[str, TensorInfo] = {}
        for _ in range(self.n_tensors):
            name = self._string()
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", f.read(12))
            self.tensors[name] = TensorInfo(name, tuple(dims), ggml_type, offset)
        align = int(self.kv.get("general.alignment", 32) or 32)
        self.data_start = (f.tell() + align - 1) // align * align

    def _string(self) -> str:
        (n,) = struct.unpack("<Q", self._f.read(8))
        return self._f.read(n).decode("utf-8", "replace")

    def _value(self, vtype: int):
        if vtype in _GGUF_SCALARS:
            fmt = _GGUF_SCALARS[vtype]
            return struct.unpack(fmt, self._f.read(struct.calcsize(fmt)))[0]
        if vtype == 8:
            return self._string()
        if vtype == 9:
            etype, n = struct.unpack("<IQ", self._f.read(12))
            return [self._value(etype) for _ in range(n)]
        raise ValueError(f"unknown GGUF metadata type {vtype}")

    # ------------------------------------------------------------ tensors
    def __enter__(self) -> "GgufFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._f.close()

    def read_raw(self, name: str) -> bytes:
        info = self.tensor(name)
        self._f.seek(self.data_start + info.offset)
        return self._f.read(info.n_bytes)

    def read_rows(self, name: str, row0: int, row1: int) -> bytes:
        """Raw bytes of rows `[row0, row1)` of the outermost dimension."""
        info = self.tensor(name)
        rows = info.shape[0]
        if not 0 <= row0 < row1 <= rows:
            raise IndexError(f"{name}: rows [{row0},{row1}) outside {rows}")
        if info.n_bytes % rows:
            raise ValueError(f"{name}: tensor is not row-addressable ({info.n_bytes} B / {rows})")
        row_bytes = info.n_bytes // rows
        self._f.seek(self.data_start + info.offset + row0 * row_bytes)
        return self._f.read((row1 - row0) * row_bytes)

    def read(self, name: str, dtype=None):
        arr = dequantize(self.read_raw(name), self.tensor(name).ggml_type,
                         self.tensor(name).shape)
        return arr if dtype is None else arr.astype(dtype)

    def read_row_block(self, name: str, row0: int, row1: int, dtype=None):
        info = self.tensor(name)
        raw = self.read_rows(name, row0, row1)
        shape = (row1 - row0,) + info.shape[1:]
        arr = dequantize(raw, info.ggml_type, shape)
        return arr if dtype is None else arr.astype(dtype)

    def tensor(self, name: str) -> TensorInfo:
        try:
            return self.tensors[name]
        except KeyError:
            raise KeyError(f"{self.path.name}: no tensor {name!r}") from None

    def find(self, *needles: str) -> list[str]:
        return [n for n in self.tensors if all(x in n for x in needles)]


def dequantize(raw: bytes, ggml_type: int, shape: Sequence[int]):
    """Dequantize one GGUF tensor body to float32 (numpy array of `shape`)."""
    np = _np()
    if ggml_type == GGML_F32:
        return np.frombuffer(raw, dtype="<f4").reshape(tuple(shape)).copy()
    if ggml_type == GGML_F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(tuple(shape))
    if ggml_type == GGML_BF16:
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return bits.view(np.float32).reshape(tuple(shape))
    if ggml_type == 28:  # F64
        return np.frombuffer(raw, dtype="<f8").astype(np.float32).reshape(tuple(shape))
    if ggml_type == GGML_Q8_0:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        d = blk[:, 0:2].copy().view("<f2").astype(np.float32)
        q = blk[:, 2:34].copy().view(np.int8).astype(np.float32)
        return (q * d).reshape(tuple(shape))
    if ggml_type == GGML_IQ4_NL:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
        d = blk[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = blk[:, 2:18].copy()
        code = np.array(IQ4_CODEBOOK, dtype=np.float32)
        lo = code[qs & 0x0F]
        hi = code[qs >> 4]
        vals = np.concatenate([lo, hi], axis=1) * d
        return vals.reshape(tuple(shape))
    if ggml_type == GGML_IQ4_XS:
        blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 136)
        d = blk[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1)
        sh = blk[:, 2:4].copy().view("<u2").astype(np.uint32).reshape(-1)
        sl = blk[:, 4:8].copy()
        qs = blk[:, 8:136].copy().reshape(-1, 8, 16)
        code = np.array(IQ4_CODEBOOK, dtype=np.float32)
        # ls = low nibble of scales_l[ib/2] | ((scales_h >> 2*ib) & 3) << 4, minus 32
        low = np.empty((blk.shape[0], 8), dtype=np.uint32)
        for ib in range(8):
            low[:, ib] = (sl[:, ib >> 1] >> (4 * (ib & 1))) & 0x0F
        high = (sh[:, None] >> (2 * np.arange(8))[None, :]) & 3
        ls = (low | (high << 4)).astype(np.int32) - 32
        scale = d[:, None] * ls.astype(np.float32)
        lo = code[qs & 0x0F]
        hi = code[qs >> 4]
        vals = np.empty((blk.shape[0], 8, 32), dtype=np.float32)
        vals[:, :, 0:16] = lo * scale[:, :, None]
        vals[:, :, 16:32] = hi * scale[:, :, None]
        return vals.reshape(tuple(shape))
    raise ValueError(f"dequantize: unsupported ggml type {GGML_TYPES.get(ggml_type, ggml_type)}")


# ================================================================ safetensors
_ST_DTYPES = {"F32": "<f4", "F16": "<f2", "BF16": "<u2", "F64": "<f8", "I64": "<i8",
              "I32": "<i4", "I16": "<i2", "I8": "i1", "U8": "u1", "BOOL": "?"}


class SafetensorsFile:
    """Read-only HF safetensors accessor (the cloud artifact format)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._f = open(self.path, "rb")
        (hdr_len,) = struct.unpack("<Q", self._f.read(8))
        self.header = json.loads(self._f.read(hdr_len))
        self._base = 8 + hdr_len

    def __enter__(self) -> "SafetensorsFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._f.close()

    def keys(self) -> list[str]:
        return [k for k in self.header if k != "__metadata__"]

    def info(self, name: str) -> dict:
        return self.header[name]

    def read(self, name: str, dtype=None):
        np = _np()
        meta = self.header[name]
        start, end = meta["data_offsets"]
        dt = meta["dtype"]
        if dt not in _ST_DTYPES:
            raise ValueError(f"{name}: unsupported safetensors dtype {dt}")
        if dt == "BF16":
            self._f.seek(self._base + start)
            bits = np.frombuffer(self._f.read(end - start), dtype="<u2").astype(np.uint32) << 16
            arr = bits.view(np.float32).reshape(meta["shape"])
        else:
            arr = np.frombuffer(self._read_at(self._base + start, end - start),
                                dtype=_ST_DTYPES[dt]).reshape(meta["shape"])
        return arr.copy() if dtype is None else arr.astype(dtype)

    def _read_at(self, off: int, n: int) -> bytes:
        self._f.seek(off)
        return self._f.read(n)


# ================================================================ .npy
_NPY_DTYPES = {"<f4": "float32", "<f8": "float64", "<f2": "float16", "<i8": "int64",
               "<i4": "int32", "<i2": "int16", "|i1": "int8", "|u1": "uint8",
               "<u4": "uint32", "<u2": "uint16"}


def read_npy_header(path: str | Path) -> tuple[tuple[int, ...], str, int]:
    """`(shape, numpy dtype string, data offset)` from a .npy file."""
    with open(path, "rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError(f"{path}: not a .npy file")
        major = f.read(2)[0]
        hdr_len = struct.unpack("<H", f.read(2))[0] if major == 1 else struct.unpack("<I", f.read(4))[0]
        header = f.read(hdr_len).decode("latin1")
        off = f.tell()
    import ast
    hdr = ast.literal_eval(header)
    descr, shape = hdr["descr"], hdr["shape"]
    if hdr.get("fortran_order"):
        raise ValueError(f"{path}: fortran_order .npy is not supported (the engine rejects it too)")
    if descr not in _NPY_DTYPES:
        raise ValueError(f"{path}: unsupported .npy dtype {descr}")
    return tuple(shape), _NPY_DTYPES[descr], off


def read_npy(path: str | Path):
    np = _np()
    shape, dtype, off = read_npy_header(path)
    with open(path, "rb") as f:
        f.seek(off)
        return np.frombuffer(f.read(), dtype=dtype).reshape(shape).copy()


def write_npy(path: str | Path, arr, dtype="<f4") -> None:
    np = _np()
    data = np.ascontiguousarray(arr, dtype=dtype)
    header = f"{{'descr': '{dtype}', 'fortran_order': False, 'shape': {tuple(data.shape)}, }}"
    pad = 64 - (10 + len(header) + 1) % 64
    header = header + " " * pad + "\n"
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00")
        f.write(struct.pack("<H", len(header)))
        f.write(header.encode("latin1"))
        f.write(data.tobytes())


def to_numpy(obj):
    """Torch/JAX tensor -> numpy, without importing either framework."""
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "float"):
        obj = obj.float()
    if hasattr(obj, "numpy"):
        return obj.numpy()
    return _np().asarray(obj, dtype="float32")


# ================================================================ probes
@dataclass
class ProbeDump:
    """One `inkling probe` directory: taps x [n_tokens, n_execs, dim] + meta.json."""

    root: Path
    meta: dict
    arrays: dict[str, object] = field(default_factory=dict)

    @property
    def taps(self) -> list[str]:
        return list(self.meta.get("taps", self.arrays))

    @property
    def execs(self) -> list[int]:
        return [int(e) for e in self.meta.get("execs", [])]

    @property
    def tokens(self) -> list[int]:
        return [int(t) for t in self.meta.get("tokens", [])]

    @property
    def model(self) -> str:
        return str(self.meta.get("model", ""))

    @property
    def qualia_fp(self) -> str:
        return str(self.meta.get("qualia_fp", ""))

    @property
    def mode(self) -> str:
        """`prefill` (teacher-forced prompt rows), `decode` (generated rows) or `both`."""
        return str(self.meta.get("mode", "decode"))

    @property
    def think(self):
        """Per-row `<|content_thinking|>` state (bool array), or None for captures without it."""
        s = self.meta.get("think")
        if not s:
            return None
        if len(s) != len(self.tokens):
            raise ValueError(f"{self.root}: think has {len(s)} bits for {len(self.tokens)} rows")
        np = _np()
        return np.array([c == "1" for c in s], dtype=bool)

    @property
    def samples(self) -> list[tuple[int, int]]:
        """`[(first_row, rows)]` per captured sample; `[(0, n_tokens)]` for a single-prompt run."""
        s = self.meta.get("samples")
        if not s:
            return [(0, len(self.tokens))]
        return [(int(a), int(b)) for a, b in s]

    @classmethod
    def load(cls, root: str | Path, taps: Sequence[str] | None = None) -> "ProbeDump":
        root = Path(root)
        meta = json.loads((root / "meta.json").read_text())
        dump = cls(root, meta)
        for tap in (taps if taps is not None else meta["taps"]):
            path = root / f"{tap}.npy"
            if path.exists():
                dump.arrays[tap] = read_npy(path)
        missing = set(meta["taps"]) - set(dump.arrays) if taps is None else set(taps) - set(dump.arrays)
        if missing:
            raise FileNotFoundError(f"{root}: missing tap arrays {sorted(missing)}")
        n_tok, n_exec = len(meta.get("tokens", [])), len(meta.get("execs", []))
        for name, arr in dump.arrays.items():
            if arr.ndim != 3 or arr.shape[1] != n_exec:
                raise ValueError(f"{root / (name + '.npy')}: expected [n_tokens, {n_exec}, dim], "
                                 f"got {arr.shape}")
            if arr.shape[0] != n_tok:
                # the engine drops a whole step when no requested tap fires (`cursor == 0`),
                # so fewer rows than `meta["tokens"]` means the tap never recorded
                raise ValueError(f"{root / (name + '.npy')}: {arr.shape[0]} token rows for "
                                 f"{n_tok} tokens")
        return dump

    def tap(self, name: str):
        return self.arrays[name]

    def at(self, tap: str, exec_idx: int):
        """[n_tokens, dim] slice for one logical execution."""
        arr = self.arrays[tap]
        try:
            slot = self.execs.index(exec_idx)
        except ValueError:
            raise KeyError(f"{tap}: exec {exec_idx} not captured (have {self.execs})") from None
        return arr[:, slot, :]

    def by_exec(self, tap: str) -> dict[int, object]:
        """`{exec: [n_tokens, dim]}` — the shape `fast_loader` capture returns."""
        arr = self.arrays[tap]
        return {e: arr[:, i, :] for i, e in enumerate(self.execs)}

    def stacked(self, tap: str, fill: float = 0.0):
        """[n_tokens, 48, dim] with missing execs zero-filled (cloud-convention [T, 48, E])."""
        np = _np()
        arr = self.arrays[tap]
        dim = arr.shape[-1]
        out = np.full((arr.shape[0], N_EXEC, dim), fill, dtype="float32")
        for i, e in enumerate(self.execs):
            out[:, e, :] = arr[:, i, :]
        return out

    def sample_rows(self, tap: str):
        """Per-sample `[rows, n_exec, dim]` views of one tap (the `--prompts` file splits)."""
        arr = self.arrays[tap]
        return [arr[a:a + n] for a, n in self.samples]


def write_probe_dir(root: str | Path, *, model: str, tokens: Iterable[int],
                    taps: dict[str, object], execs: Sequence[int],
                    qualia_fp: str = "0000000000000000", mode: str = "prefill",
                    samples: Sequence[Sequence[int]] | None = None,
                    think: Sequence[bool] | str | None = None) -> ProbeDump:
    """Write a probe directory (cloud captures land in the same local layout)."""
    np = _np()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    toks = [int(t) for t in tokens]
    if mode not in ("prefill", "decode", "both"):
        raise ValueError(f"mode must be prefill|decode|both, got {mode!r}")
    for name, arr in taps.items():
        data = np.asarray(arr, dtype="float32")
        if data.ndim != 3 or data.shape[1] != len(execs):
            raise ValueError(f"{name}: expected [n_tokens, {len(execs)}, dim], got {data.shape}")
        if data.shape[0] != len(toks):
            raise ValueError(f"{name}: {data.shape[0]} token rows for {len(toks)} tokens")
        write_npy(root / f"{name}.npy", data)
    spans = [[int(a), int(b)] for a, b in (samples or [])]
    if spans:
        if sum(b for _, b in spans) != len(toks):
            raise ValueError(f"samples cover {sum(b for _, b in spans)} rows for {len(toks)} tokens")
        at = 0
        for a, b in spans:
            if a != at:
                raise ValueError(f"samples are not contiguous: {spans}")
            at += b
    think_s = think if isinstance(think, str) else ("" if think is None else "".join("1" if b else "0" for b in think))
    if think_s and len(think_s) != len(toks):
        raise ValueError(f"think has {len(think_s)} bits for {len(toks)} tokens")
    meta = {"model": model, "qualia_fp": qualia_fp, "mode": mode, "taps": list(taps),
            "execs": [int(e) for e in execs], "n_tokens": len(toks), "samples": spans,
            "think": think_s, "tokens": toks}
    (root / "meta.json").write_text(json.dumps(meta) + "\n")
    return ProbeDump.load(root)


# ================================================================ routes
@dataclass
class RouteScores:
    """`inkling routes --scores --ref F.jsonl`: per token, per exec router logits."""

    tok: object
    pos: object
    top8: object      # [T, 48, 8]
    logit: object     # [T, 48, 128]
    bias: object      # [T, 48, 128]

    @classmethod
    def load(cls, path: str | Path) -> "RouteScores":
        np = _np()
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        if not rows:
            raise ValueError(f"{path}: empty route score dump")
        n_tok = sum(1 for r in rows if r["exec"] == 0)
        n_exec = len(rows) // n_tok
        top8 = np.zeros((n_tok, n_exec, len(rows[0]["top8"])), dtype="int32")
        logit = np.zeros((n_tok, n_exec, len(rows[0]["logit"])), dtype="float32")
        bias = np.zeros_like(logit)
        tok = np.zeros(n_tok, dtype="int64")
        pos = np.zeros(n_tok, dtype="int64")
        t = -1
        for r in rows:
            e = r["exec"]
            if e == 0:
                t += 1
            tok[t] = r["tok"]
            pos[t] = r["pos"]
            top8[t, e] = r["top8"]
            logit[t, e] = r["logit"]
            bias[t, e] = r["bias"]
        return cls(tok, pos, top8, logit, bias)


@dataclass
class RouteText:
    """`inkling routes --ref F`: `P tok` rows then `G tok e0,..,e7;...` rows (exec order)."""

    prompt_tokens: list[int]
    gen_tokens: list[int]
    top8: object      # [n_gen, 48, 8]

    @classmethod
    def load(cls, path: str | Path) -> "RouteText":
        np = _np()
        prompt, gen, rows = [], [], []
        for line in Path(path).read_text().splitlines():
            if line.startswith("P "):
                prompt.append(int(line[2:]))
            elif line.startswith("G "):
                parts = line[2:].split()
                gen.append(int(parts[0]))
                groups = parts[1].split(";")
                rows.append([[int(e) for e in g.split(",")] for g in groups])
        if not rows:
            return cls(prompt, gen, np.zeros((0, N_EXEC, 8), dtype="int32"))
        return cls(prompt, gen, np.asarray(rows, dtype="int32"))


def save_direction(path: str | Path, vec, *, shape: Sequence[int] | None = None) -> None:
    """Write a direction for `inkling steer --dir` ([E] or [48, E] f32 .npy)."""
    np = _np()
    arr = np.asarray(vec, dtype="float32")
    if shape is not None:
        arr = arr.reshape(tuple(shape))
    write_npy(path, arr)


def load_direction(path: str | Path):
    return read_npy(path)


# ================================================================ CLI
def _cli(argv=None) -> int:
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="tools.mi.probe_io", description="inspect a probe capture dir")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect", help="meta, taps, shapes, samples and think balance")
    i.add_argument("dir")
    a = ap.parse_args(argv)
    d = ProbeDump.load(a.dir)
    print(f"{a.dir}: mode {d.mode}, model {d.model}, qualia {d.qualia_fp}")
    print(f"  taps {d.taps}")
    print(f"  execs {d.execs}")
    for t in d.taps:
        arr = d.tap(t)
        print(f"  {t:14s} {arr.shape} finite={bool(_np().isfinite(arr).all())} "
              f"rms={float(_np().sqrt((arr ** 2).mean())):.4f}")
    print(f"  samples {len(d.samples)} rows {d.samples}")
    th = d.think
    if th is None:
        print("  think: not captured")
    else:
        print(f"  think: {int(th.sum())}/{len(th)} rows inside <|content_thinking|>")
    return 0
