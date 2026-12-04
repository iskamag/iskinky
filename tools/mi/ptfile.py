#!/usr/bin/env python3
"""Read a plain-tensor `torch.save` file without torch.

A `.pt` is a zip: `data.pkl` (pickle of the object graph) plus one `data/<key>` blob per
storage. The pickle names `torch._utils._rebuild_tensor_v2` and a storage class; both are
resolved here to numpy, so an archive tensor can be inspected on a box with no torch
(the reason `proprioceptor_weights.pt` was unreadable in `tools/mi`).

Only what the archive writes is supported: dense tensors of f32/f16/f64/i64/i32/bool, plain
containers, and scalars. A quantized or sparse storage raises instead of returning nonsense.

    python3 -m tools.mi.ptfile ref/mechinterp-weightspace/proprioceptor_weights.pt
"""
from __future__ import annotations

import io
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

_STORAGE_DTYPES = {
    "FloatStorage": "float32", "DoubleStorage": "float64", "HalfStorage": "float16",
    "BFloat16Storage": "uint16", "LongStorage": "int64", "IntStorage": "int32",
    "ShortStorage": "int16", "ByteStorage": "uint8", "BoolStorage": "bool",
}


class _Storage:
    def __init__(self, dtype: str, blob: bytes, numel: int):
        self.array = np.frombuffer(blob, dtype=np.dtype(dtype).newbyteorder("<"), count=numel)


class _Unpickler(pickle.Unpickler):
    def __init__(self, fh, zf: zipfile.ZipFile):
        super().__init__(fh)
        self.zf = zf

    def find_class(self, module: str, name: str):
        if module == "collections" and name == "OrderedDict":
            import collections
            return collections.OrderedDict
        if module.startswith("torch"):
            if name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if name in _STORAGE_DTYPES:
                return ("storage", _STORAGE_DTYPES[name])
            if name in ("_rebuild_parameter", "_rebuild_tensor"):
                return (lambda *a, **_k: a[0] if name == "_rebuild_parameter" else _rebuild_tensor_v2(*a))
            raise NotImplementedError(f"torch object {module}.{name} is not a plain tensor")
        return super().find_class(module, name)

    def persistent_load(self, pid):
        kind, storage = pid[0], pid[1]
        if kind != "storage" or not (isinstance(storage, tuple) and storage[0] == "storage"):
            raise NotImplementedError(f"unsupported persistent id {pid[0]!r}/{storage!r}")
        dtype = storage[1]
        key, numel = pid[2], int(pid[4])
        names = self.zf.namelist()
        return _Storage(dtype, self.zf.read(next(n for n in names if n.endswith(f"/data/{key}"))), numel)


def _rebuild_tensor_v2(storage, offset, size, stride, *_rest):
    flat = storage.array[int(offset):]
    view = np.lib.stride_tricks.as_strided(
        flat, shape=tuple(int(s) for s in size),
        strides=tuple(int(s) * flat.itemsize for s in stride))
    return np.array(view)


def load(path: str | Path) -> dict:
    """The saved object graph, tensors as numpy arrays."""
    with zipfile.ZipFile(path) as zf:
        return _Unpickler(io.BytesIO(zf.read(next(n for n in zf.namelist() if n.endswith("data.pkl")))), zf).load()


def leaves(obj, prefix: str = "") -> dict:
    """Flatten a nested dict of arrays into `{"W_prop": ..., "a.b": ...}`."""
    out: dict[str, np.ndarray] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(leaves(v, f"{prefix}{k}."))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(leaves(v, f"{prefix}{i}."))
    else:
        out[prefix.rstrip(".")] = obj
    return out


def tensors(obj) -> dict[str, np.ndarray]:
    """Only the array leaves."""
    return {k: v for k, v in leaves(obj).items() if isinstance(v, np.ndarray)}


def _cli(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__.splitlines()[0] + "\n\nusage: python3 -m tools.mi.ptfile FILE.pt")
        return 2
    for name, val in leaves(load(argv[0])).items():
        if isinstance(val, np.ndarray):
            print(f"{name:24s} {str(val.shape):14s} {val.dtype}  "
                  f"min {val.min():+.4g} max {val.max():+.4g}")
        else:
            print(f"{name:24s} {'scalar':14s} {type(val).__name__:8s} {val!r}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
