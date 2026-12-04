#!/usr/bin/env python3
"""Where the `ink` container sees the files this checkout names.

The container mounts the workspace root at `/w`, so every checkout under it -- the main one or a
`git worktree` beside it -- is `/w/<checkout dir>/...` (the same convention as `tools/inkdev.sh`,
which runs `/w/$REPO_NAME`). Paths outside the checkout pass through unchanged: they are either
already container paths or live on another mount.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
INK_MOUNT = "/w"
MAIN_CHECKOUT = INK_MOUNT + "/erisinky"


def container_path(path: str | Path, repo_root: str | Path | None = None) -> str:
    """Host path (absolute, or relative to the checkout) -> its path inside the `ink` container."""
    root = Path(repo_root or REPO).resolve()
    p = Path(path)
    if p.is_absolute():
        try:
            p = p.resolve().relative_to(root)
        except ValueError:
            return str(path)
    else:
        p = (root / p).resolve()
        if not p.is_relative_to(root):
            raise ValueError(f"{path} is outside {root}; pass a container path instead")
        p = p.relative_to(root)
    return f"{INK_MOUNT}/{root.name}/{p}"


def engine_binary(repo_root: str | Path | None = None) -> str:
    """`MI_BIN`, else this checkout's own build if it has one, else the main checkout's (shared cache)."""
    if os.environ.get("MI_BIN"):
        return os.environ["MI_BIN"]
    root = Path(repo_root or REPO).resolve()
    own = root / "target" / "release" / "inkling"
    return container_path(own, root) if own.exists() else MAIN_CHECKOUT + "/target/release/inkling"


HOST_MODEL_DIRS = (Path("/models"), Path.home() / "AI")   # where the container mount lives on the host


def gguf_host(path: str | Path | None = None, name: str = "Inkling-2-Mini-AD-IQ4_XS.gguf") -> Path:
    """The checkpoint on the host: `MI_GGUF_HOST`, `path`, else the first mounted model directory.

    The container mounts the host's model directory at `/models`, so the same name is looked up
    on the host beside the checkout's home (never inside `/models`, which only exists in `ink`).
    """
    if path or os.environ.get("MI_GGUF_HOST"):
        p = Path(path or os.environ["MI_GGUF_HOST"])
    else:
        p = next((d / name for d in HOST_MODEL_DIRS if (d / name).exists()), HOST_MODEL_DIRS[0] / name)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; set MI_GGUF_HOST to the checkpoint on the host")
    return p
