#!/usr/bin/env python3
"""`python3 -m tools.mi <command> ...` -- the toolchain's index.

Each module keeps its own `_cli`, so a command is also runnable as
`python3 -m tools.mi.<module>`; this only saves remembering the module names.
"""
from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "probe-io": ("probe_io", "read probe dirs, route dumps, GGUF/safetensors/npy"),
    "vocab": ("vocab", "token ids <-> text (GGUF metadata or tokenizer.json)"),
    "qualia": ("qualia_io", "QUALIA02 validate/inspect/diff/compose/merge"),
    "weightspace": ("weightspace", "attribution, cartridges, champion recipes, lever helpers"),
    "heads": ("heads", "head-level interventions + induction-head guard"),
    "circuits": ("circuits", "causal induction score + downstream influence per head (GPU)"),
    "kls": ("kls", "teacher-forced KL per corpus (codeKL / general-KL floor)"),
    "directions": ("directions", "per-exec contrast directions: DoM -> CCS -> RARE -> held-out"),
    "probes": ("probes", "fit engine gates (RouteSoft/CtrlProbe/ResProbe) from captures"),
    "arm": ("arm", "one cartridge through KL + batteries into one record"),
    "eval": ("eval_harness", "OpenAI-compatible batteries: psych/capability/sycophancy/arcs"),
}


def _usage() -> str:
    width = max(len(k) for k in COMMANDS)
    return "\n".join([f"usage: python3 -m tools.mi <command> [args]",
                      "", "commands:"] +
                     [f"  {k:<{width}}  {d}" for k, (_m, d) in sorted(COMMANDS.items())])


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(_usage())
        return 0
    cmd = argv.pop(0)
    if cmd not in COMMANDS:
        print(f"unknown command {cmd!r}\n\n{_usage()}", file=sys.stderr)
        return 2
    mod = importlib.import_module(f"tools.mi.{COMMANDS[cmd][0]}")
    if not hasattr(mod, "_cli"):
        print(f"{COMMANDS[cmd][0]} has no CLI", file=sys.stderr)
        return 2
    return mod._cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
