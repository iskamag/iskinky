#!/usr/bin/env python3
"""Global target-KLD Pareto autoconfigurator for Inkling-2-Mini (`erisinky`).

Searches across all production KV/prefill/speculation/offload flags using exact engine byte
formulas (`src/paged.rs`, `src/kv4.rs`, `src/engine/mod.rs`) and empirical KLD measurements from
1-load `inkling loopkv-sweep` and `inkling kv-atlas` runs (`--loop-cd 0.35`, 96/64 real decode
tokens vs fp16 `per_loop`).

Examples:
  # Best serving config for 16K ctx x 4 streams under target KLD <= 0.020
  python3 -m tools.mi.kv_pareto --target-kld 0.020 --ctx 16384 --batch 4

  # Print the full Pareto frontier (also including upcoming Atlas options)
  python3 -m tools.mi.kv_pareto --ctx 16384 --batch 4 --frontier --include-atlas

  # Emit a ready-to-run command constrained to a 1.5 GiB KV VRAM budget
  python3 -m tools.mi.kv_pareto --target-kld 0.05 --ctx 16384 --batch 8 --vram-mib 1536 --cmd-only
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

# Exact Inkling-2-Mini geometry constants (src/engine/mod.rs, src/paged.rs, src/kv4.rs)
NKV = 8
HD = 128
KV_BLK = 32
EXT = 1024
CS_BYTES_PER_STREAM = 48 * 6656 * 3 * 4  # 3.83 MiB (N_SLOT * NCH * 3 * f32)
QUEST_SUM_BYTES = 264  # PageQuestSum per (page, slot, g)
DSPARK_VRAM_MIB = 384.0  # stock Q8_0 DSpark drafter (~354-384 MiB VRAM)

# (n_swa_slots, n_full_slots, decode_kld_fp16, decode_kld_kv4_vs_fp16, late_readers, pass0_owns_all)
# Empirical measurements from 96 real decode tokens (--loop-cd 0.35) vs fp16 per_loop:
LOOP_KV_TABLE: dict[str, tuple[int, int, float, float, int, bool]] = {
    "per_loop": (40, 8, 0.0000, 0.0080, 0, True),
    "l02f":     (30, 8, 0.0201, 0.0191, 1, True),
    "l02r":     (30, 6, 0.0297, 0.0359, 2, True),
    "l02":      (30, 6, 0.0421, 0.0470, 12, True),
    "no_swa":   (21, 8, 0.0420, 0.0449, 10, False),
    "l12":      (30, 6, 0.0657, 0.0753, 0, False),
    "last":     (20, 4, 0.2356, 0.2315, 0, False),
}

# KV precision modes: (cli_flag, swa_row_bytes, full_row_bytes, base_kld_per_loop, shipped)
# Row bytes are per single (K or V) head-row of HD=128 dims.
KV_MODES: dict[str, tuple[str, int, int, float, bool]] = {
    "fp16": ("--fp16-kv", 256, 256, 0.0000, True),
    "kv8":  ("--kv8",     128, 128, 0.0108, True),
    "kivi72":     ("--kivi72",            72,  72, 0.0090, True),   # LS-KIVI-72 all-48 (K4/V4, 36 KiB/page, 0 WHT)
    "kivi64":     ("--kivi64",            64,  64, 0.0094, True),   # PF-KIVI-64 all-48 (SWA K3/V4, Full K4/V3, 32 KiB/page, 64B CL)
    # Atlas / legacy research modes (--include-atlas):
    "kv4":        ("--kv4 [removed]",    128,  68, 0.0089, False),  # Legacy Lloyd-Max WHT-128 full + KV8 SWA
    "all48_kv4":  ("--kv4-all [removed]", 68,  68, 0.0144, False),  # Legacy Lloyd-Max WHT-128 on all 48 slots
    "full4_swa3": ("--kv4-swa3 [atlas]",  52,  68, 0.0142, False),  # 4-bit full + 3-bit SWA (worst=0.082)
    "all48_kv3":  ("--kv3-all [atlas]",   52,  52, 0.0277, False),
    "full_k4v2":  ("--kv4-v2 [atlas]",    68,  52, 0.0182, False),  # avg(68,36)=52 B/row
}

# SWA window profiles: (avg_window_tokens, add_kld, shipped)
SWA_PROFILES: dict[str, tuple[int, float, bool]] = {
    "w1024":      (1024, 0.0000, True),
    # Atlas research modes (--include-atlas; all W >= 128 per literature floor):
    "taper_mild": (464,  0.0231, False),  # Pre=1024, P0/P1=512, P2=256, Tail=128
    "taper_med":  (304,  0.0284, False),  # Pre/P0=512, P1=256, P2/Tail=128
    "taper_grad": (253,  0.0345, False),  # per-layer depth-graded 512/256/128
    "taper_agg":  (208,  0.0246, False),  # Pre=512, P0=256, P1/P2/Tail=128
    "w512":       (512,  0.0210, True),
    "w256":       (256,  0.0243, True),
    "w128":       (128,  0.0267, True),
}

# Direct joint Loop-KV x SWA-Atlas x Quant measurements (64 real decode tokens, --loop-cd 0.35,
# vs fp16 per_loop W=1024; median joint/additive ratio = 0.64x across 57 measured triples).
JOINT_KLD_TABLE: dict[tuple[str, str, str], float] = {
    # Key Pareto points from 1-load `INK_ATLAS_MODE=joint inkling kv-atlas`
    ("per_loop", "w1024", "kv4"):        0.0089,
    ("per_loop", "w1024", "kivi72"):     0.0090,
    ("per_loop", "w1024", "kivi64"):     0.0094,
    ("per_loop", "w1024", "all48_kv4"):  0.0144,
    ("per_loop", "w1024", "full4_swa3"): 0.0142,
    ("per_loop", "w1024", "all48_kv3"):  0.0277,
    ("per_loop", "w256",  "all48_kv4"):  0.0175,
    ("per_loop", "w128",  "all48_kv4"):  0.0307,
    ("per_loop", "taper_mild", "all48_kv3"): 0.0238,
    ("l02f", "w1024", "kv4"):            0.0226,
    ("l02f", "w1024", "all48_kv4"):      0.0173,
    ("l02f", "w1024", "full4_swa3"):     0.0314,
    ("l02f", "w1024", "all48_kv3"):      0.0303,
    ("l02f", "taper_med", "all48_kv4"):  0.0284,
    ("l02f", "w128",  "all48_kv4"):      0.0252,
    ("l02r", "w1024", "kv4"):            0.0380,
    ("l02r", "w1024", "all48_kv4"):      0.0244,
    ("l02r", "w1024", "full4_swa3"):     0.0237,
    ("l02r", "w1024", "all48_kv3"):      0.0428,
    ("l02r", "w512",  "all48_kv4"):      0.0298,
    ("l02r", "w256",  "all48_kv4"):      0.0348,
    ("l02r", "w128",  "all48_kv4"):      0.0419,
    ("l02r", "taper_med", "all48_kv3"):  0.0486,
    ("l02r", "taper_agg", "all48_kv3"):  0.0492,
    ("no_swa", "w1024", "kv4"):          0.0445,
    ("no_swa", "w1024", "all48_kv4"):    0.0228,
    ("no_swa", "w1024", "full4_swa3"):   0.0310,
    ("no_swa", "w1024", "all48_kv3"):    0.0431,
    ("no_swa", "w512",  "all48_kv4"):    0.0280,
    ("no_swa", "w256",  "all48_kv4"):    0.0341,
    ("no_swa", "w128",  "all48_kv4"):    0.0486,
    ("no_swa", "taper_grad", "all48_kv3"): 0.0389,
}

# Sparse full-attention top-k pages (only meaningful when ctx > 4096): (topk_pages, add_kld, kv_read_frac_at_16k)
SPARSE_OPTIONS: list[tuple[int, float, float]] = [
    (0,   0.0000, 1.00),
    (128, 0.0015, 0.28),  # 4096 far + sink + recent
    (64,  0.0045, 0.16),  # 2048 far + sink + recent
    (32,  0.0110, 0.09),  # 1024 far + sink + recent
]

# Prefill-fast option: (enabled, add_kld, prefill_speedup)
PREFILL_FAST_OPTIONS: list[tuple[bool, float, float]] = [
    (False, 0.0000, 1.00),
    (True,  0.0065, 1.18),  # measured KLD 0.004-0.009, ~1.18x prefill
]

# Speculative decoding (all lossless = 0.0 KLD!): (name, cli_flag, extra_vram_mib, decode_speedup, requires_pass0_owner)
SPEC_OPTIONS: list[tuple[str, str, float, float, bool]] = [
    ("none",    "",             0.0,             1.00, False),
    ("lookup",  "--spec-lookup", 0.0,            1.35, False),
    ("dspark",  "--dspark /models/dspark-Inkling-2-Mini-Q8_0.gguf", DSPARK_VRAM_MIB, 2.20, False),
]


@dataclass(frozen=True)
class Candidate:
    kv_mode: str
    loop_kv: str
    swa_profile: str
    sparse_topk: int
    prefill_fast: bool
    spec: str
    cpu_offload: bool
    shipped: bool
    n_swa: int
    n_full: int
    swa_mib_per_stream: float
    full_mib_per_stream: float
    total_vram_mib: float
    est_kld: float
    decode_score: float    # higher = faster relative decode throughput
    prefill_score: float   # higher = faster relative prefill throughput
    cli: str


def load_atlas_overrides(atlas_dir: Path | None) -> None:
    """Refresh empirical KLD tables from JSON dumps in `atlas_dir` if present."""
    if not atlas_dir or not atlas_dir.is_dir():
        return
    dec_fp16 = atlas_dir / "ablation_dec_fp16.json"
    dec_kv4 = atlas_dir / "ablation_dec_kv4_vs_fp16.json"
    if dec_fp16.is_file() and dec_kv4.is_file():
        f_map = {r["label"]: r["kld_ref_ours"] for r in json.loads(dec_fp16.read_text()).get("results", [])}
        k_map = {r["label"]: r["kld_ref_ours"] for r in json.loads(dec_kv4.read_text()).get("results", [])}
        for name, (ns, nf, df, dk, lr, p0) in list(LOOP_KV_TABLE.items()):
            # Keep refined L16+L17 presets unless exact label matches
            if name in ("l02", "l12", "last") and name in f_map and name in k_map:
                LOOP_KV_TABLE[name] = (ns, nf, float(f_map[name]), float(k_map[name]), lr, p0)
    q_path = atlas_dir / "kv_atlas_quant.json"
    if q_path.is_file():
        qm = {r["label"]: r["kld_ref_ours"] for r in json.loads(q_path.read_text()).get("results", [])}
        if "all48:kv8" in qm:
            cli, sb, fb, _, sh = KV_MODES["kv8"]
            KV_MODES["kv8"] = (cli, sb, fb, float(qm["all48:kv8"]), sh)
        if "all48:kv4" in qm:
            cli, sb, fb, _, sh = KV_MODES["all48_kv4"]
            KV_MODES["all48_kv4"] = (cli, sb, fb, float(qm["all48:kv4"]), sh)
        if "all48:kv3" in qm:
            cli, sb, fb, _, sh = KV_MODES["all48_kv3"]
            KV_MODES["all48_kv3"] = (cli, sb, fb, float(qm["all48:kv3"]), sh)
    s_path = atlas_dir / "kv_atlas_swa.json"
    if s_path.is_file():
        sm = {r["label"]: r["kld_ref_ours"] for r in json.loads(s_path.read_text()).get("results", [])}
        for w, key in [(512, "grp:all_swa(40):W512"), (256, "grp:all_swa(40):W256"), (128, "grp:all_swa(40):W128")]:
            if key in sm:
                SWA_PROFILES[f"w{w}"] = (w, float(sm[key]), True)
    kivi_path = atlas_dir / "kv_atlas_kivi_final.json"
    if kivi_path.is_file():
        km = {r["label"]: r["kld_ref_ours"] for r in json.loads(kivi_path.read_text()).get("results", [])}
        if "PF-KIVI64_fp8m" in km:
            cli, sb, fb, _, sh = KV_MODES["kivi64"]
            KV_MODES["kivi64"] = (cli, sb, fb, float(km["PF-KIVI64_fp8m"]), sh)
            JOINT_KLD_TABLE[("per_loop", "w1024", "kivi64")] = float(km["PF-KIVI64_fp8m"])
        if "KIVI72_all" in km:
            cli, sb, fb, _, sh = KV_MODES["kivi72"]
            KV_MODES["kivi72"] = (cli, sb, fb, float(km["KIVI72_all"]), sh)
            JOINT_KLD_TABLE[("per_loop", "w1024", "kivi72")] = float(km["KIVI72_all"])
    j_path = atlas_dir / "kv_atlas_joint.json"
    if j_path.is_file():
        q_alias = {
            "fp16": "fp16",
            "full4_swa8": "kv4",
            "all_kv4": "all48_kv4",
            "full4_swa3": "full4_swa3",
            "all_kv3": "all48_kv3",
        }
        for r in json.loads(j_path.read_text()).get("results", []):
            lk = r.get("loop_kv")
            sw = r.get("swa_profile")
            qp = q_alias.get(r.get("quant_profile", ""))
            if lk and sw and qp:
                JOINT_KLD_TABLE[(lk, sw, qp)] = float(r["kld_ref_ours"])


def estimate_kld(kv_mode: str, loop_kv: str, swa_profile: str, sparse_topk: int, prefill_fast: bool) -> float:
    """Combine empirical decode KLD components (using direct joint measurement when available)."""
    sp_add = next(a for k, a, _ in SPARSE_OPTIONS if k == sparse_topk)
    pf_add = 0.0065 if prefill_fast else 0.0
    if (loop_kv, swa_profile, kv_mode) in JOINT_KLD_TABLE:
        return JOINT_KLD_TABLE[(loop_kv, swa_profile, kv_mode)] + sp_add + pf_add
    _, _, _, kv_base_kld, _ = KV_MODES[kv_mode]
    _, _, lkv_fp16, lkv_kv4, _, _ = LOOP_KV_TABLE[loop_kv]
    _, swa_add, _ = SWA_PROFILES[swa_profile]
    if kv_mode == "fp16":
        base = lkv_fp16 + swa_add
    elif kv_mode == "kv4":
        base = lkv_kv4 + (0.64 * swa_add if swa_add > 0.0 else 0.0)
    else:
        # Calibrated sub-additivity (median joint/additive = 0.64x across 57 measured triples)
        active = sum(1 for x in (kv_base_kld, lkv_fp16, swa_add) if x > 0.0)
        raw = kv_base_kld + lkv_fp16 + swa_add
        base = 0.68 * raw if active >= 2 else raw
    return base + sp_add + pf_add


def enumerate_candidates(
    ctx: int,
    batch: int,
    *,
    include_atlas: bool = False,
    allow_dspark: bool = True,
    cpu_offload: bool = True,
    command: str = "serve-paged",
    qualia: str | None = None,
    port: int = 8090,
) -> list[Candidate]:
    out: list[Candidate] = []
    n_full_pages = math.ceil(ctx / KV_BLK)

    for kv_name, (kv_flag, swa_rb, full_rb, _, kv_shipped) in KV_MODES.items():
        if not include_atlas and not kv_shipped:
            continue
        for lkv_name, (n_swa, n_full, _, _, late_readers, p0_owns) in LOOP_KV_TABLE.items():
            for swa_name, (avg_win, _, swa_shipped) in SWA_PROFILES.items():
                if not include_atlas and not swa_shipped:
                    continue
                # SWA pages per stream (min(ctx, avg_win) + 1 boundary page)
                swa_toks = min(ctx, avg_win) + KV_BLK
                swa_mib = (n_swa * 2 * NKV * swa_toks * swa_rb) / (1024 * 1024)
                full_mib = (n_full * 2 * NKV * ctx * full_rb) / (1024 * 1024)
                cs_mib = CS_BYTES_PER_STREAM / (1024 * 1024)

                for topk, _, sp_read_frac in SPARSE_OPTIONS:
                    if topk > 0 and ctx <= 4096:
                        continue
                    if topk > 0 and topk >= n_full_pages:
                        continue
                    quest_mib = (n_full_pages * n_full * NKV * QUEST_SUM_BYTES) / (1024 * 1024) if topk > 0 else 0.0
                    for pf_fast, _, pf_sp in PREFILL_FAST_OPTIONS:
                        for spec_name, spec_flag, spec_vram, spec_sp, req_p0 in SPEC_OPTIONS:
                            if spec_name == "dspark" and not allow_dspark:
                                continue
                            if req_p0 and not p0_owns:
                                continue
                            # Total VRAM for B concurrent streams + Quest summaries + DSpark
                            kv_total_mib = batch * (swa_mib + full_mib + cs_mib + quest_mib) + spec_vram
                            est_kld = estimate_kld(kv_name, lkv_name, swa_name, topk, pf_fast)

                            # Relative decode throughput score (bandwidth-aware + speculation)
                            kv_bw_frac = (
                                (n_swa * min(ctx, avg_win) * swa_rb + n_full * ctx * full_rb * sp_read_frac)
                                / (40 * min(ctx, EXT) * 256 + 8 * ctx * 256)
                            )
                            # At 16K ctx, KV traffic is ~15-30% of decode step time; late-reader bak adds tiny ~0.3%/slot
                            kv_step_factor = 1.0 / (0.78 + 0.22 * kv_bw_frac + 0.002 * late_readers)
                            dec_score = kv_step_factor * spec_sp
                            pf_score = pf_sp * (1.0 / (0.94 + 0.06 * kv_bw_frac))

                            shipped = kv_shipped and swa_shipped
                            parts = []
                            if lkv_name != "per_loop":
                                parts.append(f"INK_LOOP_KV={lkv_name}")
                            cmd = f"inkling {command} -m /models/Inkling-2-Mini-AD-IQ4_XS.gguf {kv_flag}"
                            if swa_name != "w1024":
                                if swa_name in ("w512", "w256", "w128"):
                                    cmd += f" --swa-window {swa_name[1:]}"
                                else:
                                    cmd += f" --swa-profile {swa_name}"
                            if topk > 0:
                                cmd += f" --sparse-topk {topk}"
                            if pf_fast:
                                cmd += " --prefill-fast"
                            if spec_flag:
                                cmd += f" {spec_flag}"
                            if cpu_offload and command in ("serve-paged", "batch-paged"):
                                cmd += " --cpu-offload"
                            if qualia:
                                cmd += f" --qualia {qualia}"
                            cmd += f" --loop-cd 0.35 -c {ctx}"
                            if command in ("serve-paged", "batch-paged"):
                                cmd += f" -b {batch}"
                            if command == "serve-paged":
                                cmd += f" --port {port}"
                            full_cli = (" ".join(parts) + " " + cmd).strip()

                            out.append(Candidate(
                                kv_mode=kv_name,
                                loop_kv=lkv_name,
                                swa_profile=swa_name,
                                sparse_topk=topk,
                                prefill_fast=pf_fast,
                                spec=spec_name,
                                cpu_offload=cpu_offload,
                                shipped=shipped,
                                n_swa=n_swa,
                                n_full=n_full,
                                swa_mib_per_stream=round(swa_mib, 1),
                                full_mib_per_stream=round(full_mib, 1),
                                total_vram_mib=round(kv_total_mib, 1),
                                est_kld=round(est_kld, 6),
                                decode_score=round(dec_score, 3),
                                prefill_score=round(pf_score, 3),
                                cli=full_cli,
                            ))
    return out


def pareto_frontier(cands: Iterable[Candidate]) -> list[Candidate]:
    """Return non-dominated candidates minimizing (est_kld, total_vram_mib) and maximizing (decode_score, prefill_score)."""
    items = list(cands)
    front: list[Candidate] = []
    for a in items:
        dominated = False
        for b in items:
            if b is a:
                continue
            no_worse = (
                b.est_kld <= a.est_kld + 1e-9
                and b.total_vram_mib <= a.total_vram_mib + 1e-6
                and b.decode_score >= a.decode_score - 1e-9
                and b.prefill_score >= a.prefill_score - 1e-9
            )
            strictly_better = (
                b.est_kld < a.est_kld - 1e-9
                or b.total_vram_mib < a.total_vram_mib - 1e-6
                or b.decode_score > a.decode_score + 1e-9
                or b.prefill_score > a.prefill_score + 1e-9
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(a)
    front.sort(key=lambda c: (c.est_kld, c.total_vram_mib, -c.decode_score))
    return front


def select_best(
    cands: list[Candidate],
    *,
    target_kld: float,
    vram_mib: float | None = None,
    objective: str = "balanced",
) -> Candidate | None:
    feasible = [
        c for c in cands
        if c.est_kld <= target_kld + 1e-9 and (vram_mib is None or c.total_vram_mib <= vram_mib + 1e-6)
    ]
    if not feasible:
        return None
    if objective == "vram":
        return min(feasible, key=lambda c: (c.total_vram_mib, c.est_kld, -c.decode_score))
    if objective == "speed":
        return max(feasible, key=lambda c: (c.decode_score * 0.7 + c.prefill_score * 0.3, -c.total_vram_mib, -c.est_kld))
    # balanced: normalize VRAM saving, decode speed, prefill speed, and KLD headroom
    min_v = min(c.total_vram_mib for c in feasible)
    max_v = max(c.total_vram_mib for c in feasible)
    max_d = max(c.decode_score for c in feasible)
    max_p = max(c.prefill_score for c in feasible)
    def score(c: Candidate) -> float:
        v_norm = 1.0 - (c.total_vram_mib - min_v) / max(max_v - min_v, 1.0)
        d_norm = c.decode_score / max(max_d, 1e-6)
        p_norm = c.prefill_score / max(max_p, 1e-6)
        k_norm = 1.0 - c.est_kld / max(target_kld, 1e-6)
        return 0.40 * v_norm + 0.35 * d_norm + 0.15 * p_norm + 0.10 * k_norm
    return max(feasible, key=score)


def verify_live(cand: Candidate, corpus: str, container: str = "ink") -> str:
    """Measure live decode KLD of a shipped candidate via `inkling loopkv-sweep` under `gpuq`."""
    if not cand.shipped:
        raise ValueError(f"cannot live-verify unshipped Atlas mode: {cand.kv_mode}/{cand.swa_profile}")
    kv_flag = KV_MODES[cand.kv_mode][0]
    cmd = (
        f"INK_VRAM_RESERVE=536870912 INK_SWEEP_DECODE=32 "
        f"INK_SWEEP_PLANS={cand.loop_kv} /w/erisinky/target/release/inkling loopkv-sweep "
        f"-m /models/Inkling-2-Mini-AD-IQ4_XS.gguf {kv_flag} --loop-cd 0.35 -c 4096 -n 3100 -f {corpus}"
    )
    proc = subprocess.run(
        ["docker", "exec", "-w", "/w/erisinky", container,
         "python3", "-m", "tools.mi.gpuq", "run", "--eta", "45",
         "--note", f"kv_pareto verify {cand.kv_mode}+{cand.loop_kv}", "--", "bash", "-c", cmd],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-1500:])
    return proc.stdout


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Target-KLD Pareto autoconfigurator for Inkling-2-Mini")
    ap.add_argument("--target-kld", type=float, default=0.025, help="Max allowed decode KLD vs fp16 per_loop (default 0.025)")
    ap.add_argument("--ctx", type=int, default=16384, help="Context length per stream (default 16384)")
    ap.add_argument("--batch", "-b", type=int, default=4, help="Concurrent streams (default 4)")
    ap.add_argument("--vram-mib", type=float, default=None, help="Optional max KV+drafter VRAM budget in MiB")
    ap.add_argument("--objective", choices=["balanced", "vram", "speed"], default="balanced")
    ap.add_argument("--command", choices=["serve-paged", "batch-paged", "run"], default="serve-paged")
    ap.add_argument("--qualia", default=None, help="Optional .qualia cartridge path to include in emitted CLI")
    ap.add_argument("--no-dspark", action="store_true", help="Exclude DSpark drafter (~384 MiB VRAM)")
    ap.add_argument("--no-cpu-offload", action="store_true", help="Omit --cpu-offload")
    ap.add_argument("--include-atlas", action="store_true", help="Also explore unshipped Atlas modes (all48_kv4, tapered SWA, etc.)")
    ap.add_argument("--frontier", action="store_true", help="Print the compact VRAM-vs-KLD Pareto frontier")
    ap.add_argument("--atlas-dir", type=Path, default=Path("target/mi"), help="Optional directory with kv_atlas/ablation JSONs")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    ap.add_argument("--cmd-only", action="store_true", help="Print only the selected command line")
    ap.add_argument("--verify", action="store_true", help="Live-verify the selected shipped config on GPU via gpuq")
    ap.add_argument("--corpus", default="target/mi/loopkv_corpus.txt", help="Corpus path inside container for --verify")
    args = ap.parse_args(argv)

    load_atlas_overrides(args.atlas_dir)
    cands = enumerate_candidates(
        args.ctx, args.batch,
        include_atlas=args.include_atlas,
        allow_dspark=not args.no_dspark,
        cpu_offload=not args.no_cpu_offload,
        command=args.command,
        qualia=args.qualia,
    )
    best = select_best(cands, target_kld=args.target_kld, vram_mib=args.vram_mib, objective=args.objective)

    if args.cmd_only:
        if best is None:
            print("NO_FEASIBLE_CONFIG", file=sys.stderr)
            return 1
        print(best.cli)
        return 0

    # Compact 2D (est_kld, total_vram_mib) frontier per spec mode for crisp display
    front = pareto_frontier(cands)
    if args.json:
        print(json.dumps({
            "query": vars(args) | {"atlas_dir": str(args.atlas_dir)},
            "selected": asdict(best) if best else None,
            "frontier_count": len(front),
            "frontier": [asdict(c) for c in front[:25]],
        }, indent=2))
        return 0 if best else 1

    print(f"=== Inkling-2-Mini KV Pareto Autoconfig (ctx={args.ctx}, B={args.batch}, target_KLD<={args.target_kld:.4f}, obj={args.objective}"
          + (f", vram<={args.vram_mib:.0f} MiB" if args.vram_mib else "") + ") ===")
    if best is None:
        print("No feasible config satisfies both --target-kld and --vram-mib! Try raising --target-kld or adding --no-dspark / --include-atlas.")
        return 1

    tag = "" if best.shipped else " [ATLAS-RESEARCH]"
    print(f"\nSelected{tag}: kv={best.kv_mode}  loop_kv={best.loop_kv} ({best.n_swa}S+{best.n_full}F)  swa={best.swa_profile}  "
          f"sparse={best.sparse_topk}  pf_fast={best.prefill_fast}  spec={best.spec}")
    print(f"  est_KLD={best.est_kld:.4f} | KV/stream={best.swa_mib_per_stream:.1f} MiB SWA + {best.full_mib_per_stream:.1f} MiB full "
          f"| total VRAM ({args.batch} streams)={best.total_vram_mib:.0f} MiB ({best.total_vram_mib/1024:.2f} GiB)")
    print(f"  rel speed: decode={best.decode_score:.2f}x  prefill={best.prefill_score:.2f}x")
    print(f"\nCommand:\n  {best.cli}")

    if args.frontier:
        # Collapse to the clean 2D (KLD, VRAM) frontier at best speed for readability
        kld_vram_front: list[Candidate] = []
        best_v = float("inf")
        for c in sorted(cands, key=lambda x: (x.est_kld, x.total_vram_mib, -x.decode_score)):
            if c.total_vram_mib < best_v - 1.0:
                kld_vram_front.append(c)
                best_v = c.total_vram_mib
        print(f"\n--- 2D Quality-vs-VRAM Pareto Frontier ({len(kld_vram_front)} points, ctx={args.ctx}, B={args.batch}) ---")
        print(f"{'KLD':>7}  {'VRAM(MiB)':>9}  {'SWA+Full/s':>12}  {'kv':<10} {'loop_kv':<8} {'swa':<17} {'sp':>3} {'pf':>2} {'spec':<6} {'dec':>5} {'status'}")
        for c in kld_vram_front:
            st = "shipped" if c.shipped else "atlas"
            print(f"{c.est_kld:7.4f}  {c.total_vram_mib:9.0f}  {c.swa_mib_per_stream:5.1f}+{c.full_mib_per_stream:<5.1f}  "
                  f"{c.kv_mode:<10} {c.loop_kv:<8} {c.swa_profile:<17} {c.sparse_topk:>3} {'Y' if c.prefill_fast else '-':>2} "
                  f"{c.spec:<6} {c.decode_score:4.2f}x {st}")

    if args.verify:
        print("\n--- Live GPU verification ---")
        print(verify_live(best, args.corpus))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
