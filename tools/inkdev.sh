#!/usr/bin/env bash
# Unified build, test, harness, gate, A/B benchmark, and GPU debug helper for erisinky (ROCm).
# Works from the host (auto-runs inside the `ink` container) OR from inside the container.
# Always serializes GPU jobs on `/w/.inkling-gpu.lock` and uses worktree-local `CARGO_TARGET_DIR`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_NAME="$(basename "$REPO_DIR")"
CONTAINER="${INK_CONTAINER:-ink}"
MODEL="${INK_MODEL:-/models/Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf}"
VRAM_RESERVE="${INK_VRAM_RESERVE:-536870912}"
GPU_ARCH="${INK_GPU_ARCH:-gfx1030}"
LOCK_FILE="/w/.inkling-gpu.lock"

# Detect if we're already inside the container (/w exists and matches repo)
IN_CONTAINER=0
if [[ "$REPO_DIR" == /w/* ]]; then
  IN_CONTAINER=1
  W_REPO="$REPO_DIR"
else
  W_REPO="/w/$REPO_NAME"
fi
TARGET_DIR="${CARGO_TARGET_DIR:-$W_REPO/target}"

usage() {
  cat <<'EOF'
Usage: tools/inkdev.sh <command> [args...]

Build & invariants:
  gen                         Run hip/gen.py and assert clean git diff on src/kernels.hip
  build                       Build release binary + fp16/kv8 .so kernels (worktree-local target)
  unit [filter]               Run cargo test --release --lib (CPU-only, no GPU lock)

GPU validation (auto-locked on /w/.inkling-gpu.lock, INK_VRAM_RESERVE=512 MiB):
  harness [iq4|paged|loopcd|attn|all]
                              Build & run hip/gemmtest harnesses (default: all -> iq4, paged fp16+kv8, loopcd)
  gate [--kv8] [--paged] [--strict-only] [--default-only]
                              Run both ref/iq4xs-gate.md prompts with --loop-cd 0 and check char-exact parity
  test <suite> [--kv8] [--paged] [--full] [-- extra-args...]
                              Run one of the 5 consolidated GPU suites (paged_core, serve_e2e,
                              specdec_exact, disk_tier_e2e, misc_kernels); pass a subtest filter after --
  nobs-e2e [--port N]         Fast live nobs agent tool-calling smoke test against serve-paged --kv4
  check-all                   Full pre-commit gate: gen + build + unit + harness all + gate

Benchmarking & debugging:
  bench [inkling-args...]     Run `inkling bench` (default: -m $MODEL -n 64 -c 2048 --effort none)
  ab <binA> <binB> [--pairs N] [-- bench-args...]
                              Run N-pair (default 3) interleaved A/B benchmark and print paired deltas
  kmoepfq [args...]           Run `inkling kmoepfq`
  prof [inkling-args...]      Run `rocprofv3 --kernel-trace --stats -- ./target/release/inkling ...`
  vram                        Show GPU VRAM usage and any active GPU processes inside `ink`
  clean-gpu                   Kill leftover inkling/harness/test processes inside `ink`
EOF
}

# Run a command inside the container (or directly if already in it), with optional extra -e VAR=VAL args.
# Usage: run_in_ink [--gpu] [-e K=V ...] -- <cmd...>
run_in_ink() {
  local need_gpu=0
  local envs=(
    -e "CARGO_TARGET_DIR=$TARGET_DIR"
    -e "INK_VRAM_RESERVE=$VRAM_RESERVE"
    -e "INK_GPU_ARCH=$GPU_ARCH"
    -e "LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/core-10.0/lib"
  )
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --gpu) need_gpu=1; shift ;;
      -e) envs+=(-e "$2"); shift 2 ;;
      --) shift; break ;;
      *) break ;;
    esac
  done

  if [[ $IN_CONTAINER -eq 1 ]]; then
    local kv
    for ((i=0; i<${#envs[@]}; i+=2)); do
      kv="${envs[i+1]}"
      export "${kv%%=*}=${kv#*=}"
    done
    cd "$W_REPO"
    if [[ $need_gpu -eq 1 ]]; then
      flock "$LOCK_FILE" "$@"
    else
      "$@"
    fi
  else
    if [[ $need_gpu -eq 1 ]]; then
      docker exec -w "$W_REPO" "${envs[@]}" "$CONTAINER" flock "$LOCK_FILE" "$@"
    else
      docker exec -w "$W_REPO" "${envs[@]}" "$CONTAINER" "$@"
    fi
  fi
}

cmd_gen() {
  run_in_ink -- python3 hip/gen.py src/kernels.hip src/kernels_meta.txt src/kernels.metal src/prefill.metal
  git -C "$REPO_DIR" diff --exit-code src/kernels.hip src/kernels_meta.txt
  echo "[inkdev] gen OK (src/kernels.hip clean)"
}

cmd_build() {
  run_in_ink -- cargo build --release
  echo "[inkdev] build OK ($TARGET_DIR/release/inkling)"
}

cmd_unit() {
  local filt="${1:-}"
  if [[ -n "$filt" ]]; then
    run_in_ink -- cargo test --release --lib "$filt" -- --nocapture
  else
    run_in_ink -- cargo test --release --lib
  fi
}

cmd_harness() {
  local which="${1:-all}"
  local build_dir="$TARGET_DIR/gemmtest"
  local script="set -euo pipefail; mkdir -p '$build_dir'; cd hip/gemmtest"
  local common="-O3 --offload-arch=$GPU_ARCH -I ../../src -I ../../hip"

  add_iq4() {
    script+="; echo '=== iq4test ==='; hipcc $common -o '$build_dir/iq4' iq4test.hip && '$build_dir/iq4'"
  }
  add_paged() {
    script+="; echo '=== pagedtest (fp16) ==='; hipcc $common -o '$build_dir/paged' pagedtest.hip && '$build_dir/paged'"
    script+="; echo '=== pagedtest (-DKV8) ==='; hipcc $common -DKV8 -o '$build_dir/paged_kv8' pagedtest.hip && '$build_dir/paged_kv8'"
  }
  add_loopcd() {
    script+="; echo '=== loopcd ==='; hipcc $common -o '$build_dir/loopcd' loopcd.hip && '$build_dir/loopcd'"
  }
  add_attn() {
    script+="; echo '=== attntest ==='; hipcc $common -o '$build_dir/attn' attntest.hip && '$build_dir/attn'"
  }

  case "$which" in
    all) add_iq4; add_paged; add_loopcd ;;
    iq4) add_iq4 ;;
    paged) add_paged ;;
    loopcd) add_loopcd ;;
    attn) add_attn ;;
    *) echo "unknown harness: $which (expected iq4|paged|loopcd|attn|all)" >&2; exit 2 ;;
  esac

  run_in_ink --gpu -- bash -c "$script"
}

cmd_gate() {
  local kv8=0 paged=0 modes=("default" "strict")
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --kv8) kv8=1; shift ;;
      --paged) paged=1; shift ;;
      --strict-only) modes=("strict"); shift ;;
      --default-only) modes=("default"); shift ;;
      *) echo "unknown gate flag: $1" >&2; exit 2 ;;
    esac
  done

  local exp1='The user asks to say hello in French. Need answer concise. French greeting: "Bonjour" ('
  local exp2='The user asks a simple factual question: "The capital of France'
  local bin="$TARGET_DIR/release/inkling"
  local fail=0

  for mode in "${modes[@]}"; do
    for idx in 1 2; do
      local prompt n exp
      if [[ $idx -eq 1 ]]; then
        prompt="Say hello in French."; n=24; exp="$exp1"
      else
        prompt="The capital of France is"; n=16; exp="$exp2"
      fi
      local envs=()
      local args=(run -m "$MODEL" -p "$prompt" -n "$n" -c 1024 --greedy --effort none --loop-cd 0)
      [[ "$mode" == "strict" ]] && envs+=(-e "INK_STRICT_PARITY=1")
      [[ $paged -eq 1 ]] && envs+=(-e "INK_PAGED_KV=1")
      [[ $kv8 -eq 1 ]] && args+=(--kv8)

      local tag="${mode}$([[ $kv8 -eq 1 ]] && echo '-kv8')$([[ $paged -eq 1 ]] && echo '-paged')-p${idx}"
      local raw got
      raw="$(run_in_ink --gpu "${envs[@]}" -- "$bin" "${args[@]}" 2>/dev/null)"
      got="$(printf '%s' "$raw" | sed -e 's/\x1b\[[0-9;]*m//g')"
      if [[ "$got" == "$exp" ]]; then
        printf '[gate] %-28s MATCH\n' "$tag"
      else
        printf '[gate] %-28s FAIL\n  want: %q\n  got : %q\n' "$tag" "$exp" "$got" >&2
        fail=1
      fi
    done
  done
  return $fail
}

cmd_test() {
  if [[ $# -lt 1 ]]; then
    echo "usage: tools/inkdev.sh test <suite> [--kv8] [--paged] [--full] [-- extra-args...]" >&2
    exit 2
  fi
  local suite="$1"; shift
  local envs=(-e "INK_MODEL=$MODEL")
  local extra=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --kv8) envs+=(-e "INK_KV8=1"); shift ;;
      --paged) envs+=(-e "INK_PAGED_KV=1" -e "KV8Q_PAGED=1"); shift ;;
      --full) envs+=(-e "PAGED_PF_FULL=1" -e "PAGED_DISK_FULL=1"); shift ;;
      --) shift; extra+=("$@"); break ;;
      *) extra+=("$1"); shift ;;
    esac
  done
  run_in_ink --gpu "${envs[@]}" -- cargo test --release --test "$suite" -- --ignored --nocapture --test-threads=1 "${extra[@]}"
}

cmd_bench() {
  local bin="$TARGET_DIR/release/inkling"
  local chunk="${INK_CHUNK:-1024}"
  if [[ $# -eq 0 ]]; then
    run_in_ink --gpu -e "INK_CHUNK=$chunk" -- "$bin" bench -m "$MODEL" -f ref/long_prompt.txt -n 64 -c 2048 --effort none
  else
    run_in_ink --gpu -e "INK_CHUNK=$chunk" -- "$bin" bench -m "$MODEL" "$@"
  fi
}

cmd_ab() {
  if [[ $# -lt 2 ]]; then
    echo "usage: tools/inkdev.sh ab <binA> <binB> [--pairs N] [--paged] [--kv8] [-- bench-args...]" >&2
    exit 2
  fi
  local bin_a="$1" bin_b="$2"; shift 2
  local pairs=3 chunk="${INK_CHUNK:-1024}"
  local envs=(-e "INK_CHUNK=$chunk")
  local bench_args=(-m "$MODEL" -f ref/long_prompt.txt -n 64 -c 2048 --effort none)
  local custom_args=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --pairs) pairs="$2"; shift 2 ;;
      --paged) envs+=(-e "INK_PAGED_KV=1"); shift ;;
      --kv8) bench_args+=(--kv8); shift ;;
      --) shift; bench_args=(-m "$MODEL" "$@"); custom_args=1; break ;;
      *) echo "unknown ab flag: $1 (pass bench args after --)" >&2; exit 2 ;;
    esac
  done
  [[ $custom_args -eq 1 ]] || true

  echo "[ab] A=$bin_a"
  echo "[ab] B=$bin_b"
  echo "[ab] pairs=$pairs chunk=$chunk args=${bench_args[*]}"

  local out_a=() out_b=()
  for ((p=1; p<=pairs; p++)); do
    local ra rb
    ra="$(run_in_ink --gpu "${envs[@]}" -- "$bin_a" bench "${bench_args[@]}" 2>&1 | grep '^prompt ' || true)"
    rb="$(run_in_ink --gpu "${envs[@]}" -- "$bin_b" bench "${bench_args[@]}" 2>&1 | grep '^prompt ' || true)"
    echo "pair $p A: $ra"
    echo "pair $p B: $rb"
    out_a+=("$ra")
    out_b+=("$rb")
  done

  python3 - "${out_a[@]}" "---" "${out_b[@]}" <<'PY'
import re, statistics, sys
args = sys.argv[1:]
sep = args.index("---")
al, bl = args[:sep], args[sep+1:]
pat = re.compile(r"prompt\s+\d+\s+tok:\s+([\d.]+)\s+ms\s+([\d.]+)\s+tok/s\s+\|\s+decode\s+\d+\s+tok:\s+([\d.]+)\s+ms\s+([\d.]+)\s+tok/s")
pms_a, pms_b, dtps_a, dtps_b = [], [], [], []
for a, b in zip(al, bl):
    ma, mb = pat.search(a), pat.search(b)
    if not (ma and mb): continue
    pms_a.append(float(ma.group(1))); pms_b.append(float(mb.group(1)))
    dtps_a.append(float(ma.group(4))); dtps_b.append(float(mb.group(4)))
if not pms_a:
    print("[ab] could not parse bench lines"); sys.exit(1)
pf_deltas = [(b - a) / a * 100.0 for a, b in zip(pms_a, pms_b)]
dc_deltas = [(b - a) / a * 100.0 for a, b in zip(dtps_a, dtps_b)]
print(f"[ab] prefill ms   median A={statistics.median(pms_a):.1f} B={statistics.median(pms_b):.1f} | paired delta median={statistics.median(pf_deltas):+.2f}% (lower=faster)")
print(f"[ab] decode tok/s median A={statistics.median(dtps_a):.2f} B={statistics.median(dtps_b):.2f} | paired delta median={statistics.median(dc_deltas):+.2f}% (higher=faster)")
PY
}

cmd_kmoepfq() {
  local bin="$TARGET_DIR/release/inkling"
  run_in_ink --gpu -- "$bin" kmoepfq -m "$MODEL" "$@"
}

cmd_prof() {
  local bin="$TARGET_DIR/release/inkling"
  run_in_ink --gpu -- rocprofv3 --kernel-trace --stats -- "$bin" "$@"
}

cmd_vram() {
  run_in_ink -- bash -c "rocm-smi --showmeminfo vram 2>/dev/null || true; echo '--- active inkling/test procs ---'; ps -eo pid,stat,rss,etime,comm,args | awk '\$2 !~ /^Z/' | grep -E 'inkling|paged|iq4|scr_reloc|kvcache|dense_disk' | grep -v grep || true"
}

cmd_clean_gpu() {
  run_in_ink -- bash -c "pkill -9 -f 'target/release/(inkling|deps/)' 2>/dev/null || true; pkill -9 -f 'gemmtest/(iq4|paged|loopcd|attn)' 2>/dev/null || true; sleep 0.5; rocm-smi --showmeminfo vram 2>/dev/null || true"
}

cmd_nobs_e2e() {
  local port=8090
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --port) port="$2"; shift 2 ;;
      *) echo "unknown nobs-e2e flag: $1" >&2; exit 2 ;;
    esac
  done
  command -v nobs >/dev/null 2>&1 || { echo "[nobs-e2e] nobs binary not found on host" >&2; exit 1; }
  local bin="$TARGET_DIR/release/inkling"
  local tmpd; tmpd="$(mktemp -d /tmp/nobs-e2e.XXXXXX)"
  trap "cmd_clean_gpu >/dev/null 2>&1 || true; rm -rf '$tmpd'" RETURN EXIT
  docker exec -d "$CONTAINER" bash -lc "cd '$W_REPO' && INK_VRAM_RESERVE='$VRAM_RESERVE' INK_PAGE_SPLIT=0.45 '$bin' serve-paged -m '$MODEL' --kv4 --cpu-offload -c 16384 -b 4 --port '$port' --effort low >/tmp/nobs-e2e-server.log 2>&1"
  for _ in $(seq 1 40); do
    curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
    sleep 0.5
  done
  curl -sf "http://127.0.0.1:$port/health" >/dev/null || { echo "[nobs-e2e] server failed to start" >&2; exit 1; }
  (cd "$tmpd" && nobs --run -u --model local:Inkling-2-Mini-Uncensored-AD-IQ4_XS.gguf -p "Write fib.py with fib(n) returning the nth Fibonacci number, run python3 -c 'import fib; assert fib.fib(10)==55; print(\"OK\")', and reply with OK.")
  local stats; stats="$(curl -sf "http://127.0.0.1:$port/stats")"
  echo "[nobs-e2e] stats: $stats"
  test -f "$tmpd/fib.py" || { echo "[nobs-e2e] FAIL: fib.py was not created" >&2; exit 1; }
  python3 -c "import sys, json; s=json.loads(sys.argv[1]); assert s['completed']>=2 and s['cached_prefix_tokens']>0, s; print(f\"[nobs-e2e] PASS: {s['completed']} turns, cached={s['cached_prefix_tokens']}/{s['prompt_tokens']+s['cached_prefix_tokens']} tok\")" "$stats"
}

main() {
  if [[ $# -lt 1 ]]; then usage; exit 2; fi
  local cmd="$1"; shift
  case "$cmd" in
    gen) cmd_gen "$@" ;;
    build) cmd_build "$@" ;;
    unit) cmd_unit "$@" ;;
    harness) cmd_harness "$@" ;;
    gate) cmd_gate "$@" ;;
    test) cmd_test "$@" ;;
    nobs-e2e) cmd_nobs_e2e "$@" ;;
    bench) cmd_bench "$@" ;;
    ab) cmd_ab "$@" ;;
    kmoepfq) cmd_kmoepfq "$@" ;;
    prof) cmd_prof "$@" ;;
    vram) cmd_vram "$@" ;;
    clean-gpu) cmd_clean_gpu "$@" ;;
    check-all)
      cmd_gen
      cmd_build
      cmd_unit
      cmd_harness all
      cmd_gate
      ;;
    -h|--help|help) usage ;;
    *) echo "unknown command: $cmd" >&2; usage; exit 2 ;;
  esac
}

main "$@"
