# AGENTS

- Read `ROCM.md`, `docs/research.md`, `docs/paged-kv.md`, `docs/iq4-xs-kernels.md` before changing anything.
- Target file: IQ4_XS. Never benchmark the Q4_K_M file unless asked.
- Work in the `ink` container (`/w/erisinky`, models at `/models`); one GPU job at a time, `flock /tmp/inkling-gpu.lock`, kill leftovers.
- Never edit generated `src/kernels.hip`; regenerate with `python3 hip/gen.py ...` and require `git diff --exit-code src/kernels.hip`.
- Hand-written kernels live in `src/hip_*.hip`.
- Before commit: both gate modes (`ref/iq4xs-gate.md`) and `hip/gemmtest` `ALL OK`.
- Perf claims need interleaved A/B, 3 pairs. Numbers go in commit messages, never docs. `INK_SKIP` is not attribution.
- Do not revisit `ROCM.md` "Measured and rejected" without a new measurement.
- One feature branch/worktree per task. No merge, push or amend without review. Commit body = mechanism + validation.
- No 4-bit activations. KV compression is a separate, quality-gated decision.
- `--kv8` needs a `-DKV8` kernel build; it is currently unsafe. Do not enable it.
- Route dumps are in execution order, not slot order; see `docs/research.md`.
- Use `INK_VRAM_RESERVE=536870912` on the dev card.
- Keep docs to stable facts: no tok/s, ms or TMAC/s tables.
