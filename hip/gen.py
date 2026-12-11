
#!/usr/bin/env python3
"""Translate the Metal Shading Language kernels of erisinky into HIP.

MSL is clang C++ with vector extensions, so the kernel bodies are reused verbatim: the
translation is (a) type/address-space renames, (b) an impl function plus an `extern "C"
__global__` wrapper per kernel that unpacks Metal's buffer-slot bindings, and (c) a
compatibility header (msl_compat.h) providing MSL vectors, simd_* collectives and atomics.

Kernels that use Metal-only matrix hardware (simdgroup_matrix / MetalPerformancePrimitives)
are skipped: the ROCm port provides its own k_gemm / k_moe_gemm in hip_gemm.hip. Upstream
kernels with no call site in the HIP engine are skipped too (see DEAD).
"""
import os, re, sys

BUILTIN = {
    "threadgroup_position_in_grid": {
        "uint":  "blockIdx.x",
        "uint2": "mk_v2u(blockIdx.x, blockIdx.y)",
        "uint3": "mk_v3u(blockIdx.x, blockIdx.y, blockIdx.z)",
    },
    "thread_index_in_threadgroup": {"ushort": "((ushort)threadIdx.x)", "uint": "((uint)threadIdx.x)"},
    "simdgroup_index_in_threadgroup": {"ushort": "((ushort)(threadIdx.x >> 5))", "uint": "((uint)(threadIdx.x >> 5))"},
    "thread_index_in_simdgroup": {"ushort": "((ushort)(threadIdx.x & 31))", "uint": "((uint)(threadIdx.x & 31))"},
    "threadgroups_per_grid": {
        "uint":  "gridDim.x",
        "uint2": "mk_v2u(gridDim.x, gridDim.y)",
        "uint3": "mk_v3u(gridDim.x, gridDim.y, gridDim.z)",
    },
    "simdgroups_per_threadgroup": {"ushort": "((ushort)(blockDim.x >> 5))", "uint": "((uint)(blockDim.x >> 5))"},
    "thread_position_in_grid": {
        "uint": "((uint)(blockIdx.x * blockDim.x + threadIdx.x))",
        "uint2": "mk_v2u(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y)",
        "uint3": "mk_v3u(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y, blockIdx.z * blockDim.z + threadIdx.z)",
    },
    "threads_per_threadgroup": {
        "uint": "((uint)blockDim.x)",
        "uint2": "mk_v2u(blockDim.x, blockDim.y)",
        "uint3": "mk_v3u(blockDim.x, blockDim.y, blockDim.z)",
    },
}

RENAME = [
    ("packed_char4", "p_c4"), ("packed_uchar4", "p_uc4"), ("packed_ushort4", "p_us4"),
    ("packed_ushort3", "p_us3"), ("packed_uint3", "p_u3"),
    ("half2", "v2h"), ("half4", "v4h"), ("half", "h16"),
    ("float2", "v2f"), ("float3", "v3f"), ("float4", "v4f"),
    ("uint4", "v4u"), ("int4", "v4i"), ("uint2", "v2u"), ("uint3", "v3u"), ("int2", "v2i"),
    ("char4", "v4c"), ("uchar4", "v4uc"), ("ushort4", "v4us"),
]
CTOR = ["v4f", "v2f", "v3f", "v4h", "v2h", "v4u", "v4i", "v4c", "v4uc", "v4us"]

# kernels that need Metal matrix hardware; the port implements k_gemm/k_moe_gemm itself
# decode kernels the ROCm port implements by hand (src/hip_dec.hip); excluded from the translation
# so the generated module does not export a second, slower copy under the same name
REPLACED = ("k_mv", "k_moe_gu", "k_moe_down")

# upstream kernels with no call site in the HIP engine, and what dispatches instead. Keeping them
# out of the generated module means the exported symbol table equals what the engine can launch.
DEAD = {
    "k_ctrl_down": "replaced by the k_mv control-down path",
    "k_ctrl_apply": "replaced by k_ctrl_apply_f16 (hip_dec.hip) and k_ctrl_apply_b",
    "k_topk": "replaced by k_topk_b + k_moe_route",
    "k_norm": "folded into k_ctrl_apply_f16 (hip_dec.hip)",
    "k_tohalf": "no HIP caller",
    "k_moe_route3": "replaced by k_moe_route",
    "k_moe_comb_h": "replaced by k_moe_comb_b",
}
# arg structs only the DEAD kernels use (CtrlArgs/CtrlJob stay: hip_dec.hip takes them too)
DEAD_TYPES = ("NormJob", "NormArgs", "Route3Args", "ToHalfArgs")

SKIP_MARKERS = ("simdgroup_", "matmul2d", "tensor<", "mpp::", "GemmOp", "dextents", "array<", "execution_simdgroups", "HSeg", "MoeGemmHArgs", "GemmHArgs")

# weight bases are absolute pointers in the ROCm port (see tier.rs): drop the `W +` offset arithmetic
PATCHES = [
    ("W + base + ", "(const uchar *)base + "),
    ("down_rows(W + base + ", "down_rows((const uchar *)base + "),
    ("W + (ulong(a.w_hi) << 32 | a.w_lo)", "(const uchar *)(ulong(a.w_hi) << 32 | a.w_lo)"),
]


# host instantiations the translated MSL needs but gen.py cannot see (the [[host_name]] lines are stripped
# before parsing). k_mix_b's grid matches this model's depth-mix bound: n_s <= 5 for inkling2_loop
# (BLOCK=6, LOOP_START=6, LOOP_END=18), asserted in engine/decode.rs::mix_job_off.
EXTRA_INSTS = {
    "k_mix_b": [(f"k_mix_b_{ns}_{nq}", f"{ns}, {nq}, false") for ns in range(1, 6) for nq in (1, 3, 4)]
              + [("k_mix_b_id", "1, 1, true")],
}


def scrub_metal_only(text):
    """Drop top-level declarations that need Metal's matrix hardware (replaced by hand-written HIP)."""
    out, lines, i = [], text.splitlines(True), 0
    while i < len(lines):
        if any(m in lines[i] for m in SKIP_MARKERS):
            j, bal, brace = i, 0, False
            while j < len(lines):
                code = lines[j].split("//")[0]
                for ch in code:
                    if ch == '{':
                        bal += 1; brace = True
                    elif ch == '}':
                        bal -= 1
                j += 1
                if brace:
                    if bal <= 0:
                        break
                elif code.rstrip().endswith(';'):
                    break
            i = j
            continue
        out.append(lines[i]); i += 1
    return "".join(out)


def scrub_types(text, names):
    """Drop top-level one-line `struct Name { ... };` declarations."""
    pat = re.compile(r'^struct (?:' + '|'.join(map(re.escape, names)) + r')\s*\{[^\n]*\n', re.M)
    return pat.sub('', text)



# ------------------------------------------------------------------------------------------------
# Hand-written hooks for weight types the Metal sources do not know (src/hip_iq4.hip).
#
# The IQ4_NL / IQ4_XS dequantizers and the Q8_0 embedding row live in src/hip_iq4.hip, which is
# #included at the end of the generated module like hip_dec.hip. The four places the generated code has
# to call them cannot come from Metal (the Metal backend does not implement these types), so they are
# injected here -- once, deterministically, with an assert each so that a change in the Metal source
# fails the generation loudly instead of silently dropping the IQ4 support.
def hook_iq4(merged):
    def sub1(pattern, repl, what, flags=0):
        nonlocal merged
        new, n = re.subn(pattern, repl, merged, count=1, flags=flags)
        if n != 1:
            raise SystemExit(f"hip/gen.py hook: {what} not found in the generated text -- the Metal source "
                             f"changed; fix the hook (and src/hip_iq4.hip) rather than the output")
        merged = new

    # EmbedArgs gains the tensor type (all Rust call sites set it; see engine::EmbedArgs)
    sub1(r'struct EmbedArgs \{ ([^}]*?)float eps; \};',
         r'struct EmbedArgs { \1uint ty; float eps; };   // ty: ggml type of token_embd (hook: hip/gen.py)',
         "EmbedArgs struct")
    # MoeArgs gains the gate/up tensor type (k_moe_gu picks its dot from it; see engine::MoeArgs)
    sub1(r'(\n    uint gu_lo, gu_hi, gu_expert_bytes, gu_row_bytes;\n)',
         r'\1    uint gu_type;   // ggml type of ffn_gate_up_exps (hook: hip/gen.py)\n',
         "MoeArgs gu fields")
    # deq16: forward declarations (hip_iq4.hip is included after deq16) + the two dispatch arms. The hooks
    # run before the MSL->HIP rewrite, so the anchor is the Metal signature.
    sub1(r'inline void deq16\(device const uchar \* row, uint wtype, uint k0, thread half \* out\) \{',
         '// IQ4 dequantizers: defined in the hand-written src/hip_iq4.hip, included at the end (hook: hip/gen.py)\n'
         'inline void deq16_iq4nl(device const uchar * row, uint k0, thread half * out);\n'
         'inline void deq16_iq4xs(device const uchar * row, uint k0, thread half * out);\n'
         'inline void deq16(device const uchar * row, uint wtype, uint k0, thread half * out) {\n'
         '    if (wtype == 23) { deq16_iq4xs(row, k0, out); return; }\n'
         '    if (wtype == 20) { deq16_iq4nl(row, k0, out); return; }',
         "deq16 definition")
    # k_embed: a Q8_0 token_embd row (prototype first: hip_iq4.hip is included after this function)
    sub1(r'__device__ __forceinline__ void k_embed_impl\(',
         '__device__ __forceinline__ void k_embed_q8(const uchar * row, const uchar * PB, float * A, const EmbedArgs & a, '
         'uint slot, ushort tid, ushort sg, ushort lane, float * sh);   // hook: hip/gen.py\n'
         '__device__ __forceinline__ void k_embed_impl(', "k_embed_impl definition")
    sub1(r'(\n    const ulong off = \(ulong\(a\.emb_hi\) << 32 \| a\.emb_lo\) \+ \(ulong\) t \* a\.row_bytes;\n)',
         r'\1    if (a.ty == 8) { k_embed_q8(W + off, PB, A, a, tok, tid, sg, lane, sh); return; }   // hook: hip/gen.py\n',
         "k_embed row offset")
    return merged

# ------------------------------------------------------------------------------------------------
# Hand-written prefill attention (src/hip_attn.hip).
#
# k_attn_b is the mechanical translation of prefill.metal's fp32 attention kernel; the whole body is
# replaced by a forwarder to k_attn_b_h in src/hip_attn.hip (fdot2 score dot, register-blocked value
# pass, same masks/clip/sink/epilogue). The Metal kernel stays the reference the hand-written one has
# to compute, so its load-bearing lines are asserted by name: if the mask, the sliding-window start,
# the relative-bias clip, the sink, the zero-logit softmax seed or the epilogue changes there,
# generation stops instead of silently running a kernel that computes something else.
ATTN_ANCHORS = [
    ("causal + window mask", "if (j < nk && tt < nq && kp <= qp && (a.window == 0 || qp - kp < a.window)) {"),
    ("sliding-window start", "const uint kstart = (a.window > 0 && pfirst + 1 > a.window) ? pfirst + 1 - a.window : 0;"),
    ("relative-bias clip", "if (dist < EXT) for (int r = 0; r < NREL; r++) acc += rs[row][r] * relb[dist * NREL + r];"),
    ("sink subtraction", "s = acc - sk[row];"),
    ("zero-logit sink seed", "for (int r = 0; r < AQT * 3; r++) { m[r] = 0.0f; l[r] = 1.0f; }"),
    ("epilogue", "A[a.out_off + i] = o[r] / l[r] * sigm(A[a.gate_off + i]);"),
]
# note: the hook runs before the MSL -> HIP rewrite, so this is the stripped-but-not-yet-renamed spelling
# (uint2 stays uint2 here and becomes v2u in the output)
ATTN_SIG = ("__device__ __forceinline__ void k_attn_b_impl(const uchar * PB, float * A, kv_t * KV, "
            "AttnBArgs & a, uint2 tgp, ushort tid) {")

def hook_attn(merged):
    if merged.count(ATTN_SIG) != 1:
        raise SystemExit("hip/gen.py hook: k_attn_b_impl(uchar*, float*, kv_t*, AttnBArgs&, uint2, ushort) is "
                         "not in the generated text exactly once -- the Metal source changed; fix the hook "
                         "(and src/hip_attn.hip) rather than the output")
    i = merged.index(ATTN_SIG)
    j, depth = i + len(ATTN_SIG), 1
    while depth:
        if merged[j] == '{': depth += 1
        elif merged[j] == '}': depth -= 1
        j += 1
    body = merged[i:j]
    for what, anchor in ATTN_ANCHORS:
        if anchor not in body:
            raise SystemExit(f"hip/gen.py hook: the Metal attention kernel's {what} changed -- "
                             f"{anchor!r} is gone from k_attn_b; src/hip_attn.hip computes that part too")
    fwd = (ATTN_SIG + "\n    k_attn_b_h(PB, A, KV, a, tgp, tid);\n}")
    return (merged[:i]
            + "// prefill attention: implemented by hand in src/hip_attn.hip (see hip/gen.py hook_attn)\n"
            + "__device__ __forceinline__ void k_attn_b_h(const uchar * PB, float * A, kv_t * KV, "
              "AttnBArgs & a, v2u tgp, ushort tid);\n"
            + fwd + merged[j:])


def split_params(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([{": depth += 1
        elif ch in ")]}": depth -= 1
        if ch == "," and depth == 0:
            out.append(cur); cur = ""
        else:
            cur += ch
    if cur.strip(): out.append(cur)
    return [p.strip() for p in out]


def strip_addr(t):
    for w in ("device", "constant", "threadgroup", "thread"):
        t = re.sub(r'\b' + w + r'\b', ' ', t)
    return " ".join(t.split())


def parse_params(name, params):
    """-> (typed param list, [(slot, local decl, arg name)], [builtin decls])"""
    typed, locals_, args, builtins = [], [], [], []
    nbuf = 1
    for p in params:
        m = re.match(r'^(.*?)\b(\w+)\s*(?:\[\[(.*?)\]\])?\s*$', p, re.S)
        ty, nm, attr = m.group(1).strip(), m.group(2), (m.group(3) or "").strip()
        ty_c = strip_addr(ty)
        if ty_c[:1].isdigit() or ty_c.startswith("<"):
            ty_c = ty  # template value parameter (rare)
        typed.append(f"{ty_c} {nm}")
        args.append(nm)
        if attr.startswith("buffer("):
            idx = int(attr[7:-1])
            nbuf = max(nbuf, idx + 1)
            if ty_c.endswith("&"):
                base = ty_c[:-1].strip()
                locals_.append(f"    {base} & {nm} = *({base} *)__b{idx};")
            else:
                locals_.append(f"    {ty_c} {nm} = ({ty_c})__b{idx};")
        else:
            key = attr.split(",")[0].strip()
            if key not in BUILTIN or ty_c not in BUILTIN[key]:
                raise SystemExit(f"no mapping for '{ty_c}' '{key}' in kernel {name}")
            locals_.append(f"    {ty_c} {nm} = {BUILTIN[key][ty_c]};")
    return typed, locals_, args, nbuf


def rewrite(src):
    s = src
    s = re.sub(r'^\s*#include\s+<(metal_stdlib|metal_tensor|MetalPerformancePrimitives/[^>]*)>\s*$', '', s, flags=re.M)
    s = re.sub(r'^\s*using namespace metal;\s*$', '', s, flags=re.M)
    s = re.sub(r'\[\[(buffer|threadgroup_position_in_grid|thread_index_in_threadgroup|simdgroup_index_in_threadgroup|thread_index_in_simdgroup|threadgroups_per_grid|simdgroups_per_threadgroup|thread_position_in_grid|threads_per_threadgroup)[^\]]*\]\]', '', s)
    s = re.sub(r'(?m)^(\s*)threadgroup\b', r'\1__shared__', s)
    s = re.sub(r';\s*threadgroup\b', '; __shared__', s)
    s = re.sub(r'\bthreadgroup\b', '', s)
    s = re.sub(r'\b(device|constant|thread)\b', '', s)
    s = re.sub(r'\bmem_flags::mem_threadgroup\b', '0', s)
    s = re.sub(r'\bmem_flags::mem_device\b', '0', s)
    s = re.sub(r'\bmemory_order_\w+\b', '0', s)
    s = re.sub(r'atomic_thread_fence\([^;]*?\)', '__threadfence()', s)
    s = re.sub(r'(?m)^#define MIXB\b.*$', '', s)
    s = re.sub(r'(?m)^MIXB\(.*$', '', s)
    s = re.sub(r'\b(\d+\.\d*|\d*\.\d+|\d+)h\b', r'\1f16', s)
    for a, b in RENAME:
        s = re.sub(r'\b' + a + r'\b', b, s)
    s = re.sub(r'\binline\b', '__device__ __forceinline__', s)
    for t in CTOR:
        s = re.sub(r'(?<![>\w])' + t + r'\s*\(', f'mk_{t}(', s)
    for a, b in PATCHES:
        s = s.replace(a, b)
    return s


def transpile(files):
    text = "".join(open(f).read() for f in files)
    text = re.sub(r'/\*.*?\*/', lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    text = re.sub(r'//[^\n]*', '', text)
    # host_name instantiation lines are replaced by generated wrappers (strip before computing offsets)
    text = re.sub(r'template\s*\[\[host_name\("[^"]*"\)\]\]\s*kernel\s+void[^;]*;', '', text)
    # collect kernel definitions (optionally templated)
    defs = []
    for m in re.finditer(r'(template\s*<[^>]*>\s*)?\bkernel\s+void\s+(\w+)\s*\(', text):
        name = m.group(2)
        i = m.end(); depth = 1
        while depth:
            if text[i] == '(': depth += 1
            elif text[i] == ')': depth -= 1
            i += 1
        params = split_params(text[m.end():i - 1])
        j = text.index('{', i); depth = 1; k = j + 1
        while depth:
            if text[k] == '{': depth += 1
            elif text[k] == '}': depth -= 1
            k += 1
        defs.append((m.start(), k, name, (m.group(1) or "").strip(), params, text[j + 1:k - 1]))
    reasons = {}
    for (_, _, n, _, _, body) in defs:
        if any(s in body for s in SKIP_MARKERS):
            reasons[n] = "Metal matrix hardware"
        # replaced by hand-written HIP in src/hip_dec.hip (same buffer-slot ABI, same numerics)
        elif n in REPLACED:
            reasons[n] = "hand-written in src/hip_dec.hip"
        elif n in DEAD:
            reasons[n] = DEAD[n]
    skipped = set(reasons)
    insts = {}
    for m in re.finditer(r'template\s*\[\[host_name\("(\w+)"\)\]\]\s*kernel\s+void\s+(\w+)\s*<([^>]*)>\s*\(', text):
        insts.setdefault(m.group(2), []).append((m.group(1), m.group(3)))
    for base, lst in EXTRA_INSTS.items():
        insts0 = insts.setdefault(base, [])
        for item in lst:
            if item not in insts0:
                insts0.append(item)
    pieces, impls, wrappers = [], [], []
    pos = 0
    for (start, end, name, tpl, params, body) in defs:
        pieces.append(text[pos:start])
        pos = end
        typed, locals_, args, nbuf = parse_params(name, params)
        sig = ", ".join(typed)
        out_t = (tpl + " ") if tpl else ""
        if name in skipped:
            impls.append(f"// skipped ({reasons[name]}): {name}\n")
            continue
        impls.append(f"{out_t}__device__ __forceinline__ void {name}_impl({sig}) {{{body}}}")
        w_sig = ", ".join(f"void * __b{i}" for i in range(nbuf))
        if tpl:
            for host, targs in insts.get(name, []):
                call = f'    {name}_impl<{targs}>({", ".join(args)});'
                wrappers.append(f'extern "C" __global__ void {host}({w_sig}) {{\n' + "\n".join(locals_) + "\n" + call + "\n}\n")
        else:
            call = f'    {name}_impl({", ".join(args)});'
            wrappers.append(f'extern "C" __global__ void {name}({w_sig}) {{\n' + "\n".join(locals_) + "\n" + call + "\n}\n")
    pieces.append(text[pos:])
    shipped = []
    for (_, _, name, tpl, _, _) in defs:
        if name in skipped:
            continue
        if tpl:
            shipped += [h for (h, _) in insts.get(name, [])]
        else:
            shipped.append(name)
    merged = '#pragma once\n#include "msl_compat.h"\n// GENERATED by hip/gen.py from the erisinky Metal sources - do not edit.\n' \
             + scrub_metal_only("".join(pieces)) + "\n" + "\n".join(impls) + "\n" + "\n".join(wrappers)
    merged = scrub_types(merged, DEAD_TYPES)
    # hand-written replacements, included last so they see the translated structs and helpers
    merged = hook_iq4(merged)
    merged = hook_attn(merged)
    # hip_iq4.hip first: hip_dec.hip's IQ4 dots call iq4_lut16 from it
    if os.path.exists(os.path.join(os.path.dirname(outs), "hip_iq4.hip")):
        merged += '\n// hand-written IQ4/Q8_0 dequantizers and the Q8_0 embedding row (see hip/gen.py hooks)\n#include "hip_iq4.hip"\n'
    if os.path.exists(os.path.join(os.path.dirname(outs), "hip_dec.hip")):
        merged += '\n// hand-written decode kernels (see hip/README.md)\n#include "hip_dec.hip"\n'
    # hand-written prefill attention: k_attn_b_impl (hooked above) calls into it
    if not os.path.exists(os.path.join(os.path.dirname(outs), "hip_attn.hip")):
        raise SystemExit("hip/gen.py hook: src/hip_attn.hip is missing -- the generated k_attn_b_impl calls "
                         "k_attn_b_h, which is defined there")
    merged += '\n// hand-written prefill attention (see hip/gen.py hook_attn)\n#include "hip_attn.hip"\n'
    return rewrite(merged), shipped, skipped


if __name__ == "__main__":
    outs = sys.argv[1]; meta = sys.argv[2]; files = sys.argv[3:]
    src, shipped, skipped = transpile(files)
    open(outs, "w").write(src)
    with open(meta, "w") as fh:
        for n in shipped:
            fh.write(n + "\n")
    print(f"wrote {outs}: {len(shipped)} kernels shipped, {len(skipped)} skipped ({', '.join(sorted(skipped))})")
