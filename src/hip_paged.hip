// Paged K/V foundation (docs/paged-kv.md, Phase 0 + 1): 32-token pages shared across the slots of
// a kind, addressed through a per-sequence page table, plus the dense->paged ingest.
//
//   kv_swa : [slot][page][2][NKV][32][HD]   (40 slots)
//   kv_full: [slot][page][2][NKV][32][HD]   ( 8 slots)
//
// A page id is the same for every slot of its kind (that is what makes prefix sharing and COW a pid
// edit), so a row is at
//   ((slot * n_pages + pid) * 2 * NKV + which * NKV + g) * (32 * HD) + off * HD.
// `which` is 0 for K, 1 for V; `off` = position % 32.
//
// k_attn_paged_d is a copy of k_attn_d's body (src/hip_attn.hip) with the dense row address replaced
// by the page lookup. Key order, split-K, the online softmax, the eight-load value pass and the
// split combine are unchanged, so the two kernels are bit-identical by construction; only the byte
// address of a K/V row changes. Included from src/hip_gemm.hip after src/kernels.hip.
#ifndef HIP_PAGED_HIP
#define HIP_PAGED_HIP

#ifndef KV_PAGE
#define KV_PAGE 32
#endif

struct PagedAttnArgs {
    AttnArgs a;
    uint n_pages;      // page ids available in the pool (a pid is < n_pages)
    uint slot;         // index of this slot among the slots of its kind
    uint pt_wrap;      // swa: 33 (table index = page % 33); full: 0 (table index = page)
    uint pad;          // reserved (0)
    uint local_n;      // INK_LOOP_KV verify: number of reader rows kept in slot 6 (0 disables)
    uint local_idx;    // token index of this query inside the block
    uint local_row_bytes;
    uint hot_desc_lo;  // low 32 bits of VRAM `HotCacheDesc *` (0 = disabled)
    uint hot_desc_hi;  // high 32 bits of VRAM `HotCacheDesc *`
    uint stein_lo;     // low 32 bits of VRAM `SteinTok *` for this token's [NKV] groups (0 = disabled)
    uint stein_hi;     // high 32 bits of VRAM `SteinTok *`
};

// Bit 31 of `sel_off` marks per-KV-group independent page lists (`SEL + base + g * (nkeys >> 5)`).
__device__ __forceinline__ uint sel_resolve_group(uint raw_sel_off, uint nkeys, uint g) {
    const bool per_g = (raw_sel_off & 0x80000000u) != 0u;
    const uint base = raw_sel_off & 0x7FFFFFFFu;
    return per_g ? (base + g * (nkeys >> 5)) : base;
}

__device__ __forceinline__ const SteinTok * pa_stein_tok(const PagedAttnArgs & pa, uint g) {
    const ulong p = ((ulong) pa.stein_lo) | (((ulong) pa.stein_hi) << 32);
    return p ? (((const SteinTok *) p) + g) : nullptr;
}

// Fold 1 synthetic Truncated-Stein bottleneck token `(l_bg, v_bg)` into split 0's `(M, L, O)`!
// Exact for both single-split direct reduction and multi-split / `--kv-disk` deferred combines.
__device__ __forceinline__ void stein_fold_token(
    const SteinTok * st, uint sp, uint sp0, int h, ushort tid, float & M, float & L, float & O)
{
    if (sp == 0u && sp0 == 0u && st != nullptr) {
        const float lb = st->l_bg[h];
        if (lb > -1e20f) {
            const float M2 = max(M, lb);
            const float w_old = (M == -INFINITY) ? 0.0f : exp(M - M2);
            const float w_bg = exp(lb - M2);
            L = L * w_old + w_bg;
            O = O * w_old + w_bg * st->v_bg[h][tid];
            M = M2;
        }
    }
}

// GPU-resident VRAM hot-page cache descriptor for pinned Host-RAM full-attention KV (`--kv-host`).
// Holds a small per-slot VRAM shadow of hot sealed full-attention pages (exact same per-page byte
// layout as `p.full.buf`) plus an O(1) direct `pid -> line` lookup table (`0xFFFF` = miss -> Host RAM).
struct HotCacheDesc {
    ulong hot_buf;      // VRAM [n_slots][cap_pages] * page_bytes
    ulong pid_to_line;  // VRAM ushort[n_slots * full_n_pages]: 0xFFFF = miss, else line in [0..cap_pages)
    ulong line_to_pid;  // VRAM uint[n_slots * cap_pages]: 0xFFFFFFFF = empty, else pid
    ulong line_stamp;   // VRAM uint[n_slots * cap_pages]: last-touch monotonic step (LRU eviction)
    ulong slot_clock;   // VRAM uint[n_slots * 4]: [s*4+0]=step, [s*4+1]=hits, [s*4+2]=act_misses, [s*4+3]=pf_queued
    uint  cap_pages;    // hot cache lines per slot (<= 65534)
    uint  full_n_pages; // host full pool page count
    uint  n_slots;      // number of full-attention slots (8)
    uint  page_bytes;   // exact bytes of one page of one slot (multiple of 16)
};

__device__ __forceinline__ ulong pa_hot_desc(const PagedAttnArgs & pa) {
    return ((ulong) pa.hot_desc_lo) | (((ulong) pa.hot_desc_hi) << 32);
}

__device__ __forceinline__ void hot_resolve(
    ulong hot_desc_ptr, uint slot, uint pid,
    const uchar * kv, uint n_pages,
    const uchar * & out_buf, uint & out_n_pages, uint & out_pid
) {
    if (hot_desc_ptr != 0ull) {
        const HotCacheDesc * hd = (const HotCacheDesc *) hot_desc_ptr;
        const ushort line = ((const ushort *) hd->pid_to_line)[(ulong) slot * hd->full_n_pages + pid];
        if (line != 0xFFFFu) {
            out_buf = (const uchar *) hd->hot_buf;
            out_n_pages = hd->cap_pages;
            out_pid = (uint) line;
            return;
        }
    }
    out_buf = kv;
    out_n_pages = n_pages;
    out_pid = pid;
}

struct PageIoArgs { uint n, pos0, cap, ring, n_pages, pt_wrap, dir, slot0, n_slots; };
struct PagedRowArgs { uint pos, cap, ring, n_pages, pt_wrap, slot, dir, pad; };
struct PageCopyArgs { uint n_pages, src, dst, pad; };
struct PtSetArgs { uint idx, pid, pad0, pad1; };

// table index of a logical page: the sliding-window table wraps at 33; a literal keeps that modulo a
// multiply-shift instead of a divide in the per-key address path
__device__ __host__ __forceinline__ uint pg_index(uint page, uint wrap) {
    if (wrap == 0) return page;
    return wrap == 33u ? page % 33u : page % wrap;
}

__device__ __forceinline__ const kv_t * pg_row_hot_ptr(
    const kv_t * KV, const PagedAttnArgs & pa, const uint * pt, uint which, uint g, uint pos
) {
    const uint pid = pt[pg_index(pos / KV_PAGE, pa.pt_wrap)];
    const uchar * rbuf;
    uint rnp, rpid;
    hot_resolve(pa_hot_desc(pa), pa.slot, pid, (const uchar *) KV, pa.n_pages, rbuf, rnp, rpid);
    return ((const kv_t *) rbuf)
        + ((((ulong) pa.slot * rnp + rpid) * (2u * NKV) + which * NKV + g) * (ulong) (KV_PAGE * HD)
        + (ulong) (pos % KV_PAGE) * HD);
}

// element offset of one K/V row of position `pos` (and its page) inside a paged pool
__device__ __host__ __forceinline__ ulong pg_row(const PagedAttnArgs & pa, const uint * pt, uint which, uint g, uint pos) {
    const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
    const uint pid = pt[pg_index(page, pa.pt_wrap)];
    return (((ulong) pa.slot * pa.n_pages + pid) * 2 * NKV + which * NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
}

// A decode split covers ceil(kps/32) + 1 pages: kps = 32 * ceil(nkeys/256), so 5 pages for the whole
// 1024-key sliding window, 33 for a full-attention split at 8K and 65 at 16K. Stage the page *bases*
// (the 64-bit element offset of page 0 of this split's K block) in LDS once per split; a row is then
// one LDS read, one constant offset and off * HD instead of the table load and the 64-bit multiply
// chain per key row. The chain, not the table load, is what a per-row lookup costs. `npg` 0 means the
// split is wider than the stage (a full-attention split past ~18K) and reads the table directly (same
// bytes, general for any context).
#define PG_STAGE 72

// pg_row with the split's page bases (including this block's group) in LDS: `lp[page - pg0]`, or the
// table when nothing was staged
__device__ __forceinline__ ulong pg_row_staged(const PagedAttnArgs & pa, const uint * pt, const ulong * lp, uint pg0, uint npg,
                                               uint woff, uint which, uint g, uint pos) {
    const uint page = pos / KV_PAGE, off = pos % KV_PAGE, i = page - pg0;
    const ulong base = (i < npg) ? lp[i]
        : ((((ulong) pa.slot * pa.n_pages + pt[pg_index(page, pa.pt_wrap)]) * 2 * NKV + g) * (ulong) (KV_PAGE * HD));
    return base + (ulong) which * woff + (ulong) off * HD;      // lp[...] already includes g
}

// ------------------------------------------------------------------------------------------------
// Decode attention over paged K/V: k_attn_d with the row address replaced (see src/hip_attn.hip for
// the schedule and the split-K / softmax structure; this must stay a copy, not a variant).
// One decode implementation for both page sets: `LISTED` reads `sel[sel_off + i/32]` as the page of
// key index `i` (sparse selection, or any non-contiguous set); otherwise the key position is
// `first_pos + i`. The wrappers fill `a.nkeys`/`a.kps` with the listed counts.
template <bool LISTED>
__device__ __forceinline__ void k_attn_paged_d_impl(const uchar * PB, float * A, kv_t * KV, const uint * ptab, const uint * sel, uint sel_off, float * CS, PagedAttnArgs & pa, atomic_uint * CTR, v2u tgp, ushort tid, ushort sg, ushort lane) {
    AttnArgs & a = pa.a;
    __shared__ v4f qs4[3][HD / 4];
    __shared__ float rs[3][NREL];
    __shared__ float kc[HD], vc[HD];
    __shared__ float red[4][8];
    __shared__ ulong pgs[PG_STAGE];
    const uint sp = tgp.x, g = tgp.y;
    if (LISTED) sel_off = sel_resolve_group(sel_off, a.nkeys, g);
    const SteinTok * stein_tok = LISTED ? pa_stein_tok(pa, g) : nullptr;
    const uint j0 = sp * a.kps, j1 = min(a.nkeys, j0 + a.kps);
    // `noown == 2`: read-only contrast Coda (compute local `kc`/`vc` for self-attention at `a.pos`,
    // skip all CS and KV pool writes so real state is untouched).
    const bool owns = (j1 == a.nkeys) && (a.noown == 0u || a.noown == 2u);
    const bool write_state = owns && (a.noown == 0u);
    // stage this split's page bases before the kernel's first barrier; every row the split reads (the
    // owned row at a.pos included) is in [first_pos + j0, first_pos + j1)
    const uint pg0 = (a.first_pos + j0) / KV_PAGE;
    const uint npages = (a.first_pos + j1 - 1) / KV_PAGE - pg0 + 1;
    const uint npg = npages <= PG_STAGE ? npages : 0;
    const uint woff = NKV * (KV_PAGE * HD);      // K -> V distance inside one page
    if (!LISTED) {
        for (uint t = tid; t < npg; t += 128)
            pgs[t] = (((ulong) pa.slot * pa.n_pages + ptab[pg_index(pg0 + t, pa.pt_wrap)]) * 2 * NKV + g) * (ulong) (KV_PAGE * HD);
    }
    const float * qclip = (const float *) (PB + a.qclip_w);

    float q[3];
    for (int h = 0; h < 3; h++) { const uint H = g * 3 + h; q[h] = A[a.q_off + H * HD + tid] * qclip[H * HD + tid]; }
    float kx = 0, vx = 0;
    if (owns) {
        const uint c = g * HD + tid;
        const float scl = a.kdyn_off >= 0 ? (1.0f / 3.0f) : 0.4472135954999579f;
        for (int which = 0; which < 2; which++) {
            const uint ch = which * (NKV * HD) + c;
            const float * w = (const float *) (PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4;
            float * hh = CS + a.cs_off + ch * 3;
            const float x = A[(which == 0 ? a.k_off : a.v_off) + c], h0 = hh[0], h1 = hh[1], h2 = hh[2];
            float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
            const int dyn = which == 0 ? a.kdyn_off : a.vdyn_off;
            if (dyn >= 0) { const float * t = A + dyn + g * 4; acc += t[0] * x + t[1] * h2 + t[2] * h1 + t[3] * h0; }
            if (write_state) { hh[0] = h1; hh[1] = h2; hh[2] = x; }
            if (which == 0) kx = (x + acc) * scl; else vx = (x + acc) * scl;
        }
    }
    float r = 0;
    if (tid < 48) {
        const uint h = tid / 16, i = tid % 16, H = g * 3 + h;
        r = A[a.r_off + H * NREL + i] * ((const float *) (PB + a.relclip_w))[H * NREL + i];
    }
    float rn = r * r;
    rn += simd_shuffle_xor(rn, 1); rn += simd_shuffle_xor(rn, 2); rn += simd_shuffle_xor(rn, 4); rn += simd_shuffle_xor(rn, 8);
    {
        const float s0 = simd_sum(q[0] * q[0]), s1 = simd_sum(q[1] * q[1]), s2 = simd_sum(q[2] * q[2]);
        const float s3 = simd_sum(kx * kx), s4 = simd_sum(vx * vx);
        const float s5 = simd_max(fabs(kx)), s6 = simd_max(fabs(vx));
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; red[sg][3] = s3; red[sg][4] = s4; red[sg][5] = s5; red[sg][6] = s6; }
    }
    threadgroup_barrier(0);
    float tot[5];
    for (int i = 0; i < 5; i++) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];

    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrt(tot[h]) + 1e-6f), 0.0f, 1.0f) * a.tau * 0.08838834764831845f;
        ((float *) qs4[h])[tid] = q[h] * f;
    }
    if (tid < 48) rs[tid / 16][tid % 16] = r * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * a.tau;
    if (owns) {
        const float kf = clamp(QK_CLIP / (sqrt(tot[3]) + 1e-6f), 0.0f, 1.0f), vf = rsqrt(tot[4] / HD + 1e-6f);
        const float k = kx * kf, v = vx * vf;
        const ulong kb = LISTED ? pg_row(pa, ptab, 0, g, a.pos) : pg_row_staged(pa, ptab, pgs, pg0, npg, woff, 0, g, a.pos);
        const ulong vb = LISTED ? pg_row(pa, ptab, 1, g, a.pos) : pg_row_staged(pa, ptab, pgs, pg0, npg, woff, 1, g, a.pos);
#ifdef KV8
        // the same code, scale and quantisation as k_attn_d's row (src/hip_attn.hip); the scale lives in
        // the low bit of the row's first eight bytes, so the write is the whole row
        const uint ck = kv_code(max(max(red[0][5], red[1][5]), max(red[2][5], red[3][5])) * kf);
        const uint cv = kv_code(max(max(red[0][6], red[1][6]), max(red[2][6], red[3][6])) * vf);
        const float sk = kv_scale(ck), sv = kv_scale(cv);
        const float qk = kv_quant(k, sk, ck, tid), qv = kv_quant(v, sv, cv, tid);
        kc[tid] = qk * sk; vc[tid] = qv * sv;
        if (write_state) {
            KV[kb + tid] = (kv_t) (int) qk;
            KV[vb + tid] = (kv_t) (int) qv;
        }
#else
        kc[tid] = k; vc[tid] = v;
        // The fp16 row must be byte-identical to k_attn_d's. That kernel's codegen contracts
        // h16(vx * vf) into v_fma_mixlo_f16 (the exact product rounded once); a source-level conversion
        // here can compile to v_mul_f32 + v_cvt_f16_f32 (two roundings) and differ by 1 ulp on a tie.
        // f32*f32 is exact in double, so this is the same single rounding.
        if (write_state) {
            KV[kb + tid] = (h16) ((double) kx * (double) kf);
            KV[vb + tid] = (h16) ((double) vx * (double) vf);
        }
#endif
    }
    float sink[3];
    for (int h = 0; h < 3; h++) sink[h] = A[a.sink_off + g * 3 + h];
    threadgroup_barrier(0);
    const float * relb = (const float *) (PB + a.relbias_w);

    const ushort kk = lane / 4, pp = lane % 4;
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0, 0, 0};
    v4f o[3] = {0, 0, 0};
    v4f rl[3];
    for (int h = 0; h < 3; h++) rl[h] = *(const v4f *) (&rs[h][pp * 4]);
    for (uint jb = j0 + sg * 8; jb < j1; jb += 32) {
        const uint j = jb + kk;
        const uint jc = min(j, j1 - 1);
        const uint p = LISTED ? sel[sel_off + (jc / KV_PAGE)] * KV_PAGE + (jc % KV_PAGE) : a.first_pos + jc;
        const bool valid = (j < j1) && (!LISTED || (p <= a.pos && p >= a.first_pos));
        float acc[3] = {0, 0, 0};
        if (p == a.pos && owns) {
            for (int c = 0; c < 8; c++) {
                const v4f kf = *(const v4f *) (&kc[pp * 32 + c * 4]);
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
        } else {
#ifdef KV8
            const kv_t * krow = LISTED ? pg_row_hot_ptr(KV, pa, ptab, 0, g, p) : (KV + pg_row_staged(pa, ptab, pgs, pg0, npg, woff, 0, g, p));
            const p_c4 * kr = (const p_c4 *) (krow + pp * 32);
            for (int c = 0; c < 8; c++) {
                const v4f kf = mk_v4f(mk_v4c(kr[c]));
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
            const float ks = kv_vscale(krow);
            for (int h = 0; h < 3; h++) acc[h] *= ks;
#else
            const kv_t * krow = LISTED ? pg_row_hot_ptr(KV, pa, ptab, 0, g, p) : (KV + pg_row_staged(pa, ptab, pgs, pg0, npg, woff, 0, g, p));
            const v4h * kr = (const v4h *) (krow + pp * 32);
            for (int c = 0; c < 8; c++) {
                const v4f kf = mk_v4f(kr[c]);
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
#endif
        }
        const uint d = a.pos - p;
        if (d < EXT) {
            const v4f bb = *(const v4f *) (relb + d * NREL + pp * 4);
            for (int h = 0; h < 3; h++) acc[h] += dot(rl[h], bb);
        }
        if (a.lastbias != 0.0f && (LISTED ? p == a.pos : j == a.nkeys - 1)) for (int h = 0; h < 3; h++) acc[h] += a.lastbias * 0.25f;
        float pr[3], sc_[3];
        for (int h = 0; h < 3; h++) {
            float t = acc[h];
            t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2);
            t = valid ? t - sink[h] : -INFINITY;
            const float mx = max(m[h], simd_max(t));
            if (LISTED) {
                if (mx == -INFINITY) {
                    sc_[h] = 0.0f;
                    pr[h] = 0.0f;
                } else {
                    sc_[h] = (m[h] == -INFINITY) ? 0.0f : exp(m[h] - mx);
                    pr[h] = valid ? exp(t - mx) : 0.0f;
                    l[h] = l[h] * sc_[h] + simd_sum(pr[h]) * 0.25f;
                    m[h] = mx;
                    o[h] *= sc_[h];
                }
            } else {
                sc_[h] = exp(m[h] - mx);
                pr[h] = exp(t - mx);
                l[h] = l[h] * sc_[h] + simd_sum(pr[h]) * 0.25f;
                m[h] = mx;
                o[h] *= sc_[h];
            }
        }
#ifdef KV8
        { const float vsc = ((LISTED && !valid) || (p == a.pos && owns)) ? 1.0f : kv_vscale(LISTED ? pg_row_hot_ptr(KV, pa, ptab, 1, g, p) : (KV + pg_row_staged(pa, ptab, pgs, pg0, npg, woff, 1, g, p))); for (int h = 0; h < 3; h++) pr[h] *= vsc; }
#endif

        // the eight value rows are loaded before the loop uses any of them (same as k_attn_d)
        v4f vv[8];
        #pragma unroll
        for (int q = 0; q < 8; q++) {
            const uint jq = min(jb + (uint) q, j1 - 1);
            const uint vp = LISTED ? sel[sel_off + (jq / KV_PAGE)] * KV_PAGE + (jq % KV_PAGE) : a.first_pos + jq;
            const kv_t * vrow = (LISTED ? pg_row_hot_ptr(KV, pa, ptab, 1, g, vp) : (KV + pg_row_staged(pa, ptab, pgs, pg0, npg, woff, 1, g, vp))) + lane * 4;
#ifdef KV8
            vv[q] = mk_v4f(mk_v4c(*(const p_c4 *) vrow));
#else
            vv[q] = mk_v4f(*(const v4h *) vrow);
#endif
        }
        for (ushort q = 0; q < 8; q++) {
            const uint jq = jb + q;
            if (jq >= j1) break;
            const uint pq = LISTED ? sel[sel_off + (jq / KV_PAGE)] * KV_PAGE + (jq % KV_PAGE) : a.first_pos + jq;
            if (LISTED && (pq > a.pos || pq < a.first_pos)) continue;
            const v4f v = (pq == a.pos && owns) ? *(const v4f *) (&vc[lane * 4]) : vv[q];
            for (int h = 0; h < 3; h++) o[h] += simd_shuffle(pr[h], q * 4) * v;
        }
    }

    __shared__ float ms_[4][3], ls_[4][3];
    __shared__ v4f os_[4][3][32];
    if (lane == 0) for (int h = 0; h < 3; h++) { ms_[sg][h] = m[h]; ls_[sg][h] = l[h]; }
    for (int h = 0; h < 3; h++) os_[sg][h][lane] = o[h];
    threadgroup_barrier(0);
    for (int h = 0; h < 3; h++) {
        float M = -INFINITY;
        for (int s2 = 0; s2 < 4; s2++) M = max(M, ms_[s2][h]);
        float L = 0, O = 0;
        for (int s2 = 0; s2 < 4; s2++) {
            if (ms_[s2][h] != -INFINITY) {
                const float w = exp(ms_[s2][h] - M);
                L += w * ls_[s2][h];
                O += w * ((const float *) os_[s2][h])[tid];
            }
        }
        stein_fold_token(stein_tok, sp, a.sp0, h, tid, M, L, O);
        float * P = A + a.part_off + ((g * 3 + h) * a.nsplit + a.sp0 + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }

    __shared__ uint flag;
    if (a.pad == 0 && last_tg(CTR + a.ctr + g, a.nsplit, tid, &flag)) {
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3 + h;
            const float * P = A + a.part_off + H * a.nsplit * (HD + 2);
            float M = 0.0f;
            for (uint s2 = 0; s2 < a.nsplit; s2++) M = max(M, P[s2 * (HD + 2)]);
            float L = exp(-M), O = 0;
            for (uint s2 = 0; s2 < a.nsplit; s2++) {
                const float ms = P[s2 * (HD + 2)];
                if (!LISTED || ms != -INFINITY) {
                    const float w = exp(ms - M);
                    L += w * P[s2 * (HD + 2) + 1];
                    O += w * P[s2 * (HD + 2) + 2 + tid];
                }
            }
            const uint i = H * HD + tid;
            A[a.out_off + i] = O / L * sigm(A[a.gate_off + i]);
        }
    }
}

extern "C" __global__ void k_attn_paged_d(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    float * CS = (float *) __b4;
    PagedAttnArgs & pa = *(PagedAttnArgs *) __b5;
    atomic_uint * CTR = (atomic_uint *) __b7;
    const uint * ptab = (const uint *) __b8;
    k_attn_paged_d_impl<false>(PB, A, KV, ptab, nullptr, 0, CS, pa, CTR, mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

template <bool LISTED>
__device__ __forceinline__ void k_loopkv_attn_d_impl(const uchar * PB, float * A, kv_t * KV, const uint * ptab, const uint * sel, uint sel_off, const uchar * LOCAL, float * CS, PagedAttnArgs & pa, atomic_uint * CTR, v2u tgp, ushort tid, ushort sg, ushort lane) {
    AttnArgs & a = pa.a;
    __shared__ v4f qs4[3][HD / 4];
    __shared__ float rs[3][NREL];
    __shared__ float kc[HD], vc[HD];
    __shared__ float red[4][8];
    __shared__ ulong pgs[PG_STAGE];
    const uint sp = tgp.x, g = tgp.y;
    if (LISTED) sel_off = sel_resolve_group(sel_off, a.nkeys, g);
    const SteinTok * stein_tok = LISTED ? pa_stein_tok(pa, g) : nullptr;
    const uint j0 = sp * a.kps, j1 = min(a.nkeys, j0 + a.kps);
    // `noown == 2`: read-only contrast Coda (compute local `kc`/`vc` for self-attention at `a.pos`,
    // skip all CS and KV pool writes so real state is untouched).
    const bool owns = (j1 == a.nkeys) && (a.noown == 0u || a.noown == 2u);
    const bool write_state = owns && (a.noown == 0u);
    // stage this split's page bases before the kernel's first barrier; every row the split reads (the
    // owned row at a.pos included) is in [first_pos + j0, first_pos + j1)
    const uint pg0 = (a.first_pos + j0) / KV_PAGE;
    const uint npages = (a.first_pos + j1 - 1) / KV_PAGE - pg0 + 1;
    const uint npg = npages <= PG_STAGE ? npages : 0;
    const uint woff = NKV * (KV_PAGE * HD);      // K -> V distance inside one page
    if (!LISTED) {
        for (uint t = tid; t < npg; t += 128)
            pgs[t] = (((ulong) pa.slot * pa.n_pages + ptab[pg_index(pg0 + t, pa.pt_wrap)]) * 2 * NKV + g) * (ulong) (KV_PAGE * HD);
    }
    const float * qclip = (const float *) (PB + a.qclip_w);

    float q[3];
    for (int h = 0; h < 3; h++) { const uint H = g * 3 + h; q[h] = A[a.q_off + H * HD + tid] * qclip[H * HD + tid]; }
    float kx = 0, vx = 0;
    if (owns) {
        const uint c = g * HD + tid;
        const float scl = a.kdyn_off >= 0 ? (1.0f / 3.0f) : 0.4472135954999579f;
        for (int which = 0; which < 2; which++) {
            const uint ch = which * (NKV * HD) + c;
            const float * w = (const float *) (PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4;
            float * hh = CS + a.cs_off + ch * 3;
            const float x = A[(which == 0 ? a.k_off : a.v_off) + c], h0 = hh[0], h1 = hh[1], h2 = hh[2];
            float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
            const int dyn = which == 0 ? a.kdyn_off : a.vdyn_off;
            if (dyn >= 0) { const float * t = A + dyn + g * 4; acc += t[0] * x + t[1] * h2 + t[2] * h1 + t[3] * h0; }
            if (write_state) { hh[0] = h1; hh[1] = h2; hh[2] = x; }
            if (which == 0) kx = (x + acc) * scl; else vx = (x + acc) * scl;
        }
    }
    float r = 0;
    if (tid < 48) {
        const uint h = tid / 16, i = tid % 16, H = g * 3 + h;
        r = A[a.r_off + H * NREL + i] * ((const float *) (PB + a.relclip_w))[H * NREL + i];
    }
    float rn = r * r;
    rn += simd_shuffle_xor(rn, 1); rn += simd_shuffle_xor(rn, 2); rn += simd_shuffle_xor(rn, 4); rn += simd_shuffle_xor(rn, 8);
    {
        const float s0 = simd_sum(q[0] * q[0]), s1 = simd_sum(q[1] * q[1]), s2 = simd_sum(q[2] * q[2]);
        const float s3 = simd_sum(kx * kx), s4 = simd_sum(vx * vx);
        const float s5 = simd_max(fabs(kx)), s6 = simd_max(fabs(vx));
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; red[sg][3] = s3; red[sg][4] = s4; red[sg][5] = s5; red[sg][6] = s6; }
    }
    threadgroup_barrier(0);
    float tot[5];
    for (int i = 0; i < 5; i++) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];

    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrt(tot[h]) + 1e-6f), 0.0f, 1.0f) * a.tau * 0.08838834764831845f;
        ((float *) qs4[h])[tid] = q[h] * f;
    }
    if (tid < 48) rs[tid / 16][tid % 16] = r * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * a.tau;
    if (owns) {
        const float kf = clamp(QK_CLIP / (sqrt(tot[3]) + 1e-6f), 0.0f, 1.0f), vf = rsqrt(tot[4] / HD + 1e-6f);
        const float k = kx * kf, v = vx * vf;
        const ulong kb = LISTED ? pg_row(pa, ptab, 0, g, a.pos) : pg_row_staged(pa, ptab, pgs, pg0, npg, woff, 0, g, a.pos);
        const ulong vb = LISTED ? pg_row(pa, ptab, 1, g, a.pos) : pg_row_staged(pa, ptab, pgs, pg0, npg, woff, 1, g, a.pos);
#ifdef KV8
        // the same code, scale and quantisation as k_attn_d's row (src/hip_attn.hip); the scale lives in
        // the low bit of the row's first eight bytes, so the write is the whole row
        const uint ck = kv_code(max(max(red[0][5], red[1][5]), max(red[2][5], red[3][5])) * kf);
        const uint cv = kv_code(max(max(red[0][6], red[1][6]), max(red[2][6], red[3][6])) * vf);
        const float sk = kv_scale(ck), sv = kv_scale(cv);
        const float qk = kv_quant(k, sk, ck, tid), qv = kv_quant(v, sv, cv, tid);
        kc[tid] = qk * sk; vc[tid] = qv * sv;
        if (write_state) {
            KV[kb + tid] = (kv_t) (int) qk;
            KV[vb + tid] = (kv_t) (int) qv;
        }
#else
        kc[tid] = k; vc[tid] = v;
        // The fp16 row must be byte-identical to k_attn_d's. That kernel's codegen contracts
        // h16(vx * vf) into v_fma_mixlo_f16 (the exact product rounded once); a source-level conversion
        // here can compile to v_mul_f32 + v_cvt_f16_f32 (two roundings) and differ by 1 ulp on a tie.
        // f32*f32 is exact in double, so this is the same single rounding.
        if (write_state) {
            KV[kb + tid] = (h16) ((double) kx * (double) kf);
            KV[vb + tid] = (h16) ((double) vx * (double) vf);
        }
#endif
    }
    float sink[3];
    for (int h = 0; h < 3; h++) sink[h] = A[a.sink_off + g * 3 + h];
    threadgroup_barrier(0);
    const float * relb = (const float *) (PB + a.relbias_w);

    const ushort kk = lane / 4, pp = lane % 4;
    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0, 0, 0};
    v4f o[3] = {0, 0, 0};
    v4f rl[3];
    for (int h = 0; h < 3; h++) rl[h] = *(const v4f *) (&rs[h][pp * 4]);
    for (uint jb = j0 + sg * 8; jb < j1; jb += 32) {
        const uint j = jb + kk;
        const uint jc = min(j, j1 - 1);
        const uint p = LISTED ? sel[sel_off + (jc / KV_PAGE)] * KV_PAGE + (jc % KV_PAGE) : a.first_pos + jc;
        const bool valid = (j < j1) && (!LISTED || (p <= a.pos && p >= a.first_pos));
        float acc[3] = {0, 0, 0};
        const bool klocal = pa.local_n != 0u && p == a.pos;
        const ulong kro = LISTED ? pg_row(pa, ptab, 0, g, p) : pg_row_staged(pa, ptab, pgs, pg0, npg, woff, 0, g, p);
        const kv_t * krow = klocal
            ? (const kv_t *) (LOCAL + ((ulong) pa.local_idx * 2u * NKV + g) * pa.local_row_bytes)
            : KV + kro;
        if (p == a.pos && owns && !klocal) {
            for (int c = 0; c < 8; c++) {
                const v4f kf = *(const v4f *) (&kc[pp * 32 + c * 4]);
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
        } else {
#ifdef KV8
            const p_c4 * kr = (const p_c4 *) (krow + pp * 32);
            for (int c = 0; c < 8; c++) {
                const v4f kf = mk_v4f(mk_v4c(kr[c]));
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
            const float ks = kv_vscale(krow);
            for (int h = 0; h < 3; h++) acc[h] *= ks;
#else
            const v4h * kr = (const v4h *) krow + pp * 32;
            for (int c = 0; c < 8; c++) {
                const v4f kf = mk_v4f(kr[c]);
                for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
            }
#endif
        }
        const uint d = a.pos - p;
        if (d < EXT) {
            const v4f bb = *(const v4f *) (relb + d * NREL + pp * 4);
            for (int h = 0; h < 3; h++) acc[h] += dot(rl[h], bb);
        }
        if (a.lastbias != 0.0f && j == a.nkeys - 1) for (int h = 0; h < 3; h++) acc[h] += a.lastbias * 0.25f;
        float pr[3], sc_[3];
        for (int h = 0; h < 3; h++) {
            float t = acc[h];
            t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2);
            t = valid ? t - sink[h] : -INFINITY;
            const float mx = max(m[h], simd_max(t));
            sc_[h] = exp(m[h] - mx);
            pr[h] = exp(t - mx);
            l[h] = l[h] * sc_[h] + simd_sum(pr[h]) * 0.25f;
            m[h] = mx;
            o[h] *= sc_[h];
        }
#ifdef KV8
        {
            const bool vlocal = pa.local_n != 0u && p == a.pos;
            const ulong vro = LISTED ? pg_row(pa, ptab, 1, g, p) : pg_row_staged(pa, ptab, pgs, pg0, npg, woff, 1, g, p);
            const kv_t * vrow = vlocal
                ? (const kv_t *) (LOCAL + ((ulong) pa.local_idx * 2u * NKV + NKV + g) * pa.local_row_bytes)
                : KV + vro;
            const float vsc = (p == a.pos && owns && !vlocal) ? 1.0f : kv_vscale(vrow);
            for (int h = 0; h < 3; h++) pr[h] *= vsc;
        }
#endif

        // the eight value rows are loaded before the loop uses any of them (same as k_attn_d)
        v4f vv[8];
        #pragma unroll
        for (int q = 0; q < 8; q++) {
            const uint jq = min(jb + (uint) q, j1 - 1);
            const uint vp = LISTED ? sel[sel_off + (jq / KV_PAGE)] * KV_PAGE + (jq % KV_PAGE) : a.first_pos + jq;
            const bool vl = pa.local_n != 0u && vp == a.pos;
            const ulong vro = LISTED ? pg_row(pa, ptab, 1, g, vp) : pg_row_staged(pa, ptab, pgs, pg0, npg, woff, 1, g, vp);
            const kv_t * vrow = vl
                ? (const kv_t *) (LOCAL + ((ulong) pa.local_idx * 2u * NKV + NKV + g) * pa.local_row_bytes)
                : KV + vro;
#ifdef KV8
            vv[q] = mk_v4f(mk_v4c(*(const p_c4 *) (vrow + lane * 4)));
#else
            vv[q] = mk_v4f(*(const v4h *) (vrow + lane * 4));
#endif
        }
        for (ushort q = 0; q < 8; q++) {
            const uint jq = jb + q;
            if (jq >= j1) break;
            const uint pq = LISTED ? sel[sel_off + (jq / KV_PAGE)] * KV_PAGE + (jq % KV_PAGE) : a.first_pos + jq;
            const v4f v = (pq == a.pos && owns && pa.local_n == 0u) ? *(const v4f *) (&vc[lane * 4]) : vv[q];
            for (int h = 0; h < 3; h++) o[h] += simd_shuffle(pr[h], q * 4) * v;
        }
    }

    __shared__ float ms_[4][3], ls_[4][3];
    __shared__ v4f os_[4][3][32];
    if (lane == 0) for (int h = 0; h < 3; h++) { ms_[sg][h] = m[h]; ls_[sg][h] = l[h]; }
    for (int h = 0; h < 3; h++) os_[sg][h][lane] = o[h];
    threadgroup_barrier(0);
    for (int h = 0; h < 3; h++) {
        float M = -INFINITY;
        for (int s2 = 0; s2 < 4; s2++) M = max(M, ms_[s2][h]);
        float L = 0, O = 0;
        for (int s2 = 0; s2 < 4; s2++) {
            if (ms_[s2][h] != -INFINITY) {
                const float w = exp(ms_[s2][h] - M);
                L += w * ls_[s2][h];
                O += w * ((const float *) os_[s2][h])[tid];
            }
        }
        stein_fold_token(stein_tok, sp, a.sp0, h, tid, M, L, O);
        float * P = A + a.part_off + ((g * 3 + h) * a.nsplit + a.sp0 + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }

    __shared__ uint flag;
    if (a.pad == 0 && last_tg(CTR + a.ctr + g, a.nsplit, tid, &flag)) {
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3 + h;
            const float * P = A + a.part_off + H * a.nsplit * (HD + 2);
            float M = 0.0f;
            for (uint s2 = 0; s2 < a.nsplit; s2++) M = max(M, P[s2 * (HD + 2)]);
            float L = exp(-M), O = 0;
            for (uint s2 = 0; s2 < a.nsplit; s2++) {
                const float ms = P[s2 * (HD + 2)];
                if (ms != -INFINITY) {
                    const float w = exp(ms - M);
                    L += w * P[s2 * (HD + 2) + 1];
                    O += w * P[s2 * (HD + 2) + 2 + tid];
                }
            }
            const uint i = H * HD + tid;
            A[a.out_off + i] = O / L * sigm(A[a.gate_off + i]);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Batched decode attention (docs/multi-stream.md phase 3b): one token per sequence, so the kernel
// builds that token's argument block and calls the same impl -- the split-K geometry, softmax and
// combine cannot drift from k_attn_paged_d. The token's arena slice, conv state and page table are
// reached by offset: `tstride` floats of arena, `cs_stride` conv-state floats, and its table stripe
// `pt_base + tok * pt_stride` in the one table buffer every sequence shares. The cross-block
// counters stay per (token, kv group). grid = (max splits, NKV, tokens).
#ifndef MVB_CTR_STRIDE
#define MVB_CTR_STRIDE 64
#endif

// `par` selects the step-parity table: two decode steps are in flight, and the streams of one batch
// step are at different positions, so both parity buffers are bound (slots 8 and 9).
// `slice` is the token's arena slice: a dispatch packs the readers of one page-set kind, so the grid's
// z index is not the slice. `sel_off` is the token's page offset in the bound list (slot 10, listed).
struct AttnTok { uint pos, nkeys, first_pos, kps, nsplit, sp0; float tau; uint par; uint sel_off, slice; };
struct PagedAttnBArgs {
    PagedAttnArgs pa;
    uint ntok, tstride, cs_stride, pt_base, pt_stride;
    AttnTok tok[8];
    uint tok_ptr_lo, tok_ptr_hi;
    uint stein_base_lo, stein_base_hi, stein_list_stride, stein_pad;
};

__device__ __forceinline__ void paged_attn_b_stein(const PagedAttnBArgs & B, const AttnTok & T, uint tok, PagedAttnArgs & pa) {
    if (B.stein_list_stride != 0u && (T.sel_off & 0x80000000u) != 0u) {
        const ulong sbase = ((ulong) B.stein_base_lo) | (((ulong) B.stein_base_hi) << 32);
        if (sbase != 0ull) {
            // When `B.stein_pad > 0` (narrow verify Path B), token `tok` owns slot `(stein_pad - 1) + tok`;
            // otherwise each token's `sel_off` identifies its own `list_slot`.
            const uint lslot = (B.stein_pad != 0u)
                ? ((B.stein_pad - 1u) + tok)
                : ((T.sel_off & 0x7FFFFFFFu) / B.stein_list_stride);
            const ulong sp = sbase + (ulong) lslot * NKV * sizeof(SteinTok);
            pa.stein_lo = (uint) sp;
            pa.stein_hi = (uint) (sp >> 32);
        }
    }
}

__device__ __forceinline__ const AttnTok & paged_attn_tok(const PagedAttnBArgs & B, uint tok) {
    const ulong p = ((ulong) B.tok_ptr_hi << 32) | (ulong) B.tok_ptr_lo;
    return p ? ((const AttnTok *) p)[tok] : B.tok[tok];
}

// Configure per-token `PagedAttnArgs` and arena base pointer for both `BatchDec` (packed == 0,
// per-stream slice at `T.slice * B.tstride`) and unified packed `BArena` (packed == 1, `T.par & (1<<16)`,
// where `k_packed_kvprep_*` already wrote K/V + conv so `noown = 1`, `T.slice` indexes packed tokens
// in `BArena`, and `tok = blockIdx.z` indexes scratch partials `part_off + tok * B.tstride` and `ctr`).
__device__ __forceinline__ float * paged_attn_b_setup(
    float * A_root, const PagedAttnBArgs & B, const AttnTok & T, uint tok, PagedAttnArgs & pa) {
    pa = B.pa;
    pa.a.pos = T.pos; pa.a.nkeys = T.nkeys; pa.a.first_pos = T.first_pos; pa.a.kps = T.kps;
    pa.a.nsplit = T.nsplit; pa.a.sp0 = T.sp0; pa.a.tau = T.tau;
    paged_attn_b_stein(B, T, tok, pa);
    if (((T.par >> 16) & 1u) != 0u) {
        pa.a.noown = 1u;
        pa.a.q_off    += T.slice * (NH * HD);
        pa.a.r_off    += T.slice * (NH * NREL);
        pa.a.sink_off += T.slice * NH;
        pa.a.gate_off += T.slice * (NH * HD);
        pa.a.out_off  += T.slice * (NH * HD);
        pa.a.part_off += (uint) ((ulong) tok * B.tstride);
        pa.a.ctr = B.pa.a.ctr + tok * MVB_CTR_STRIDE;
        return A_root;
    }
    pa.a.ctr = B.pa.a.ctr + T.slice * MVB_CTR_STRIDE;
    return A_root + (ulong) T.slice * B.tstride;
}

extern "C" __global__ void k_attn_paged_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    float * CS = (float *) __b4;
    PagedAttnBArgs & B = *(PagedAttnBArgs *) __b5;
    atomic_uint * CTR = (atomic_uint *) __b7;
    const uint tok = blockIdx.z;
    const AttnTok & T = paged_attn_tok(B, tok);
    if (blockIdx.x >= T.nsplit) return;        // a token with fewer splits than the widest one
    const uint par = T.par & 1u;
    const uint sm = (T.par >> 8) & 0xFFu;
    const uint seq = sm ? (sm - 1u) : tok;
    const uint * ptab = (const uint *) (par ? __b9 : __b8);
    PagedAttnArgs pa;
    float * Abase = paged_attn_b_setup(A, B, T, tok, pa);
    k_attn_paged_d_impl<false>(PB, Abase, KV, ptab + B.pt_base + (ulong) seq * B.pt_stride, nullptr, 0, CS + (ulong) seq * B.cs_stride,
                        pa, CTR, mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

// The listed instantiation of the same token block: slot 10 is the page-set list pool, and each token
// reads `sel_off .. sel_off + nkeys / KV_PAGE` of it (`nkeys`/`kps` are whole pages). Same impl, same
// split geometry, so a listed batch is bit-identical to the contiguous one over the same rows.
extern "C" __global__ void k_loopkv_attn_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    float * CS = (float *) __b4;
    PagedAttnBArgs & B = *(PagedAttnBArgs *) __b5;
    atomic_uint * CTR = (atomic_uint *) __b7;
    const uint tok = blockIdx.z;
    const AttnTok & T = paged_attn_tok(B, tok);
    if (blockIdx.x >= T.nsplit) return;        // a token with fewer splits than the widest one
    const uint par = T.par & 1u;
    const uint sm = (T.par >> 8) & 0xFFu;
    const uint seq = sm ? (sm - 1u) : tok;
    const uint * ptab = (const uint *) (par ? __b9 : __b8);
    PagedAttnArgs pa = B.pa;
    pa.local_idx = T.slice;
    pa.a.pos = T.pos; pa.a.nkeys = T.nkeys; pa.a.first_pos = T.first_pos; pa.a.kps = T.kps;
    pa.a.nsplit = T.nsplit; pa.a.sp0 = T.sp0; pa.a.tau = T.tau;
    pa.a.ctr = B.pa.a.ctr + T.slice * MVB_CTR_STRIDE;
    k_loopkv_attn_d_impl<false>(PB, A + (ulong) T.slice * B.tstride, KV, ptab + B.pt_base + (ulong) seq * B.pt_stride,
                        nullptr, 0, (const uchar *) __b6, CS + (ulong) seq * B.cs_stride,
                        pa, CTR, mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

// Listed instantiation of `k_loopkv_attn_b` (slot 6 = local diagonal rows, slot 10 = page set).
extern "C" __global__ void k_loopkv_attn_listed_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8, void * __b9, void * __b10) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    float * CS = (float *) __b4;
    PagedAttnBArgs & B = *(PagedAttnBArgs *) __b5;
    atomic_uint * CTR = (atomic_uint *) __b7;
    const uint tok = blockIdx.z;
    const AttnTok & T = paged_attn_tok(B, tok);
    if (blockIdx.x >= T.nsplit - T.sp0) return;
    const uint par = T.par & 1u;
    const uint sm = (T.par >> 8) & 0xFFu;
    const uint seq = sm ? (sm - 1u) : tok;
    const uint * ptab = (const uint *) (par ? __b9 : __b8);
    PagedAttnArgs pa = B.pa;
    pa.local_idx = T.slice;
    pa.a.pos = T.pos; pa.a.nkeys = T.nkeys; pa.a.first_pos = T.first_pos; pa.a.kps = T.kps;
    pa.a.nsplit = T.nsplit; pa.a.sp0 = T.sp0; pa.a.tau = T.tau;
    pa.a.ctr = B.pa.a.ctr + T.slice * MVB_CTR_STRIDE;
    paged_attn_b_stein(B, T, tok, pa);
    k_loopkv_attn_d_impl<true>(PB, A + (ulong) T.slice * B.tstride, KV, ptab + B.pt_base + (ulong) seq * B.pt_stride,
                        (const uint *) __b10, T.sel_off, (const uchar *) __b6, CS + (ulong) seq * B.cs_stride,
                        pa, CTR, mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

// The listed instantiation of the same token block: slot 10 is the page-set list pool, and each token
// reads `sel_off .. sel_off + nkeys / KV_PAGE` of it (`nkeys`/`kps` are whole pages). Same impl, same
// split geometry, so a listed batch is bit-identical to the contiguous one over the same rows.
extern "C" __global__ void k_attn_paged_listed_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8, void * __b9, void * __b10) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    float * CS = (float *) __b4;
    PagedAttnBArgs & B = *(PagedAttnBArgs *) __b5;
    atomic_uint * CTR = (atomic_uint *) __b7;
    const uint tok = blockIdx.z;
    const AttnTok & T = paged_attn_tok(B, tok);
    if (blockIdx.x >= T.nsplit - T.sp0) return;
    const uint par = T.par & 1u;
    const uint sm = (T.par >> 8) & 0xFFu;
    const uint seq = sm ? (sm - 1u) : tok;
    const uint * ptab = (const uint *) (par ? __b9 : __b8);
    PagedAttnArgs pa;
    float * Abase = paged_attn_b_setup(A, B, T, tok, pa);
    k_attn_paged_d_impl<true>(PB, Abase, KV, ptab + B.pt_base + (ulong) seq * B.pt_stride,
                        (const uint *) __b10, T.sel_off, CS + (ulong) seq * B.cs_stride,
                        pa, CTR, mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

// ------------------------------------------------------------------------------------------------
// Prefill: full-attention slots write and read their pages directly (the sliding-window slots keep the
// dense window ring + scratch path, and commit their final window to pages after each chunk).

struct PagedPrepArgs { KvPrepArgs a; uint n_pages, slot, pt_wrap, flags; };
// slot 7 = the page-set list (u32 pages, ascending) when `nkeys != 0`: a listed read of `nkeys` keys
// (a multiple of KV_PAGE) whose pages are `sel[sel_off .. sel_off + nkeys / KV_PAGE)`.
struct PagedBAttnArgs {
    AttnBArgs a; uint n_pages, slot, pt_wrap, min_kpos; uint sel_off, nkeys, pad[2];
    // fused per-row ProtoMem fold of the listed tile: `pf.seq_or_fold0` is the stream, `pf.word` the
    // sub-block's fold word (`AT_PF_NONE` = none), `pf.list_stride == 0` disables the fold
    ProtoFoldArgs pf;
};

// Resolve the fused per-row fold of one listed prefill tile (`pa.sel_off` carries bit 31).
__device__ __forceinline__ const ProtoFold * at_paged_b_fold(const PagedBAttnArgs & pa, uint g, ProtoFold & pfd) {
    const uint raw = pa.sel_off;
    if ((raw & 0x80000000u) == 0u || pa.pf.list_stride == 0u || pa.pf.word == AT_PF_NONE) return nullptr;
    ProtoFoldSrc s = AT_PROTO_FOLD_SRC(pa);
    s.word = pa.pf.word;
    const ulong head = ((ulong) pa.pf.seq_or_fold0 * pa.pf.n_slots + pa.slot) * NKV + g;
    if (!at_proto_fold_init(s, head, pa.slot, g, (raw & 0x7FFFFFFFu) / pa.pf.list_stride, pfd)) return nullptr;
    return &pfd;
}

// the tile's paged row (declared in src/hip_attn.hip): logical page and offset -> pool row
__device__ __forceinline__ const kv_t * at_page_row(kv_t * KV, const PagedBRow & pb, uint g, uint page, uint off, uint which) {
    const uint pid = pb.pt[pg_index(page, pb.wrap)];
    const uchar * rbuf;
    uint rnp, rpid;
    hot_resolve((ulong) pb.hot_desc, pb.slot, pid, (const uchar *) KV, pb.n_pages, rbuf, rnp, rpid);
    const ulong base = (((ulong) pb.slot * rnp + rpid) * 2 * NKV + which * NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
    return ((const kv_t *) rbuf) + base;
}

// Prefill K/V prep for a full-attention slot: a copy of the generated k_kvprep_b_impl (same conv,
// clip, tau, Q/R prep and fp16 conversion) with the cache row written through the page table. Keep it a
// copy: the Q/R and K/V values must match the dense path bit for bit.
__device__ __forceinline__ void k_kvprep_paged_b_impl(const uchar * PB, float * A, kv_t * KV, float * CS, const uint * pt, PagedPrepArgs & pa, v2u tgp, ushort tid, ushort sg, ushort lane) {
    KvPrepArgs & a = pa.a;
    __shared__ float red[4][8];
    const uint t = tgp.x, g = tgp.y, pos = a.p0 + t;
    const float tau = a.is_full ? 1.0f + a.log_alpha * log(max(1.0f, float(pos + 1) / a.log_floor)) : 1.0f;
    const float * qclip = (const float *) (PB + a.qclip_w);
    float q[3];
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3 + h, qi = t * (NH * HD) + H * HD + tid;
        q[h] = ((a.qhalf & 2) ? float(((const h16 *) (A + a.q_off))[qi]) : A[a.q_off + qi]) * qclip[H * HD + tid];
    }
    const uint c = g * HD + tid;
    float kv[2];
    const float scl = a.kdyn_off >= 0 ? (1.0f / 3.0f) : 0.4472135954999579f;
    for (int which = 0; which < 2; which++) {
        const uint xo = which == 0 ? a.k_off : a.v_off;
        const float * hh = CS + a.cs_off + (which * NKV * HD + c) * 3;
        const float * w = (const float *) (PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4;
        float x[4];
        for (int j = 0; j < 4; j++) { const int tt = int(t) - 3 + j; x[j] = tt >= 0 ? A[xo + tt * (NKV * HD) + c] : hh[3 + tt]; }
        float acc = w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3];
        const int dyn = which == 0 ? a.kdyn_off : a.vdyn_off;
        if (dyn >= 0) { const float * tp = A + dyn + t * 32 + g * 4; acc += tp[0] * x[3] + tp[1] * x[2] + tp[2] * x[1] + tp[3] * x[0]; }
        kv[which] = (x[3] + acc) * scl;
    }
    float r = 0;
    if (tid < 48) {
        const uint h = tid / 16, i = tid % 16, H = g * 3 + h;
        r = A[a.r_off + t * (NH * NREL) + H * NREL + i] * ((const float *) (PB + a.relclip_w))[H * NREL + i];
    }
    float rn = r * r;
    rn += simd_shuffle_xor(rn, 1); rn += simd_shuffle_xor(rn, 2); rn += simd_shuffle_xor(rn, 4); rn += simd_shuffle_xor(rn, 8);
    {
        const float s0 = simd_sum(q[0] * q[0]), s1 = simd_sum(q[1] * q[1]), s2 = simd_sum(q[2] * q[2]);
        const float s3 = simd_sum(kv[0] * kv[0]), s4 = simd_sum(kv[1] * kv[1]);
        const float s5 = simd_max(fabs(kv[0])), s6 = simd_max(fabs(kv[1]));
        if (lane == 0) { red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2; red[sg][3] = s3; red[sg][4] = s4; red[sg][5] = s5; red[sg][6] = s6; }
    }
    threadgroup_barrier(0);
    float tot[5];
    for (int i = 0; i < 5; i++) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];
    for (int h = 0; h < 3; h++) {
        const float f = clamp(QK_CLIP / (sqrt(tot[h]) + 1e-6f), 0.0f, 1.0f) * tau * 0.08838834764831845f;
        if (a.qhalf & 1) ((h16 *) (A + a.qp_off))[t * (NH * HD) + (g * 3 + h) * HD + tid] = h16(q[h] * f);
        else A[a.qp_off + t * (NH * HD) + (g * 3 + h) * HD + tid] = q[h] * f;
    }
    if (tid < 48) A[a.rp_off + t * (NH * NREL) + (g * 3 + tid / 16) * NREL + tid % 16] = r * clamp(REL_CLIP / (sqrt(rn) + 1e-6f), 0.0f, 1.0f) * tau;
    if ((pa.flags & 1u) == 0u) {
        const float kf = clamp(QK_CLIP / (sqrt(tot[3]) + 1e-6f), 0.0f, 1.0f), vf = rsqrt(tot[4] / HD + 1e-6f);
        const float k = kv[0] * kf, v = kv[1] * vf;
        // K/V reader (docs/loop-kv.md): bit 1 sends this chunk's own rows to the activation arena
        // (bound at slot 3) instead of the owner's pages, at (g, pos - kpos0) with stride cap.
        const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
        const uint pid = pt[pg_index(page, pa.pt_wrap)];
        const bool loc = (pa.flags & 2u) != 0u;
        const uint idx = (uint) ((int) pos - a.kpos0);
        const ulong pb_ = (((ulong) pa.slot * pa.n_pages + pid) * 2 * NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
        const ulong base = loc ? (ulong) a.k_base + (ulong) (g * a.cap + idx) * HD : pb_;
        const ulong vbase = loc ? (ulong) a.v_base + (ulong) (g * a.cap + idx) * HD : pb_ + NKV * (KV_PAGE * HD);
#ifdef KV8
        // the same code, scale and quantisation as k_kvprep_b's row (src/kernels.hip)
        const uint ck = kv_code(max(max(red[0][5], red[1][5]), max(red[2][5], red[3][5])) * kf);
        const uint cv = kv_code(max(max(red[0][6], red[1][6]), max(red[2][6], red[3][6])) * vf);
        KV[base + tid] = (kv_t) (int) kv_quant(k, kv_scale(ck), ck, tid);
        KV[vbase + tid] = (kv_t) (int) kv_quant(v, kv_scale(cv), cv, tid);
#else
        KV[base + tid] = h16(k);
        KV[vbase + tid] = h16(v);
#endif
    }
}

extern "C" __global__ void k_kvprep_paged_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    float * CS = (float *) __b4;
    PagedPrepArgs & pa = *(PagedPrepArgs *) __b5;
    const uint * pt = (const uint *) __b8;
    v2u tgp = mk_v2u(blockIdx.x, blockIdx.y);
    ushort tid = ((ushort) threadIdx.x), sg = ((ushort) (threadIdx.x >> 5)), lane = ((ushort) (threadIdx.x & 31));
    k_kvprep_paged_b_impl(PB, A, KV, CS, pt, pa, tgp, tid, sg, lane);
}

// prefill attention over full-attention pages (fp16 / KV8): the tile over the page pool. `nkeys != 0`
// reads a listed page set instead of the contiguous range (slot 7); the host chooses from the page table.
extern "C" __global__ void k_attn_b_paged(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    PagedBAttnArgs & pa = *(PagedBAttnArgs *) __b5;
    const uint * pt = (const uint *) __b8;
    PagedBRow pb;
    pb.pt = pt; pb.sel = (const uint *) __b7; pb.n_pages = pa.n_pages; pb.slot = pa.slot; pb.wrap = pa.pt_wrap;
    pb.sel_off = sel_resolve_group(pa.sel_off, pa.nkeys, blockIdx.y); pb.nkeys = pa.nkeys;
    pb.hot_desc = (const void *) ((ulong) pa.pad[0] | ((ulong) pa.pad[1] << 32));
    ProtoFold pfd;
    pb.pf = at_paged_b_fold(pa, blockIdx.y, pfd);
    v2u tgp = mk_v2u(blockIdx.x, blockIdx.y);
    k_attn_b_tile_body<AQT, 128, ROWS_PAGED>(PB, A, KV, pa.a, tgp, (ushort) threadIdx.x, &pb, pa.min_kpos);
}

// 16-query-token tile (256 threads = 8 waves, halves K/V global loads & KV8 dequant vs AQT=8; bit-identical!)
extern "C" __global__ void __launch_bounds__(256, 1) k_attn_b_paged16(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    PagedBAttnArgs & pa = *(PagedBAttnArgs *) __b5;
    const uint * pt = (const uint *) __b8;
    PagedBRow pb;
    pb.pt = pt; pb.sel = (const uint *) __b7; pb.n_pages = pa.n_pages; pb.slot = pa.slot; pb.wrap = pa.pt_wrap;
    pb.sel_off = sel_resolve_group(pa.sel_off, pa.nkeys, blockIdx.y); pb.nkeys = pa.nkeys;
    pb.hot_desc = (const void *) ((ulong) pa.pad[0] | ((ulong) pa.pad[1] << 32));
    ProtoFold pfd;
    pb.pf = at_paged_b_fold(pa, blockIdx.y, pfd);
    v2u tgp = mk_v2u(blockIdx.x, blockIdx.y);
    k_attn_b_tile_body<16, 256, ROWS_PAGED>(PB, A, KV, pa.a, tgp, (ushort) threadIdx.x, &pb, pa.min_kpos);
}

// ------------------------------------------------------------------------------------------------
// dense <-> paged ingest. One dispatch per K/V kind: blockIdx.z walks the kind's slots, blockIdx.y the
// KV group, blockIdx.x the positions. `dir` 0 copies dense -> paged, 1 paged -> dense (round trip /
// restore). Raw row copies: no re-quantization, so a kv8/fp16 record moves byte-exactly.
extern "C" __global__ void k_page_ingest(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                         void * __b6, void * __b7, void * __b8, void * __b9) {
    kv_t * D = (kv_t *) __b3;
    kv_t * P = (kv_t *) __b8;
    const uint * pt = (const uint *) __b9;
    PageIoArgs & a = *(PageIoArgs *) __b5;
    const uint i = blockIdx.x, g = blockIdx.y, slot = a.slot0 + blockIdx.z, tid = threadIdx.x;
    if (i >= a.n || tid >= HD) return;
    const uint p = a.pos0 + i;
    const uint page = p / KV_PAGE, off = p % KV_PAGE;
    const uint pid = pt[pg_index(page, a.pt_wrap)];
    const uint didx = a.ring ? (p % a.cap) : p;
    #pragma unroll
    for (uint which = 0; which < 2; which++) {
        const ulong d = (((ulong) (slot * 2 + which) * NKV) + g) * a.cap * HD + (ulong) didx * HD + tid;
        const ulong q = (((ulong) slot * a.n_pages + pid) * 2 * NKV + which * NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) off * HD + tid;
        if (a.dir == 0) P[q] = D[d]; else D[d] = P[q];
    }
}

// one position, all groups, one slot of a kind (both K and V): relocation / paste primitive
extern "C" __global__ void k_kvcopy_paged(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                          void * __b6, void * __b7, void * __b8, void * __b9) {
    kv_t * D = (kv_t *) __b3;
    kv_t * P = (kv_t *) __b8;
    const uint * pt = (const uint *) __b9;
    PagedRowArgs & a = *(PagedRowArgs *) __b5;
    const uint g = blockIdx.x, which = blockIdx.y, tid = threadIdx.x;
    if (tid >= HD) return;
    const uint page = a.pos / KV_PAGE, off = a.pos % KV_PAGE;
    const uint pid = pt[pg_index(page, a.pt_wrap)];
    const uint didx = a.ring ? (a.pos % a.cap) : a.pos;
    const ulong d = (((ulong) (a.slot * 2 + which) * NKV) + g) * a.cap * HD + (ulong) didx * HD + tid;
    const ulong q = (((ulong) a.slot * a.n_pages + pid) * 2 * NKV + which * NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) off * HD + tid;
    if (a.dir == 0) P[q] = D[d]; else D[d] = P[q];
}

// page -> page, every slot of the kind, both K and V: copy-on-write / prefix pinning / disk paste
extern "C" __global__ void k_page_copy(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    kv_t * P = (kv_t *) __b3;
    PageCopyArgs & a = *(PageCopyArgs *) __b5;
    const uint slot = blockIdx.x, wg = blockIdx.y;
    const ulong src = (((ulong) slot * a.n_pages + a.src) * 2 * NKV + wg) * (ulong) (KV_PAGE * HD);
    const ulong dst = (((ulong) slot * a.n_pages + a.dst) * 2 * NKV + wg) * (ulong) (KV_PAGE * HD);
    for (uint i = threadIdx.x; i < KV_PAGE * HD; i += blockDim.x) P[dst + i] = P[src + i];
}

// one page-table entry (host allocates the pid, the device writes the table so no host->device copy is
// on the decode path; the two parities keep one table per in-flight step)
extern "C" __global__ void k_pt_set(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    uint * pt = (uint *) __b3;
    PtSetArgs & a = *(PtSetArgs *) __b5;
    pt[a.idx] = a.pid;
}

// Batched page-table update: writes `n` `(idx, pid)` pairs from inline slot 8 in one launch.
struct PtSetBatchArgs { uint n, pad0, pad1, pad2; };
extern "C" __global__ void k_pt_set_batch(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8)
{
    uint * pt = (uint *) __b3;
    const PtSetBatchArgs & a = *(const PtSetBatchArgs *) __b5;
    const uint2 * pairs = (const uint2 *) __b8;
    const uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.n) {
        const uint2 p = pairs[i];
        pt[p.x] = p.y;
    }
}

// ------------------------------------------------------------------------------------------------
// --loop-cd on the paged prefill path: the tail slots' K/V row at `pos`, saved to / restored from a raw
// byte backup. One entry per (slot, K or V); the pool is bound at 3, the backup at 8, the stream's page
// table at 9. dir 0: pool -> backup, dir 1: backup -> pool. Byte copies only: a kv8 row moves as it is.
// `dst` is a byte offset; an entry's copy is NKV rows of HD * sizeof(kv_t) bytes.
struct KvBakPagedArgs { uint n, dir, n_pages, pt_wrap, pos, pad[3]; uint slot[24]; uint dst[24]; };

extern "C" __global__ void k_loopcd_kv_paged(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                             void * __b6, void * __b7, void * __b8, void * __b9) {
    const KvBakPagedArgs & a = *(const KvBakPagedArgs *) __b5;
    unsigned char * KV = (unsigned char *) __b3;
    unsigned char * BAK = (unsigned char *) __b8;
    const uint * pt = (const uint *) __b9;
    const uint e = blockIdx.y, g = blockIdx.x;
    if (e >= a.n) return;
    const uint which = e & 1u, s = a.slot[e];
    const uint page = a.pos / KV_PAGE, off = a.pos % KV_PAGE;
    const uint pid = pt[pg_index(page, a.pt_wrap)];
    const ulong row = (((ulong) s * a.n_pages + pid) * 2 * NKV + which * NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) off * HD;
    unsigned char * p = KV + row * sizeof(kv_t);
    unsigned char * b = BAK + (ulong) a.dst[e] + (ulong) g * (HD * sizeof(kv_t));
    for (uint i = threadIdx.x; i < HD * sizeof(kv_t); i += blockDim.x)
        if (a.dir) p[i] = b[i]; else b[i] = p[i];     // dir 1: restore, dir 0: save (Engine::kv_row_bak)
}

// ------------------------------------------------------------------------------------------------
// SCR / NoPE arbitrary chunk relocation: copy `n` raw K/V rows (fp16 or kv8, never re-quantised)
// from logical positions [src_pos0, src_pos0 + n) through src_pt (slot 8) to [dst_pos0, dst_pos0 + n)
// through dst_pt (slot 9), across all `n_slots` of the kind in pool `P` (slot 3).
// Source and destination pids for any written page must be disjoint (guaranteed by the planner).
// grid = (n, NKV, n_slots), block = HD (128).
struct PageRelocArgs { uint n, src_pos0, dst_pos0, n_pages, src_wrap, dst_wrap, n_slots, pad; };

extern "C" __global__ void k_page_reloc_rows(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
                                             void * __b6, void * __b7, void * __b8, void * __b9) {
    kv_t * P = (kv_t *) __b3;
    const PageRelocArgs & a = *(const PageRelocArgs *) __b5;
    const uint * src_pt = (const uint *) __b8;
    const uint * dst_pt = (const uint *) __b9;
    const uint i = blockIdx.x, g = blockIdx.y, slot = blockIdx.z, tid = threadIdx.x;
    if (i >= a.n || slot >= a.n_slots || tid >= HD) return;
    const uint sp = a.src_pos0 + i, dp = a.dst_pos0 + i;
    const uint spid = src_pt[pg_index(sp / KV_PAGE, a.src_wrap)], soff = sp % KV_PAGE;
    const uint dpid = dst_pt[pg_index(dp / KV_PAGE, a.dst_wrap)], doff = dp % KV_PAGE;
    #pragma unroll
    for (uint which = 0; which < 2; which++) {
        const ulong s = (((ulong) slot * a.n_pages + spid) * 2 * NKV + which * NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) soff * HD + tid;
        const ulong d = (((ulong) slot * a.n_pages + dpid) * 2 * NKV + which * NKV + g) * (ulong) (KV_PAGE * HD) + (ulong) doff * HD + tid;
        P[d] = P[s];
    }
}

// ------------------------------------------------------------------------------------------------
// Zero-sync GPU VRAM hot-page cache management for `--kv-host --sparse-topk [--sparse-prefetch-k]`.
// Works format-agnostically across all paged full-attention KV formats (pf-kivi64, ls-kivi72, kv8, fp16).
struct HotPlanReq {
    uint seq, sel_off, n_sel, sealed_lim, pf_off, par;
};
struct HotPlanArgs {
    uint slot, n_reqs, max_act_miss, max_pf_miss;
    uint pt_base, pt_stride, has_pf, pad0;
    ulong reqs_ptr;
};

// Plan active + dual-topK prefetch promotions for one full-attention slot across arbitrary `n_reqs` streams.
// Grid = (1, 1, 1), block = 256.
// __b0 = HotCacheDesc, __b1 = MISS_ACT, __b2 = MISS_PF, __b3 = PTAB0, __b4 = PTAB1, __b5 = SEL, __b6 = HotPlanArgs.
extern "C" __global__ void k_hot_cache_plan(void * __b0, void * __b1, void * __b2, void * __b3,
                                            void * __b4, void * __b5, void * __b6) {
    const HotCacheDesc * hd = (const HotCacheDesc *) __b0;
    uint * MISS_ACT = (uint *) __b1;
    uint * MISS_PF = (uint *) __b2;
    const uint * PTAB0 = (const uint *) __b3;
    const uint * PTAB1 = (const uint *) __b4;
    const uint * SEL = (const uint *) __b5;
    const HotPlanArgs & a = *(const HotPlanArgs *) __b6;
    const HotPlanReq * REQS = (const HotPlanReq *) a.reqs_ptr;

    const uint tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    const uint cap = hd->cap_pages;
    const uint full_n = hd->full_n_pages;
    ushort * p2l = (ushort *) hd->pid_to_line + (ulong) a.slot * full_n;
    uint * l2p = (uint *) hd->line_to_pid + (ulong) a.slot * cap;
    uint * lstamp = (uint *) hd->line_stamp + (ulong) a.slot * cap;
    uint * clk = (uint *) hd->slot_clock + (ulong) a.slot * 4u;

    __shared__ HotPlanReq s_reqs[64];
    __shared__ uint raw_miss_pids[1024];
    __shared__ uint act_miss_pids[1024];
    __shared__ uint pf_miss_pids[512];
    __shared__ uint w_cnt[8];
    __shared__ uint step_s, n_raw_s, n_am_s, n_pm_s, act_cnt_s, pf_cnt_s, hits_s;

    const uint n_reqs = min(a.n_reqs, 64u);
    if (tid < n_reqs) s_reqs[tid] = REQS[tid];
    if (tid == 0u) {
        const uint step = clk[0] + 1u;
        clk[0] = step;
        step_s = step;
        n_raw_s = 0u;
        hits_s = 0u;
        act_cnt_s = 0u;
        pf_cnt_s = 0u;
    }
    threadgroup_barrier(0);
    const uint step = step_s;

    // Pass 1a (parallel across 8 warps = 8 streams concurrently): lookup `SEL -> PTAB -> p2l`,
    // stamp hits immediately, and collect raw miss pids into LDS (hiding 100% of DRAM latency!).
    uint my_hits = 0u;
    for (uint r = sg; r < n_reqs; r += 8u) {
        const HotPlanReq & rq = s_reqs[r];
        const uint * pt = ((rq.par & 1u) ? PTAB1 : PTAB0) + a.pt_base + (ulong) rq.seq * a.pt_stride;
        const bool per_g = (rq.sel_off & 0x80000000u) != 0u;
        const uint * sp = SEL + (rq.sel_off & 0x7FFFFFFFu);
        const uint ns = per_g ? (rq.n_sel * NKV) : rq.n_sel;
        const uint slim = rq.sealed_lim;
        for (uint i = lane; i < ns; i += 32u) {
            const uint page = sp[i];
            if (page >= slim) continue;
            const uint pid = pt[page];
            if (pid >= full_n) continue;
            const ushort line = p2l[pid];
            if (line < 0xFFFEu) {
                lstamp[line] = step;
                my_hits++;
            } else if (line == 0xFFFFu) {
                const uint idx = atomicAdd(&n_raw_s, 1u);
                if (idx < 1024u) raw_miss_pids[idx] = pid;
            }
        }
    }
    // Wave32 hit sum
    my_hits += (uint) simd_shuffle_xor((int) my_hits, 1);
    my_hits += (uint) simd_shuffle_xor((int) my_hits, 2);
    my_hits += (uint) simd_shuffle_xor((int) my_hits, 4);
    my_hits += (uint) simd_shuffle_xor((int) my_hits, 8);
    my_hits += (uint) simd_shuffle_xor((int) my_hits, 16);
    if (lane == 0u) atomicAdd(&hits_s, my_hits);
    threadgroup_barrier(0);

    if (tid == 0u) {
        clk[1] += hits_s;
        const uint n_raw = min(n_raw_s, 1024u);
        const uint am_lim = min(a.max_act_miss, 1024u);
        uint n_am = 0u;
        for (uint j = 0u; j < n_raw && n_am < am_lim; j++) {
            const uint pid = raw_miss_pids[j];
            if (p2l[pid] == 0xFFFFu) {
                p2l[pid] = 0xFFFEu;
                act_miss_pids[n_am++] = pid;
            }
        }
        n_am_s = n_am;
    }
    threadgroup_barrier(0);

    // Pass 1b: O(cap) 2-tier parallel CLOCK victim selection (256 lines/chunk via wave32 ballot).
    // Tier 0 prefers empty or cold lines (`stamp + 1 < step`); Tier 1 takes remaining `stamp < step`
    // lines (strictly never evicting any line touched on the current `step`).
    const uint n_am = n_am_s;
    const uint start0 = cap ? ((step * 257u) % cap) : 0u;
    for (uint tier = 0u; tier < 2u && act_cnt_s < n_am; tier++) {
        for (uint base = 0u; base < cap && act_cnt_s < n_am; base += 256u) {
            const uint off = base + tid;
            bool ok = false;
            uint line = 0u;
            if (off < cap) {
                line = off + start0;
                if (line >= cap) line -= cap;
                const uint old = l2p[line];
                const uint st = (old == 0xFFFFFFFFu) ? 0u : lstamp[line];
                ok = (tier == 0u) ? (old == 0xFFFFFFFFu || st + 1u < step) : (st < step);
            }
            const uint wmask = (uint) __ballot(ok);
            const uint wpop = __popc(wmask);
            const uint wrank = __popc(wmask & ((1u << lane) - 1u));
            if (lane == 0u) w_cnt[sg] = wpop;
            threadgroup_barrier(0);
            uint wbase = 0u, tot = 0u;
            #pragma unroll
            for (uint w = 0u; w < 8u; w++) {
                if (w < sg) wbase += w_cnt[w];
                tot += w_cnt[w];
            }
            const uint base_idx = act_cnt_s;
            const uint idx = base_idx + wbase + wrank;
            if (ok && idx < n_am) {
                const uint pid = act_miss_pids[idx];
                const uint old = l2p[line];
                if (old < full_n) p2l[old] = 0xFFFFu;
                l2p[line] = pid;
                lstamp[line] = step;
                p2l[pid] = (ushort) line;
                MISS_ACT[1u + idx * 2u + 0u] = pid;
                MISS_ACT[1u + idx * 2u + 1u] = line;
            }
            threadgroup_barrier(0);
            if (tid == 0u) act_cnt_s = min(n_am, base_idx + tot);
            threadgroup_barrier(0);
        }
    }

    // Restore any unscheduled active misses back to 0xFFFF (Host-RAM fallback) in parallel.
    for (uint j = tid; j < n_am; j += 256u) {
        const uint pid = act_miss_pids[j];
        if (p2l[pid] == 0xFFFEu) p2l[pid] = 0xFFFFu;
    }
    if (tid == 0u) {
        MISS_ACT[0] = act_cnt_s;
        clk[2] += act_cnt_s;
        n_raw_s = 0u;
        n_pm_s = 0u;
    }
    threadgroup_barrier(0);

    // Pass 2a (parallel across 8 warps): scan dual-topK prefetch pages (`top_k .. prefetch_k`).
    if (a.has_pf) {
        for (uint r = sg; r < n_reqs; r += 8u) {
            const HotPlanReq & rq = s_reqs[r];
            if (rq.pf_off == 0xFFFFFFFFu) continue;
            const uint * pt = ((rq.par & 1u) ? PTAB1 : PTAB0) + a.pt_base + (ulong) rq.seq * a.pt_stride;
            const bool per_g = (rq.sel_off & 0x80000000u) != 0u;
            const uint g_lim = per_g ? NKV : 1u;
            const uint slim = rq.sealed_lim;
            for (uint gg = 0u; gg < g_lim; gg++) {
                const uint * pf = SEL + rq.pf_off + (per_g ? gg * 64u : 0u);
                const uint npf = pf[0];
                for (uint i = lane; i < npf; i += 32u) {
                    const uint page = pf[1u + i];
                    if (page >= slim) continue;
                    const uint pid = pt[page];
                    if (pid >= full_n) continue;
                    const ushort line = p2l[pid];
                    if (line < 0xFFFEu) {
                        lstamp[line] = step; // already hot -> keep warm
                    } else if (line == 0xFFFFu) {
                        const uint idx = atomicAdd(&n_raw_s, 1u);
                        if (idx < 1024u) raw_miss_pids[idx] = pid;
                    }
                }
            }
        }
        threadgroup_barrier(0);
        if (tid == 0u) {
            const uint n_raw = min(n_raw_s, 1024u);
            const uint pm_lim = min(a.max_pf_miss, 512u);
            uint n_pm = 0u;
            for (uint j = 0u; j < n_raw && n_pm < pm_lim; j++) {
                const uint pid = raw_miss_pids[j];
                if (p2l[pid] == 0xFFFFu) {
                    p2l[pid] = 0xFFFEu;
                    pf_miss_pids[n_pm++] = pid;
                }
            }
            // Immediately clear temporary 0xFFFE dedup marks back to 0xFFFF; async `k_hot_cache_fill`
            // on `pf_stream` publishes `p2l[pid] = line` ONLY AFTER the Host->VRAM copy completes!
            for (uint j = 0u; j < n_pm; j++) p2l[pf_miss_pids[j]] = 0xFFFFu;
            n_pm_s = n_pm;
        }
        threadgroup_barrier(0);
    }

    // Pass 2b: O(cap) 2-tier parallel CLOCK victim reservation for dual-topK async prefetch
    // (strictly `stamp < step`, never evicting active pages or earlier victims of this step).
    const uint n_pm = n_pm_s;
    const uint start1 = cap ? ((start0 + 131u) % cap) : 0u;
    for (uint tier = 0u; tier < 2u && pf_cnt_s < n_pm; tier++) {
        for (uint base = 0u; base < cap && pf_cnt_s < n_pm; base += 256u) {
            const uint off = base + tid;
            bool ok = false;
            uint line = 0u;
            if (off < cap) {
                line = off + start1;
                if (line >= cap) line -= cap;
                const uint old = l2p[line];
                const uint st = (old == 0xFFFFFFFFu) ? 0u : lstamp[line];
                ok = (tier == 0u) ? (old == 0xFFFFFFFFu || st + 1u < step) : (st < step);
            }
            const uint wmask = (uint) __ballot(ok);
            const uint wpop = __popc(wmask);
            const uint wrank = __popc(wmask & ((1u << lane) - 1u));
            if (lane == 0u) w_cnt[sg] = wpop;
            threadgroup_barrier(0);
            uint wbase = 0u, tot = 0u;
            #pragma unroll
            for (uint w = 0u; w < 8u; w++) {
                if (w < sg) wbase += w_cnt[w];
                tot += w_cnt[w];
            }
            const uint base_idx = pf_cnt_s;
            const uint idx = base_idx + wbase + wrank;
            if (ok && idx < n_pm) {
                const uint pid = pf_miss_pids[idx];
                const uint old = l2p[line];
                if (old < full_n) p2l[old] = 0xFFFFu;
                l2p[line] = pid;
                lstamp[line] = step;
                // Do NOT set `p2l[pid]` yet; `k_hot_cache_fill(publish_map=1)` publishes after copy.
                MISS_PF[1u + idx * 2u + 0u] = pid;
                MISS_PF[1u + idx * 2u + 1u] = line;
            }
            threadgroup_barrier(0);
            if (tid == 0u) pf_cnt_s = min(n_pm, base_idx + tot);
            threadgroup_barrier(0);
        }
    }

    if (tid == 0u && a.has_pf) {
        MISS_PF[0] = pf_cnt_s;
        clk[3] += pf_cnt_s;
    }
}

struct HotFillArgs {
    uint slot, publish_map, max_items, pad0;
};

// Coalesced 16-byte `uint4` Host-RAM -> VRAM hot-cache copy for active misses (`publish_map=0`,
// main stream) and async dual-topK prefetch misses (`publish_map=1`, non-blocking `pf_stream`).
// Grid = (max_items, 1, 1), block = 256.
// __b0 = KV (pinned host full pool), __b1 = HotCacheDesc, __b2 = MISS ([count, pid0, line0, ...]), __b3 = HotFillArgs.
extern "C" __global__ void k_hot_cache_fill(void * __b0, void * __b1, void * __b2, void * __b3) {
    const uchar * KV = (const uchar *) __b0;
    const HotCacheDesc * hd = (const HotCacheDesc *) __b1;
    const uint * MISS = (const uint *) __b2;
    const HotFillArgs & a = *(const HotFillArgs *) __b3;
    const uint idx = blockIdx.x;
    if (idx >= a.max_items || idx >= MISS[0]) return;
    const uint pid = MISS[1u + idx * 2u + 0u];
    const uint line = MISS[1u + idx * 2u + 1u];
    const ulong pb = (ulong) hd->page_bytes;
    const uint n_vec = (uint) (pb >> 4);
    const uint4 * src = (const uint4 *) (KV + ((ulong) a.slot * hd->full_n_pages + pid) * pb);
    uint4 * dst = (uint4 *) ((uchar *) hd->hot_buf + ((ulong) a.slot * hd->cap_pages + line) * pb);
    for (uint i = threadIdx.x; i < n_vec; i += 256u) dst[i] = src[i];
    if (a.publish_map) {
        threadgroup_barrier(0);
        __threadfence();
        if (threadIdx.x == 0u) {
            ((ushort *) hd->pid_to_line)[(ulong) a.slot * hd->full_n_pages + pid] = (ushort) line;
        }
    }
}

struct HotInvalArgs {
    uint clear_all, n_pids, pad0, pad1;
};

// Invalidate recycled/copied physical page IDs (or wipe the entire hot cache on reset/restore).
// Grid = (clear_all ? n_slots : n_slots, 1, 1), block = 256.
// __b0 = HotCacheDesc, __b1 = PIDS (u32[n_pids]), __b2 = HotInvalArgs.
extern "C" __global__ void k_hot_cache_inval(void * __b0, void * __b1, void * __b2) {
    const HotCacheDesc * hd = (const HotCacheDesc *) __b0;
    const uint * PIDS = (const uint *) __b1;
    const HotInvalArgs & a = *(const HotInvalArgs *) __b2;
    const uint slot = blockIdx.x, tid = threadIdx.x;
    if (slot >= hd->n_slots) return;
    ushort * p2l = (ushort *) hd->pid_to_line + (ulong) slot * hd->full_n_pages;
    uint * l2p = (uint *) hd->line_to_pid + (ulong) slot * hd->cap_pages;
    uint * lstamp = (uint *) hd->line_stamp + (ulong) slot * hd->cap_pages;
    if (a.clear_all) {
        for (uint p = tid; p < hd->full_n_pages; p += 256u) p2l[p] = 0xFFFFu;
        for (uint c = tid; c < hd->cap_pages; c += 256u) { l2p[c] = 0xFFFFFFFFu; lstamp[c] = 0u; }
        if (tid < 4u) ((uint *) hd->slot_clock)[slot * 4u + tid] = 0u;
    } else {
        for (uint i = tid; i < a.n_pids; i += 256u) {
            const uint pid = PIDS[i];
            if (pid < hd->full_n_pages) {
                const ushort line = p2l[pid];
                if (line < hd->cap_pages) {
                    p2l[pid] = 0xFFFFu;
                    l2p[line] = 0xFFFFFFFFu;
                    lstamp[line] = 0u;
                }
            }
        }
    }
}

// Sparse paged decode attention for fp16 and --kv8 full-attention pools: the listed instantiation
// of `k_attn_paged_d_impl`. `sel_pages[sel_off .. sel_off + n_sel)` is the ascending page set.
struct SparseAttnArgs { PagedAttnArgs pa; uint n_sel, pps, sel_off, pad0; };

extern "C" __global__ void k_attn_paged_sparse_d(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    kv_t * KV = (kv_t *) __b3;
    float * CS = (float *) __b4;
    SparseAttnArgs & sa = *(SparseAttnArgs *) __b5;
    atomic_uint * CTR = (atomic_uint *) __b7;
    const uint * ptab = (const uint *) __b8;
    const uint * sel_pages = (const uint *) __b9;
    PagedAttnArgs pa = sa.pa;
    pa.a.nkeys = sa.n_sel * KV_PAGE;
    pa.a.kps = sa.pps * KV_PAGE;
    k_attn_paged_d_impl<true>(PB, A, KV, ptab, sel_pages, sa.sel_off, CS, pa, CTR,
                              mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

#include "hip_serve.hip"
#include "hip_stats.hip"
#include "hip_kivi.hip"
#include "hip_e8.hip"
#include "hip_spec.hip"

#endif
