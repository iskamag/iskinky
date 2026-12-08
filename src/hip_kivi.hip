// Polarity-Flipped LS-KIVI-64 (`--kivi64`) and LS-KIVI-72 (`--kivi72`) production gfx1030 kernels.
//
// Sealed 32-token page layout (exact 64-byte cacheline aligned, zero WHT-128, zero Lloyd-Max LUT):
//   Half-block 3-bit (`KIVI3_HALF_B = 1792 B`, 28 CL):
//     [0..128)    : uchar z[128]      (E3M4 signed fp8 per-channel zero-point, range [-15.5, 15.5])
//     [128..256)  : uchar rng[128]    (UFP8 E4M4 unsigned fp8 per-channel range, range [0, 62.0])
//     [256..1280) : lo2[32][32 B]     (token-major 2 low bits: 16 dims/uint32, 8 uint32/tok)
//     [1280..1792): hi1[32][16 B]     (token-major high bit: 32 dims/uint32, 4 uint32/tok)
//   Half-block 4-bit (`KIVI4_HALF_B = 2304 B`, 36 CL):
//     [0..128)    : uchar z[128]      (E3M4 signed fp8)
//     [128..256)  : uchar rng[128]    (UFP8 E4M4 unsigned fp8)
//     [256..2304) : q4[32][64 B]      (token-major 4-bit nibbles: exact 1 cacheline/token!)
//   Head-block (K then V):
//     PF-KIVI64 SWA  (`kivi_bits = 2`: K=3b, V=4b): 1792 + 2304 = 4096 B (64 CL), page = 32,768 B (32 KiB)
//     PF-KIVI64 Full (`kivi_bits = 1`: K=4b, V=3b): 2304 + 1792 = 4096 B (64 CL), page = 32,768 B (32 KiB)
//     LS-KIVI72      (`kivi_bits = 3`: K=4b, V=4b): 2304 + 2304 = 4608 B (72 CL), page = 36,864 B (36 KiB)
//   Active partial tail staging (appended at `n_slots * n_pages * NKV * head_bytes` in the SAME pool buf):
//     [seq][slot][which (0=K,1=V)][g (0..7)][row (0..39)][128 B kv8]  (`KIVI_TAIL_SLOT_B = 81,920 B`)
//     Matches `src/kivi.rs` and `src/kvrec.rs` bit-for-bit; independent of `#ifdef KV8`.
// Included from `src/hip_paged.hip` before `src/hip_spec.hip`; registered in `build.rs`.
#ifndef HIP_KIVI_HIP
#define HIP_KIVI_HIP

#define KIVI_META_B       256u
#define KIVI3_LO2_OFF     256u
#define KIVI3_HI1_OFF     1280u
#define KIVI3_HALF_B      1792u
#define KIVI4_Q4_OFF      256u
#define KIVI4_HALF_B      2304u
#define KIVI64_HEAD_B     4096u
#define KIVI72_HEAD_B     4608u
#define KIVI_TAIL_ROWS    40u
#define KIVI_TAIL_HEAD_B  (KIVI_TAIL_ROWS * HD)
#define KIVI_TAIL_SLOT_B  (2u * NKV * KIVI_TAIL_HEAD_B)

// Exact 256-entry E3M4 (signed, bias=4) and UFP8 E4M4 (unsigned, bias=10) decode LUTs (1 KiB each).
// Matches `src/kivi.rs::{dec_e3m4, dec_ufp8}` bit-for-bit.
__device__ __constant__ float KIVI_E3M4_LUT[256] = {
    0.0f, 0.0078125f, 0.015625f, 0.0234375f, 0.03125f, 0.0390625f, 0.046875f, 0.0546875f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.1328125f, 0.140625f, 0.1484375f, 0.15625f, 0.1640625f, 0.171875f, 0.1796875f,
    0.1875f, 0.1953125f, 0.203125f, 0.2109375f, 0.21875f, 0.2265625f, 0.234375f, 0.2421875f,
    0.25f, 0.265625f, 0.28125f, 0.296875f, 0.3125f, 0.328125f, 0.34375f, 0.359375f,
    0.375f, 0.390625f, 0.40625f, 0.421875f, 0.4375f, 0.453125f, 0.46875f, 0.484375f,
    0.5f, 0.53125f, 0.5625f, 0.59375f, 0.625f, 0.65625f, 0.6875f, 0.71875f,
    0.75f, 0.78125f, 0.8125f, 0.84375f, 0.875f, 0.90625f, 0.9375f, 0.96875f,
    1.0f, 1.0625f, 1.125f, 1.1875f, 1.25f, 1.3125f, 1.375f, 1.4375f,
    1.5f, 1.5625f, 1.625f, 1.6875f, 1.75f, 1.8125f, 1.875f, 1.9375f,
    2.0f, 2.125f, 2.25f, 2.375f, 2.5f, 2.625f, 2.75f, 2.875f,
    3.0f, 3.125f, 3.25f, 3.375f, 3.5f, 3.625f, 3.75f, 3.875f,
    4.0f, 4.25f, 4.5f, 4.75f, 5.0f, 5.25f, 5.5f, 5.75f,
    6.0f, 6.25f, 6.5f, 6.75f, 7.0f, 7.25f, 7.5f, 7.75f,
    8.0f, 8.5f, 9.0f, 9.5f, 10.0f, 10.5f, 11.0f, 11.5f,
    12.0f, 12.5f, 13.0f, 13.5f, 14.0f, 14.5f, 15.0f, 15.5f,
    -0.0f, -0.0078125f, -0.015625f, -0.0234375f, -0.03125f, -0.0390625f, -0.046875f, -0.0546875f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.1328125f, -0.140625f, -0.1484375f, -0.15625f, -0.1640625f, -0.171875f, -0.1796875f,
    -0.1875f, -0.1953125f, -0.203125f, -0.2109375f, -0.21875f, -0.2265625f, -0.234375f, -0.2421875f,
    -0.25f, -0.265625f, -0.28125f, -0.296875f, -0.3125f, -0.328125f, -0.34375f, -0.359375f,
    -0.375f, -0.390625f, -0.40625f, -0.421875f, -0.4375f, -0.453125f, -0.46875f, -0.484375f,
    -0.5f, -0.53125f, -0.5625f, -0.59375f, -0.625f, -0.65625f, -0.6875f, -0.71875f,
    -0.75f, -0.78125f, -0.8125f, -0.84375f, -0.875f, -0.90625f, -0.9375f, -0.96875f,
    -1.0f, -1.0625f, -1.125f, -1.1875f, -1.25f, -1.3125f, -1.375f, -1.4375f,
    -1.5f, -1.5625f, -1.625f, -1.6875f, -1.75f, -1.8125f, -1.875f, -1.9375f,
    -2.0f, -2.125f, -2.25f, -2.375f, -2.5f, -2.625f, -2.75f, -2.875f,
    -3.0f, -3.125f, -3.25f, -3.375f, -3.5f, -3.625f, -3.75f, -3.875f,
    -4.0f, -4.25f, -4.5f, -4.75f, -5.0f, -5.25f, -5.5f, -5.75f,
    -6.0f, -6.25f, -6.5f, -6.75f, -7.0f, -7.25f, -7.5f, -7.75f,
    -8.0f, -8.5f, -9.0f, -9.5f, -10.0f, -10.5f, -11.0f, -11.5f,
    -12.0f, -12.5f, -13.0f, -13.5f, -14.0f, -14.5f, -15.0f, -15.5f,
};

__device__ __constant__ float KIVI_UFP8_LUT[256] = {
    0.0f, 0.0001220703125f, 0.000244140625f, 0.0003662109375f, 0.00048828125f, 0.0006103515625f, 0.000732421875f, 0.0008544921875f,
    0.0009765625f, 0.0010986328125f, 0.001220703125f, 0.0013427734375f, 0.00146484375f, 0.0015869140625f, 0.001708984375f, 0.0018310546875f,
    0.001953125f, 0.0020751953125f, 0.002197265625f, 0.0023193359375f, 0.00244140625f, 0.0025634765625f, 0.002685546875f, 0.0028076171875f,
    0.0029296875f, 0.0030517578125f, 0.003173828125f, 0.0032958984375f, 0.00341796875f, 0.0035400390625f, 0.003662109375f, 0.0037841796875f,
    0.00390625f, 0.004150390625f, 0.00439453125f, 0.004638671875f, 0.0048828125f, 0.005126953125f, 0.00537109375f, 0.005615234375f,
    0.005859375f, 0.006103515625f, 0.00634765625f, 0.006591796875f, 0.0068359375f, 0.007080078125f, 0.00732421875f, 0.007568359375f,
    0.0078125f, 0.00830078125f, 0.0087890625f, 0.00927734375f, 0.009765625f, 0.01025390625f, 0.0107421875f, 0.01123046875f,
    0.01171875f, 0.01220703125f, 0.0126953125f, 0.01318359375f, 0.013671875f, 0.01416015625f, 0.0146484375f, 0.01513671875f,
    0.015625f, 0.0166015625f, 0.017578125f, 0.0185546875f, 0.01953125f, 0.0205078125f, 0.021484375f, 0.0224609375f,
    0.0234375f, 0.0244140625f, 0.025390625f, 0.0263671875f, 0.02734375f, 0.0283203125f, 0.029296875f, 0.0302734375f,
    0.03125f, 0.033203125f, 0.03515625f, 0.037109375f, 0.0390625f, 0.041015625f, 0.04296875f, 0.044921875f,
    0.046875f, 0.048828125f, 0.05078125f, 0.052734375f, 0.0546875f, 0.056640625f, 0.05859375f, 0.060546875f,
    0.0625f, 0.06640625f, 0.0703125f, 0.07421875f, 0.078125f, 0.08203125f, 0.0859375f, 0.08984375f,
    0.09375f, 0.09765625f, 0.1015625f, 0.10546875f, 0.109375f, 0.11328125f, 0.1171875f, 0.12109375f,
    0.125f, 0.1328125f, 0.140625f, 0.1484375f, 0.15625f, 0.1640625f, 0.171875f, 0.1796875f,
    0.1875f, 0.1953125f, 0.203125f, 0.2109375f, 0.21875f, 0.2265625f, 0.234375f, 0.2421875f,
    0.25f, 0.265625f, 0.28125f, 0.296875f, 0.3125f, 0.328125f, 0.34375f, 0.359375f,
    0.375f, 0.390625f, 0.40625f, 0.421875f, 0.4375f, 0.453125f, 0.46875f, 0.484375f,
    0.5f, 0.53125f, 0.5625f, 0.59375f, 0.625f, 0.65625f, 0.6875f, 0.71875f,
    0.75f, 0.78125f, 0.8125f, 0.84375f, 0.875f, 0.90625f, 0.9375f, 0.96875f,
    1.0f, 1.0625f, 1.125f, 1.1875f, 1.25f, 1.3125f, 1.375f, 1.4375f,
    1.5f, 1.5625f, 1.625f, 1.6875f, 1.75f, 1.8125f, 1.875f, 1.9375f,
    2.0f, 2.125f, 2.25f, 2.375f, 2.5f, 2.625f, 2.75f, 2.875f,
    3.0f, 3.125f, 3.25f, 3.375f, 3.5f, 3.625f, 3.75f, 3.875f,
    4.0f, 4.25f, 4.5f, 4.75f, 5.0f, 5.25f, 5.5f, 5.75f,
    6.0f, 6.25f, 6.5f, 6.75f, 7.0f, 7.25f, 7.5f, 7.75f,
    8.0f, 8.5f, 9.0f, 9.5f, 10.0f, 10.5f, 11.0f, 11.5f,
    12.0f, 12.5f, 13.0f, 13.5f, 14.0f, 14.5f, 15.0f, 15.5f,
    16.0f, 17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f, 23.0f,
    24.0f, 25.0f, 26.0f, 27.0f, 28.0f, 29.0f, 30.0f, 31.0f,
    32.0f, 34.0f, 36.0f, 38.0f, 40.0f, 42.0f, 44.0f, 46.0f,
    48.0f, 50.0f, 52.0f, 54.0f, 56.0f, 58.0f, 60.0f, 62.0f,
};

__device__ __forceinline__ uchar kivi_enc_e3m4(float x) {
    const uchar s = (x < 0.0f) ? 0x80u : 0u;
    const float ax = fabsf(x);
    if (!(ax > 0.0f)) return 0u;
    if (ax >= 15.5f) return (uchar) (s | 0x7Fu);
    if (ax < 0.125f) {
        const uint m = (uint) rintf(ax * 128.0f);
        return (uchar) ((m >= 16u) ? (s | 0x10u) : (s | m));
    }
    const uint bits = __float_as_uint(ax);
    const uint lsb = (bits >> 19) & 1u;
    const uint rbits = bits + ((1u << 18) - 1u) + lsb;
    const int eb = (int) ((rbits >> 23) & 0xFFu) - 123; // (e - 127) + 4
    if (eb > 7) return (uchar) (s | 0x7Fu);
    const uint m = (rbits >> 19) & 0xFu;
    return (uchar) (s | ((uint) eb << 4) | m);
}

__device__ __forceinline__ uchar kivi_enc_ufp8(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 62.0f) return 0xFFu;
    if (x < (1.0f / 512.0f)) {
        const uint m = (uint) rintf(x * 8192.0f);
        return (uchar) ((m >= 16u) ? 0x10u : m);
    }
    const uint bits = __float_as_uint(x);
    const uint lsb = (bits >> 19) & 1u;
    const uint rbits = bits + ((1u << 18) - 1u) + lsb;
    const int eb = (int) ((rbits >> 23) & 0xFFu) - 117; // (e - 127) + 10
    if (eb > 15) return 0xFFu;
    const uint m = (rbits >> 19) & 0xFu;
    return (uchar) (((uint) eb << 4) | m);
}

// Self-contained kv8 active-tail helpers (exact match to src/kernels.hip & src/kvrec.rs; works in
// both the fp16 and -DKV8 kernel libraries).
__device__ __forceinline__ float kivi_kv8_scale(uint c) {
    return float(8u + (c & 7u)) * as_type<float>(((c >> 3) + 107u) << 23);
}
__device__ __forceinline__ uint kivi_kv8_code(float mx) {
    if (!(mx > 0.0f)) return 0u;
    const float t = mx / 126.0f;
    int ex = clamp((int) floorf(log2f(t)), -17, 14);
    int m = clamp((int) ceilf(t * exp2f((float) -ex) * 8.0f), 8, 16);
    if (m == 16) { m = 8; ex += 1; }
    uint c = (uint) min(((ex + 17) << 3) | (m - 8), 255);
    if (kivi_kv8_scale(c) * 126.0f < mx && c < 255u) c += 1u;
    return c;
}
__device__ __forceinline__ float kivi_kv8_vscale(const signed char * p) {
    const uint * w = (const uint *) p;
    const uint hi = ((w[0] & 0x01010101u) * 0x08040201u) >> 24;
    const uint lo = ((w[1] & 0x01010101u) * 0x08040201u) >> 24;
    return kivi_kv8_scale(((hi & 15u) << 4) | (lo & 15u));
}
__device__ __forceinline__ float kivi_kv8_quant(float x, float s, uint c, ushort i) {
    const float y = x / s;
    if (i < 8) {
        const float b = float((c >> (7 - i)) & 1u);
        return clamp(2.0f * rintf((y - b) * 0.5f) + b, -127.0f, 127.0f);
    }
    return clamp(rintf(y), -127.0f, 127.0f);
}

// Address helpers for sealed KIVI pages and the appended kv8 active tail region.
__device__ __host__ __forceinline__ uint kivi_head_bytes(uint kivi_bits) {
    return ((kivi_bits & 3u) == 3u) ? KIVI72_HEAD_B : KIVI64_HEAD_B;
}
__device__ __host__ __forceinline__ uint kivi_half_sub_off(uint which, uint kivi_bits) {
    if (which == 0u) return 0u;
    return (kivi_bits & 1u) ? KIVI4_HALF_B : KIVI3_HALF_B;
}
__device__ __host__ __forceinline__ bool kivi_half_is_4b(uint which, uint kivi_bits) {
    return ((kivi_bits >> which) & 1u) != 0u;
}
__device__ __forceinline__ uchar * kivi_half_ptr(uchar * KV, uint n_pages, uint pid, uint slot, uint which, uint g, uint kivi_bits) {
    const uint hb = kivi_head_bytes(kivi_bits);
    const ulong idx = ((ulong) slot * (ulong) n_pages + (ulong) pid) * (ulong) NKV + (ulong) g;
    return KV + idx * (ulong) hb + kivi_half_sub_off(which, kivi_bits);
}
__device__ __forceinline__ const uchar * kivi_half_cptr(const uchar * KV, uint n_pages, uint pid, uint slot, uint which, uint g, uint kivi_bits) {
    const uint hb = kivi_head_bytes(kivi_bits);
    const ulong idx = ((ulong) slot * (ulong) n_pages + (ulong) pid) * (ulong) NKV + (ulong) g;
    return KV + idx * (ulong) hb + kivi_half_sub_off(which, kivi_bits);
}
__device__ __forceinline__ signed char * kivi_tail_row_ptr(uchar * KV, uint n_slots, uint n_pages, uint kivi_bits,
                                                           uint seq, uint slot, uint which, uint g, uint row) {
    const ulong tail_base = (ulong) n_slots * (ulong) n_pages * (ulong) NKV * (ulong) kivi_head_bytes(kivi_bits);
    const ulong off = (((ulong) seq * (ulong) n_slots + (ulong) slot) * (2u * NKV) + (ulong) (which * NKV + g))
                    * (ulong) KIVI_TAIL_HEAD_B + (ulong) row * (ulong) HD;
    return (signed char *) (KV + tail_base + off);
}
__device__ __forceinline__ const signed char * kivi_tail_row_cptr(const uchar * KV, uint n_slots, uint n_pages, uint kivi_bits,
                                                                  uint seq, uint slot, uint which, uint g, uint row) {
    const ulong tail_base = (ulong) n_slots * (ulong) n_pages * (ulong) NKV * (ulong) kivi_head_bytes(kivi_bits);
    const ulong off = (((ulong) seq * (ulong) n_slots + (ulong) slot) * (2u * NKV) + (ulong) (which * NKV + g))
                    * (ulong) KIVI_TAIL_HEAD_B + (ulong) row * (ulong) HD;
    return (const signed char *) (KV + tail_base + off);
}

// ================================================================================================
// 1. Pack one 32x128 head half-block (128 threads = 1 channel/thread, ZERO LDS!)
//    Matches `src/kivi.rs::pack_half_block` bit-for-bit.
__device__ __forceinline__ void kivi_pack_half_tg(const float x[KV_PAGE], bool is_4b, uchar * dst,
                                                  ushort tid, ushort sg, ushort lane) {
    const float lv = is_4b ? 15.0f : 7.0f;
    const float alpha = is_4b ? 0.95f : 0.85f;
    const int ls_iters = is_4b ? 1 : 2;

    float mn = 1e30f, mx = -1e30f, xsum = 0.0f;
    #pragma unroll
    for (int t = 0; t < KV_PAGE; t++) {
        mn = fminf(mn, x[t]);
        mx = fmaxf(mx, x[t]);
        xsum += x[t];
    }
    const float xm = xsum * (1.0f / (float) KV_PAGE);
    const float raw_rng = mx - mn;

    uchar zb, rb;
    if (!(raw_rng > 1e-12f)) {
        zb = kivi_enc_e3m4(xm);
        rb = 0u;
    } else {
        const float mid = 0.5f * (mn + mx);
        const float half = 0.5f * raw_rng * alpha + 1e-12f;
        float z = mid - half;
        float s = (2.0f * half) / lv;
        for (int it = 0; it < ls_iters; it++) {
            const float inv_s = 1.0f / fmaxf(s, 1e-8f);
            float qs[KV_PAGE];
            float qsum = 0.0f;
            #pragma unroll
            for (int t = 0; t < KV_PAGE; t++) {
                const float q = clamp(rintf((x[t] - z) * inv_s), 0.0f, lv);
                qs[t] = q;
                qsum += q;
            }
            const float qm = qsum * (1.0f / (float) KV_PAGE);
            float q2 = 0.0f, qx = 0.0f;
            #pragma unroll
            for (int t = 0; t < KV_PAGE; t++) {
                const float qd = qs[t] - qm;
                q2 += qd * qd;
                qx += qd * (x[t] - xm);
            }
            if (q2 > 1e-8f) {
                const float s_new = fmaxf(qx / q2, 1e-8f);
                z = xm - s_new * qm;
                s = s_new;
            }
        }
        zb = kivi_enc_e3m4(z);
        rb = kivi_enc_ufp8(fmaxf(s * lv, 0.0f));
    }

    dst[tid] = zb;
    dst[HD + tid] = rb;
    const float z_dec = KIVI_E3M4_LUT[zb];
    const float r_dec = KIVI_UFP8_LUT[rb];
    const float inv_s = (r_dec > 0.0f) ? (lv / r_dec) : 0.0f;

    if (is_4b) {
        uint * q4_base = (uint *) (dst + KIVI4_Q4_OFF);
        const uint w_shift = (tid & 7u) * 4u;
        const uint w_idx = tid >> 3;
        #pragma unroll
        for (uint t = 0; t < KV_PAGE; t++) {
            const uint q = (uint) clamp(rintf((x[t] - z_dec) * inv_s), 0.0f, 15.0f);
            uint w = q << w_shift;
            w |= (uint) simd_shuffle_xor((int) w, 1);
            w |= (uint) simd_shuffle_xor((int) w, 2);
            w |= (uint) simd_shuffle_xor((int) w, 4);
            if ((tid & 7u) == 0u) q4_base[t * 16u + w_idx] = w;
        }
    } else {
        uint * lo2_base = (uint *) (dst + KIVI3_LO2_OFF);
        uint * hi1_base = (uint *) (dst + KIVI3_HI1_OFF);
        const uint lo_shift = (tid & 15u) * 2u;
        const uint lo_idx = tid >> 4;
        #pragma unroll
        for (uint t = 0; t < KV_PAGE; t++) {
            const uint q = (uint) clamp(rintf((x[t] - z_dec) * inv_s), 0.0f, 7.0f);
            uint w_lo = (q & 3u) << lo_shift;
            w_lo |= (uint) simd_shuffle_xor((int) w_lo, 1);
            w_lo |= (uint) simd_shuffle_xor((int) w_lo, 2);
            w_lo |= (uint) simd_shuffle_xor((int) w_lo, 4);
            w_lo |= (uint) simd_shuffle_xor((int) w_lo, 8);
            if ((tid & 15u) == 0u) lo2_base[t * 8u + lo_idx] = w_lo;
            const uint hi_mask = (uint) __ballot(q >= 4u);
            if (lane == 0u) hi1_base[t * 4u + sg] = hi_mask;
        }
    }
}

// ================================================================================================
// 2. Pure-integer dequant helpers for decode, verify, shared-batch, and prefill tiles.

// Load 4 decoded floats (dims `lane*4 .. lane*4+3`) of token `off` from a sealed KIVI half-block.
__device__ __forceinline__ v4f kivi_load_v4_half(const uchar * half, bool is_4b, uint off, ushort lane) {
    const uint d0 = lane * 4u;
    const uint zb4 = ((const uint *) half)[lane];
    const uint rb4 = ((const uint *) (half + HD))[lane];
    const v4f z = mk_v4f(KIVI_E3M4_LUT[zb4 & 0xFFu], KIVI_E3M4_LUT[(zb4 >> 8) & 0xFFu],
                         KIVI_E3M4_LUT[(zb4 >> 16) & 0xFFu], KIVI_E3M4_LUT[(zb4 >> 24) & 0xFFu]);
    const float inv_lv = is_4b ? (1.0f / 15.0f) : (1.0f / 7.0f);
    const v4f s = mk_v4f(KIVI_UFP8_LUT[rb4 & 0xFFu], KIVI_UFP8_LUT[(rb4 >> 8) & 0xFFu],
                         KIVI_UFP8_LUT[(rb4 >> 16) & 0xFFu], KIVI_UFP8_LUT[(rb4 >> 24) & 0xFFu]) * inv_lv;
    if (is_4b) {
        const ushort u = ((const ushort *) (half + KIVI4_Q4_OFF + off * 64u))[lane];
        const v4f q = mk_v4f((float) (u & 0xFu), (float) ((u >> 4) & 0xFu),
                             (float) ((u >> 8) & 0xFu), (float) ((u >> 12) & 0xFu));
        return z + q * s;
    } else {
        const uchar lo = (half + KIVI3_LO2_OFF + off * 32u)[lane];
        const uchar hi = ((half + KIVI3_HI1_OFF + off * 16u)[lane >> 1] >> ((lane & 1u) * 4u)) & 0xFu;
        const v4f q = mk_v4f((float) ((lo & 3u) | ((hi & 1u) << 2)),
                             (float) (((lo >> 2) & 3u) | (((hi >> 1) & 1u) << 2)),
                             (float) (((lo >> 4) & 3u) | (((hi >> 2) & 1u) << 2)),
                             (float) (((lo >> 6) & 3u) | (((hi >> 3) & 1u) << 2)));
        return z + q * s;
    }
}

// Pure-integer 32-dim dot of 4-bit K token `off` against pre-scaled `qs_page[h][pp*8..pp*8+7]` (NO LUT!).
__device__ __forceinline__ void kivi_dot_k32_4b(const uchar * half, uint off, ushort pp,
                                                const v4f qs_page[3][HD / 4], float acc[3]) {
    const uint4 w4 = *(const uint4 *) (half + KIVI4_Q4_OFF + off * 64u + pp * 16u);
    const uint ws[4] = {w4.x, w4.y, w4.z, w4.w};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint u = ws[i];
        const v4f k0 = mk_v4f((float) (u & 0xFu), (float) ((u >> 4) & 0xFu),
                              (float) ((u >> 8) & 0xFu), (float) ((u >> 12) & 0xFu));
        const v4f k1 = mk_v4f((float) ((u >> 16) & 0xFu), (float) ((u >> 20) & 0xFu),
                              (float) ((u >> 24) & 0xFu), (float) ((u >> 28) & 0xFu));
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            acc[h] += dot(qs_page[h][pp * 8 + i * 2 + 0], k0) + dot(qs_page[h][pp * 8 + i * 2 + 1], k1);
        }
    }
}

// Pure-integer 32-dim dot of 3-bit bit-planed K token `off` against pre-scaled `qs_page[h]` (NO LUT!).
__device__ __forceinline__ void kivi_dot_k32_3b(const uchar * half, uint off, ushort pp,
                                                const v4f qs_page[3][HD / 4], float acc[3]) {
    const uint2 lo2 = *(const uint2 *) (half + KIVI3_LO2_OFF + off * 32u + pp * 8u);
    const uint hi = *(const uint *) (half + KIVI3_HI1_OFF + off * 16u + pp * 4u);
    const uint los[2] = {lo2.x, lo2.y};
    #pragma unroll
    for (int w = 0; w < 2; w++) {
        const uint lu = los[w];
        const uint hu = hi >> (w * 16);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint l8 = lu >> (j * 8);
            const uint h4 = hu >> (j * 4);
            const v4f k = mk_v4f((float) ((l8 & 3u) | ((h4 & 1u) << 2)),
                                 (float) (((l8 >> 2) & 3u) | (((h4 >> 1) & 1u) << 2)),
                                 (float) (((l8 >> 4) & 3u) | (((h4 >> 2) & 1u) << 2)),
                                 (float) (((l8 >> 6) & 3u) | (((h4 >> 3) & 1u) << 2)));
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                acc[h] += dot(qs_page[h][pp * 8 + w * 4 + j], k);
            }
        }
    }
}

// Pure-integer 4-dim raw V load (`0..15` or `0..7`) for page-amortized V accumulation (NO LUT, NO SCALE!).
__device__ __forceinline__ v4f kivi_load_q4_raw(const uchar * half, uint off, ushort lane) {
    const ushort u = ((const ushort *) (half + KIVI4_Q4_OFF + off * 64u))[lane];
    return mk_v4f((float) (u & 0xFu), (float) ((u >> 4) & 0xFu),
                  (float) ((u >> 8) & 0xFu), (float) ((u >> 12) & 0xFu));
}
__device__ __forceinline__ v4f kivi_load_q3_raw(const uchar * half, uint off, ushort lane) {
    const uchar lo = (half + KIVI3_LO2_OFF + off * 32u)[lane];
    const uchar hi = ((half + KIVI3_HI1_OFF + off * 16u)[lane >> 1] >> ((lane & 1u) * 4u)) & 0xFu;
    return mk_v4f((float) ((lo & 3u) | ((hi & 1u) << 2)),
                  (float) (((lo >> 2) & 3u) | (((hi >> 1) & 1u) << 2)),
                  (float) (((lo >> 4) & 3u) | (((hi >> 2) & 1u) << 2)),
                  (float) (((lo >> 6) & 3u) | (((hi >> 3) & 1u) << 2)));
}

// ================================================================================================
// 3. Seal & Prefill Prep Kernels

struct KiviSealTailArgs {
    uint n_pages, n_slots, seq, pt_wrap;
    uint lp, shift_rem, kivi_bits, pad0;
};

// Seal stream `seq`'s kv8 tail [0..31] into sealed KIVI page `ptab[lp]` across all `n_slots` of the kind.
// If `shift_rem > 0`, shifts rows `[32 .. 32 + shift_rem)` down to `[0 .. shift_rem)` (specdec commit).
// Grid = (n_slots, NKV, 2), block = 128. Slot 3 = KIVI pool, 5 = KiviSealTailArgs, 8 = ptab.
extern "C" __global__ void k_kivi_seal_tail(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                            void * __b5, void * __b6, void * __b7, void * __b8) {
    uchar * KV = (uchar *) __b3;
    const KiviSealTailArgs & a = *(const KiviSealTailArgs *) __b5;
    const uint * pt = (const uint *) __b8;
    const uint slot = blockIdx.x, g = blockIdx.y, which = blockIdx.z;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    if (slot >= a.n_slots) return;
    const uint pid = pt[pg_index(a.lp, a.pt_wrap)];
    if (pid == 0xFFFFFFFFu) return;

    float x[KV_PAGE];
    #pragma unroll
    for (uint t = 0; t < KV_PAGE; t++) {
        const signed char * row = kivi_tail_row_cptr(KV, a.n_slots, a.n_pages, a.kivi_bits, a.seq, slot, which, g, t);
        const float sc = kivi_kv8_vscale(row);
        x[t] = (float) ((int) row[tid]) * sc;
    }
    uchar * dst = kivi_half_ptr(KV, a.n_pages, pid, slot, which, g, a.kivi_bits);
    kivi_pack_half_tg(x, kivi_half_is_4b(which, a.kivi_bits), dst, tid, sg, lane);

    if (a.shift_rem > 0u) {
        threadgroup_barrier(0);
        for (uint r = 0; r < a.shift_rem; r++) {
            const signed char * src_r = kivi_tail_row_cptr(KV, a.n_slots, a.n_pages, a.kivi_bits, a.seq, slot, which, g, KV_PAGE + r);
            signed char * dst_r = kivi_tail_row_ptr(KV, a.n_slots, a.n_pages, a.kivi_bits, a.seq, slot, which, g, r);
            dst_r[tid] = src_r[tid];
        }
    }
}

struct KiviPrepArgs {
    PagedPrepArgs pa;
    uint n_slots, seq, kivi_bits, pad0;
};

// Prefill K/V prep for KIVI slots:
//  - Writes unrotated Q -> A[qp_off] and R -> A[rp_off] (identical to k_kvprep_paged_b!)
//  - If (flags & 1) == 0:
//    - If (flags & 2) != 0 (INK_LOOP_KV reader): writes kv8 rows into arena scratch `__b3` at k_base/v_base.
//    - Else: writes post-conv fp16 K/V into `__b6` (chunk temp: [2][t][NKV][HD] h16), AND writes any
//      token belonging to the chunk's leading partial page (if p0 % 32 != 0) or final page
//      (page == (p0 + t - 1) / 32) into `tail_buf[seq][slot]` as kv8!
// Grid = (t, NKV, 1), block = 128. Slot 1 = PB, 2 = A, 3 = KIVI pool (or arena when flags&2),
// 4 = CS, 5 = KiviPrepArgs, 6 = chunk_tmp (h16), 8 = ptab.
extern "C" __global__ void k_kvprep_kivi_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                           void * __b5, void * __b6, void * __b7, void * __b8) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    uchar * KV = (uchar *) __b3;
    float * CS = (float *) __b4;
    const KiviPrepArgs & ka_w = *(const KiviPrepArgs *) __b5;
    const PagedPrepArgs & pa = ka_w.pa;
    const KvPrepArgs & a = pa.a;
    h16 * TMP = (h16 *) __b6;

    __shared__ float red[4][8];
    const uint t = blockIdx.x, g = blockIdx.y, pos = a.p0 + t;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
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
        const float s5 = simd_max(fabsf(kv[0])), s6 = simd_max(fabsf(kv[1]));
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
        const uint ck = kivi_kv8_code(max(max(red[0][5], red[1][5]), max(red[2][5], red[3][5])) * kf);
        const uint cv = kivi_kv8_code(max(max(red[0][6], red[1][6]), max(red[2][6], red[3][6])) * vf);
        const signed char qk = (signed char) (int) kivi_kv8_quant(k, kivi_kv8_scale(ck), ck, tid);
        const signed char qv = (signed char) (int) kivi_kv8_quant(v, kivi_kv8_scale(cv), cv, tid);
        if ((pa.flags & 2u) != 0u) {
            // INK_LOOP_KV reader pass: write 128-byte kv8 rows into arena scratch (slot 3)
            const uint idx = (uint) ((int) pos - a.kpos0);
            signed char * kb = (signed char *) KV + (ulong) a.k_base * sizeof(kv_t) + (ulong) (g * a.cap + idx) * HD;
            signed char * vb = (signed char *) KV + (ulong) a.v_base * sizeof(kv_t) + (ulong) (g * a.cap + idx) * HD;
            kb[tid] = qk;
            vb[tid] = qv;
        } else {
            // Write exact fp16 post-conv K/V to chunk temp for lossless page sealing
            const ulong tmp_stride = (ulong) a.T * (ulong) (NKV * HD);
            TMP[(ulong) t * (NKV * HD) + (ulong) g * HD + tid] = h16(k);
            TMP[tmp_stride + (ulong) t * (NKV * HD) + (ulong) g * HD + tid] = h16(v);
            // Also populate tail_buf for the chunk's final page (needed for partial tail OR --loop-cd on last tok).
            // Defer to `k_kivi_tmp_to_tail` after sealing when a mid-page start (`p0 % 32 != 0`) crosses into a
            // later page so we never overwrite `tail_buf[0..p0%32]` before `k_kivi_seal_prefill` reads it.
            const uint first_pg = a.p0 / KV_PAGE;
            const uint last_pg = (a.p0 + a.T - 1u) / KV_PAGE;
            const bool defer_tail = ((a.p0 & 31u) != 0u) && (last_pg > first_pg);
            const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
            if (page == last_pg && !defer_tail) {
                kivi_tail_row_ptr(KV, ka_w.n_slots, pa.n_pages, ka_w.kivi_bits, ka_w.seq, pa.slot, 0u, g, off)[tid] = qk;
                kivi_tail_row_ptr(KV, ka_w.n_slots, pa.n_pages, ka_w.kivi_bits, ka_w.seq, pa.slot, 1u, g, off)[tid] = qv;
            }
        }
    }
}

struct KiviSealPrefillArgs {
    uint p0, t, pg0, n_seal;
    uint n_pages, n_slots, slot, seq;
    uint pt_wrap, kivi_bits, pad0, pad1;
};

// Seal `n_seal` completed 32-token pages `[pg0 .. pg0 + n_seal)` of a prefill chunk `[p0 .. p0 + t)`.
// Rows with `pos >= p0` read directly from fp16 chunk temp `__b6`; rows `< p0` (when `p0 % 32 != 0`
// continues a prior partial page) read from `tail_buf[seq][slot]` (kv8).
// Grid = (n_seal, NKV, 2), block = 128. Slot 3 = KIVI pool, 5 = KiviSealPrefillArgs, 6 = chunk_tmp, 8 = ptab.
extern "C" __global__ void k_kivi_seal_prefill(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                               void * __b5, void * __b6, void * __b7, void * __b8) {
    uchar * KV = (uchar *) __b3;
    const KiviSealPrefillArgs & a = *(const KiviSealPrefillArgs *) __b5;
    const h16 * TMP = (const h16 *) __b6;
    const uint * pt = (const uint *) __b8;
    const uint pg = a.pg0 + blockIdx.x, g = blockIdx.y, which = blockIdx.z;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    if (blockIdx.x >= a.n_seal) return;
    const uint pid = pt[pg_index(pg, a.pt_wrap)];
    if (pid == 0xFFFFFFFFu) return;

    const ulong tmp_base = (ulong) which * (ulong) a.t * (ulong) (NKV * HD);
    float x[KV_PAGE];
    #pragma unroll
    for (uint off = 0; off < KV_PAGE; off++) {
        const uint pos = pg * KV_PAGE + off;
        if (pos >= a.p0) {
            const uint lt = pos - a.p0;
            x[off] = (float) TMP[tmp_base + (ulong) lt * (NKV * HD) + (ulong) g * HD + tid];
        } else if (pos < a.pad0) {
            // Unpopulated leading rows below `swa_min_kpos` during bounded replay: mirror `p0` so
            // channel min/max range is not distorted by stale/zero tail bytes.
            x[off] = (float) TMP[tmp_base + (ulong) g * HD + tid];
        } else {
            const signed char * row = kivi_tail_row_cptr(KV, a.n_slots, a.n_pages, a.kivi_bits, a.seq, a.slot, which, g, off);
            x[off] = (float) ((int) row[tid]) * kivi_kv8_vscale(row);
        }
    }
    uchar * dst = kivi_half_ptr(KV, a.n_pages, pid, a.slot, which, g, a.kivi_bits);
    kivi_pack_half_tg(x, kivi_half_is_4b(which, a.kivi_bits), dst, tid, sg, lane);
}

// Packed multi-sequence KIVI prefill prep + page seal.
struct PackedKiviPrepArgs {
    PackedKvPrepArgs pa;
    uint n_slots, total_t, kivi_bits, seg_len_off;
};

// Grid = (T, NKV, 1), block = 128. Slot 1 = PB, 2 = A, 3 = KIVI pool, 4 = CS, 5 = PackedKiviPrepArgs,
// 6 = chunk_tmp (h16 [2][total_t][NKV][HD]), 8 = ptab, 9 = META.
extern "C" __global__ void k_packed_kvprep_kivi_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
    void * __b5, void * __b6, void * __b7, void * __b8, void * __b9)
{
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    uchar * KV = (uchar *) __b3;
    float * CS = (float *) __b4;
    const PackedKiviPrepArgs & pk = *(const PackedKiviPrepArgs *) __b5;
    const PackedKvPrepArgs & pa = pk.pa;
    const KvPrepArgs & a = pa.a;
    h16 * TMP = (h16 *) __b6;
    const uint * META = (const uint *) __b9;

    __shared__ float red[4][8];
    const uint t = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;

    const uint s = META[pa.tok_seg_off + t];
    const uint seq = META[pa.seg_seq_off + s];
    const uint st0 = META[pa.seg_t0_off + s];
    const uint sp0_raw = META[pa.seg_p0_off + s];
    const bool skip_full = (sp0_raw & 0x80000000u) != 0u;
    const uint sp0 = sp0_raw & 0x7fffffffu;
    const uint slen = META[pk.seg_len_off + s];
    const int lt = (int) (t - st0);
    const uint pos = sp0 + (t - st0);
    const uint cs_base = seq * pa.cs_stride + a.cs_off;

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
        const float * hh = CS + cs_base + (which * NKV * HD + c) * 3;
        const float * w = (const float *) (PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4;
        float x[4];
        for (int j = 0; j < 4; j++) {
            const int ltt = lt - 3 + j;
            x[j] = ltt >= 0 ? A[xo + (uint) ((int) t - 3 + j) * (NKV * HD) + c] : hh[3 + ltt];
        }
        float acc = w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3];
        const int dyn = which == 0 ? a.kdyn_off : a.vdyn_off;
        if (dyn >= 0) {
            const float * tp = A + dyn + t * 32 + g * 4;
            acc += tp[0] * x[3] + tp[1] * x[2] + tp[2] * x[1] + tp[3] * x[0];
        }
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
        const float s5 = simd_max(fabsf(kv[0])), s6 = simd_max(fabsf(kv[1]));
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
    if (a.is_full && skip_full) return;

    const float kf = clamp(QK_CLIP / (sqrt(tot[3]) + 1e-6f), 0.0f, 1.0f), vf = rsqrt(tot[4] / HD + 1e-6f);
    const float k = kv[0] * kf, v = kv[1] * vf;
    if ((pa.pad0 & 1u) != 0u) {
        // INK_LOOP_KV reader pass in packed prefill: write 128-byte kv8 rows into arena scratch (A)
        const uint ck = kivi_kv8_code(max(max(red[0][5], red[1][5]), max(red[2][5], red[3][5])) * kf);
        const uint cv = kivi_kv8_code(max(max(red[0][6], red[1][6]), max(red[2][6], red[3][6])) * vf);
        signed char * kb = ((signed char *) A) + (ulong) a.k_base * sizeof(kv_t) + (ulong) (g * pk.total_t + t) * HD;
        signed char * vb = ((signed char *) A) + (ulong) a.v_base * sizeof(kv_t) + (ulong) (g * pk.total_t + t) * HD;
        kb[tid] = (signed char) (int) kivi_kv8_quant(k, kivi_kv8_scale(ck), ck, tid);
        vb[tid] = (signed char) (int) kivi_kv8_quant(v, kivi_kv8_scale(cv), cv, tid);
        return;
    }
    const ulong tmp_stride = (ulong) pk.total_t * (ulong) (NKV * HD);
    TMP[(ulong) t * (NKV * HD) + (ulong) g * HD + tid] = h16(k);
    TMP[tmp_stride + (ulong) t * (NKV * HD) + (ulong) g * HD + tid] = h16(v);

    // Populate segment's tail_buf for its final page (partial tail or --loop-cd); defer if mid-page start crosses pages.
    // In wide speculative verify mode (`(pa.pad0 & 2u) != 0u`, `slen <= 8`), write EVERY token directly into
    // `tail_buf[seq][slot][pos - (sp0 & ~31u)]` (< 40 rows) so rejected tokens never seal a page before commit!
    if ((pa.pad0 & 2u) != 0u) {
        const uint trow = pos - (sp0 & ~31u);
        const uint ck = kivi_kv8_code(max(max(red[0][5], red[1][5]), max(red[2][5], red[3][5])) * kf);
        const uint cv = kivi_kv8_code(max(max(red[0][6], red[1][6]), max(red[2][6], red[3][6])) * vf);
        kivi_tail_row_ptr(KV, pk.n_slots, pa.n_pages, pk.kivi_bits, seq, pa.slot, 0u, g, trow)[tid] = (signed char) (int) kivi_kv8_quant(k, kivi_kv8_scale(ck), ck, tid);
        kivi_tail_row_ptr(KV, pk.n_slots, pa.n_pages, pk.kivi_bits, seq, pa.slot, 1u, g, trow)[tid] = (signed char) (int) kivi_kv8_quant(v, kivi_kv8_scale(cv), cv, tid);
        return;
    }
    const uint first_pg = sp0 / KV_PAGE;
    const uint last_pg = (sp0 + slen - 1u) / KV_PAGE;
    const bool defer_tail = ((sp0 & 31u) != 0u) && (last_pg > first_pg);
    const uint page = pos / KV_PAGE, off = pos % KV_PAGE;
    if (page == last_pg && !defer_tail) {
        const uint ck = kivi_kv8_code(max(max(red[0][5], red[1][5]), max(red[2][5], red[3][5])) * kf);
        const uint cv = kivi_kv8_code(max(max(red[0][6], red[1][6]), max(red[2][6], red[3][6])) * vf);
        kivi_tail_row_ptr(KV, pk.n_slots, pa.n_pages, pk.kivi_bits, seq, pa.slot, 0u, g, off)[tid] = (signed char) (int) kivi_kv8_quant(k, kivi_kv8_scale(ck), ck, tid);
        kivi_tail_row_ptr(KV, pk.n_slots, pa.n_pages, pk.kivi_bits, seq, pa.slot, 1u, g, off)[tid] = (signed char) (int) kivi_kv8_quant(v, kivi_kv8_scale(cv), cv, tid);
    }
}

// Descriptor per completed page in a packed prefill batch: 4 uint32s in META[desc_off + i*4]:
//   [0] = seq, [1] = pid (physical page id), [2] = pg_pos0 (pg * 32), [3] = packed (seg_p0 << 16 | seg_t0) --
//   actually pass a clean 4-uint descriptor: { seq, pid, pg_pos0, seg_t0 } plus seg_p0 in a 5th word?
//   Better: 4-uint descriptor { seq, pid, t0_in_tmp, valid_from_off } where:
//     - rows `off < valid_from_off` read from `tail_buf[seq][slot][off]` (kv8, continuing prior partial page)
//     - rows `off >= valid_from_off` read from `TMP[t0_in_tmp + (off - valid_from_off)]` (fp16)!
struct KiviSealPackedArgs {
    uint n_desc, desc_off, total_t, n_pages;
    uint n_slots, slot, kivi_bits, pad0;
};

// Grid = (n_desc, NKV, 2), block = 128. Slot 3 = KIVI pool, 5 = KiviSealPackedArgs, 6 = chunk_tmp, 9 = META.
extern "C" __global__ void k_kivi_seal_packed(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                              void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    uchar * KV = (uchar *) __b3;
    const KiviSealPackedArgs & a = *(const KiviSealPackedArgs *) __b5;
    const h16 * TMP = (const h16 *) __b6;
    const uint * META = (const uint *) __b9;
    const uint i = blockIdx.x, g = blockIdx.y, which = blockIdx.z;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    if (i >= a.n_desc) return;
    const uint * d = META + a.desc_off + i * 4u;
    const uint seq = d[0], pid = d[1], t0_tmp = d[2], valid_off = d[3];
    if (pid == 0xFFFFFFFFu) return;

    const ulong tmp_base = (ulong) which * (ulong) a.total_t * (ulong) (NKV * HD);
    float x[KV_PAGE];
    #pragma unroll
    for (uint off = 0; off < KV_PAGE; off++) {
        if (off >= valid_off) {
            const uint lt = t0_tmp + (off - valid_off);
            x[off] = (float) TMP[tmp_base + (ulong) lt * (NKV * HD) + (ulong) g * HD + tid];
        } else {
            const signed char * row = kivi_tail_row_cptr(KV, a.n_slots, a.n_pages, a.kivi_bits, seq, a.slot, which, g, off);
            x[off] = (float) ((int) row[tid]) * kivi_kv8_vscale(row);
        }
    }
    uchar * dst = kivi_half_ptr(KV, a.n_pages, pid, a.slot, which, g, a.kivi_bits);
    kivi_pack_half_tg(x, kivi_half_is_4b(which, a.kivi_bits), dst, tid, sg, lane);
}

struct KiviTmpToTailArgs {
    uint t0_tmp, n_rows, total_t, n_pages;
    uint n_slots, slot, seq, kivi_bits;
};

// Deferred copy of final page's `[0..n_rows)` from fp16 `TMP[t0_tmp..]` -> kv8 `tail_buf[seq][slot]`.
// Runs after `k_kivi_seal_prefill` / `k_kivi_seal_packed` only when a mid-page start crossed into a new page.
// Grid = (n_rows, NKV, 2), block = 128. Slot 3 = KIVI pool, 5 = KiviTmpToTailArgs, 6 = chunk_tmp.
extern "C" __global__ void k_kivi_tmp_to_tail(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                              void * __b5, void * __b6) {
    uchar * KV = (uchar *) __b3;
    const KiviTmpToTailArgs & a = *(const KiviTmpToTailArgs *) __b5;
    const h16 * TMP = (const h16 *) __b6;
    const uint r = blockIdx.x, g = blockIdx.y, which = blockIdx.z;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    if (r >= a.n_rows) return;
    const ulong tmp_base = (ulong) which * (ulong) a.total_t * (ulong) (NKV * HD);
    const float val = (float) TMP[tmp_base + (ulong) (a.t0_tmp + r) * (NKV * HD) + (ulong) g * HD + tid];
    __shared__ float r4[4];
    const float am = simd_max(fabsf(val));
    if (lane == 0) r4[sg] = am;
    threadgroup_barrier(0);
    const uint code = kivi_kv8_code(fmaxf(fmaxf(r4[0], r4[1]), fmaxf(r4[2], r4[3])));
    const float sc = kivi_kv8_scale(code);
    kivi_tail_row_ptr(KV, a.n_slots, a.n_pages, a.kivi_bits, a.seq, a.slot, which, g, r)[tid] =
        (signed char) (int) kivi_kv8_quant(val, sc, code, tid);
}

// ================================================================================================
// 4. Prefill Attention over KIVI pages (`Rows<ROWS_KIVI>`): plugs directly into `k_attn_b_tile_body`
//    with QT=8 and QT=16 (`v_dot2_f32_f16`), ZERO WHT-128 on Q, K, V, or O!

__device__ __forceinline__ int4 kivi_fetch_unit8_half(const uchar * half, bool is_4b, uint off, uint du) {
    const uint zb0 = ((const uint *) half)[du * 2u + 0u];
    const uint zb1 = ((const uint *) half)[du * 2u + 1u];
    const uint rb0 = ((const uint *) (half + HD))[du * 2u + 0u];
    const uint rb1 = ((const uint *) (half + HD))[du * 2u + 1u];
    const float inv_lv = is_4b ? (1.0f / 15.0f) : (1.0f / 7.0f);
    const v4f z0 = mk_v4f(KIVI_E3M4_LUT[zb0 & 0xFFu], KIVI_E3M4_LUT[(zb0 >> 8) & 0xFFu],
                          KIVI_E3M4_LUT[(zb0 >> 16) & 0xFFu], KIVI_E3M4_LUT[(zb0 >> 24) & 0xFFu]);
    const v4f z1 = mk_v4f(KIVI_E3M4_LUT[zb1 & 0xFFu], KIVI_E3M4_LUT[(zb1 >> 8) & 0xFFu],
                          KIVI_E3M4_LUT[(zb1 >> 16) & 0xFFu], KIVI_E3M4_LUT[(zb1 >> 24) & 0xFFu]);
    const v4f s0 = mk_v4f(KIVI_UFP8_LUT[rb0 & 0xFFu], KIVI_UFP8_LUT[(rb0 >> 8) & 0xFFu],
                          KIVI_UFP8_LUT[(rb0 >> 16) & 0xFFu], KIVI_UFP8_LUT[(rb0 >> 24) & 0xFFu]) * inv_lv;
    const v4f s1 = mk_v4f(KIVI_UFP8_LUT[rb1 & 0xFFu], KIVI_UFP8_LUT[(rb1 >> 8) & 0xFFu],
                          KIVI_UFP8_LUT[(rb1 >> 16) & 0xFFu], KIVI_UFP8_LUT[(rb1 >> 24) & 0xFFu]) * inv_lv;
    int4 out;
    if (is_4b) {
        const uint q4 = ((const uint *) (half + KIVI4_Q4_OFF + off * 64u))[du];
        const v4f q0 = mk_v4f((float) (q4 & 0xFu), (float) ((q4 >> 4) & 0xFu),
                              (float) ((q4 >> 8) & 0xFu), (float) ((q4 >> 12) & 0xFu));
        const v4f q1 = mk_v4f((float) ((q4 >> 16) & 0xFu), (float) ((q4 >> 20) & 0xFu),
                              (float) ((q4 >> 24) & 0xFu), (float) ((q4 >> 28) & 0xFu));
        ((v4h *) &out)[0] = mk_v4h(z0 + q0 * s0);
        ((v4h *) &out)[1] = mk_v4h(z1 + q1 * s1);
    } else {
        const ushort lo = ((const ushort *) (half + KIVI3_LO2_OFF + off * 32u))[du];
        const uchar hi = (half + KIVI3_HI1_OFF + off * 16u)[du];
        const v4f q0 = mk_v4f((float) ((lo & 3u) | ((hi & 1u) << 2)),
                              (float) (((lo >> 2) & 3u) | (((hi >> 1) & 1u) << 2)),
                              (float) (((lo >> 4) & 3u) | (((hi >> 2) & 1u) << 2)),
                              (float) (((lo >> 6) & 3u) | (((hi >> 3) & 1u) << 2)));
        const v4f q1 = mk_v4f((float) (((lo >> 8) & 3u) | (((hi >> 4) & 1u) << 2)),
                              (float) (((lo >> 10) & 3u) | (((hi >> 5) & 1u) << 2)),
                              (float) (((lo >> 12) & 3u) | (((hi >> 6) & 1u) << 2)),
                              (float) (((lo >> 14) & 3u) | (((hi >> 7) & 1u) << 2)));
        ((v4h *) &out)[0] = mk_v4h(z0 + q0 * s0);
        ((v4h *) &out)[1] = mk_v4h(z1 + q1 * s1);
    }
    return out;
}

__device__ __forceinline__ int4 kivi_fetch_unit8_kv8(const signed char * row, uint du) {
    const float sc = kivi_kv8_vscale(row);
    const uint w0 = *(const uint *) (row + du * 8u);
    const uint w1 = *(const uint *) (row + du * 8u + 4u);
    int4 out;
    ((v4h *) &out)[0] = mk_v4h(mk_v4f(mk_v4c(*(const p_c4 *) &w0)) * sc);
    ((v4h *) &out)[1] = mk_v4h(mk_v4f(mk_v4c(*(const p_c4 *) &w1)) * sc);
    return out;
}

template <> struct Rows<ROWS_KIVI> {
    template <int QT, int TH, bool LISTED>
    static __device__ __forceinline__ void fetch(KvUnit & u, kv_t * KV, const AttnBArgs & a, const float * A, const PagedBRow * pb, uint g, uint key, uint du) {
        const uchar * KVB = (const uchar *) KV;
        const uint page = LISTED ? pb->sel[pb->sel_off + (key >> 5)] : (key >> 5), off = key & 31u;
        const uint pos = (page << 5) | off;
        // INK_LOOP_KV reader pass: chunk's own kv8 rows live in the activation arena scratch
        if (a.cap2 != 0u && pos >= a.p0_2) {
            const uint lp = pos - a.p0_2;
            const signed char * kr = ((const signed char *) A) + (ulong) a.k2 * sizeof(kv_t) + (ulong) (g * a.cap2 + lp) * HD;
            const signed char * vr = ((const signed char *) A) + (ulong) a.v2 * sizeof(kv_t) + (ulong) (g * a.cap2 + lp) * HD;
            u.k = kivi_fetch_unit8_kv8(kr, du);
            u.v = kivi_fetch_unit8_kv8(vr, du);
            return;
        }
        if (pos >= pb->tail_pos0) {
            const uint trow = pos - pb->tail_pos0;
            if (trow < KIVI_TAIL_ROWS) {
                const signed char * kr = kivi_tail_row_cptr(KVB, pb->n_slots, pb->n_pages, pb->kivi_bits, pb->seq, pb->slot, 0u, g, trow);
                const signed char * vr = kivi_tail_row_cptr(KVB, pb->n_slots, pb->n_pages, pb->kivi_bits, pb->seq, pb->slot, 1u, g, trow);
                u.k = kivi_fetch_unit8_kv8(kr, du);
                u.v = kivi_fetch_unit8_kv8(vr, du);
            } else {
                u.k = {};
                u.v = {};
            }
            return;
        }
        const uint pid = pb->pt[pg_index(page, pb->wrap)];
        const uchar * rbuf;
        uint rnp, rpid;
        hot_resolve((ulong) pb->hot_desc, pb->slot, pid, KVB, pb->n_pages, rbuf, rnp, rpid);
        const uchar * kh = kivi_half_cptr(rbuf, rnp, rpid, pb->slot, 0u, g, pb->kivi_bits);
        const uchar * vh = kivi_half_cptr(rbuf, rnp, rpid, pb->slot, 1u, g, pb->kivi_bits);
        u.k = kivi_fetch_unit8_half(kh, kivi_half_is_4b(0u, pb->kivi_bits), off, du);
        u.v = kivi_fetch_unit8_half(vh, kivi_half_is_4b(1u, pb->kivi_bits), off, du);
    }
    template <int QT> static __device__ __forceinline__ void store(AttnStageT<QT> & S, const KvUnit & u, uint j, uint du) {
        S.ks[du * AT_NK + (j ^ (du & 7))] = u.k;
        S.vs[j * AT_NU + du] = u.v;
    }
    template <int QT, int TH> static __device__ __forceinline__ void finish(AttnStageT<QT> & S, float * A, const AttnBArgs & a, uint g, uint t0, uint nq,
                                                                           const PagedBRow * pb, ushort tid, const float (&o)[3][8], const float * m, const float * l) {
        at_finish_gated<QT, TH>(S, A, a, g, t0, nq, pb, tid, o, m, l);
    }
};

struct KiviBAttnArgs {
    PagedBAttnArgs pa;
    uint n_slots, seq, tail_pos0, kivi_bits;
};

template <int QT, int TH>
__device__ __forceinline__ void k_attn_b_kivi_launch(void * __b1, void * __b2, void * __b3, void * __b5, void * __b7, void * __b8) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    const KiviBAttnArgs & ka = *(const KiviBAttnArgs *) __b5;
    const PagedBAttnArgs & pa = ka.pa;
    PagedBRow pb;
    pb.pt = (const uint *) __b8; pb.sel = (const uint *) __b7;
    pb.n_pages = pa.n_pages; pb.slot = pa.slot; pb.wrap = pa.pt_wrap;
    pb.sel_off = sel_resolve_group(pa.sel_off, pa.nkeys, blockIdx.y); pb.nkeys = pa.nkeys;
    pb.n_slots = ka.n_slots; pb.seq = ka.seq; pb.tail_pos0 = ka.tail_pos0; pb.kivi_bits = ka.kivi_bits;
    pb.hot_desc = (const void *) ((ulong) pa.pad[0] | ((ulong) pa.pad[1] << 32));
    k_attn_b_tile_body<QT, TH, ROWS_KIVI>(PB, A, (kv_t *) __b3, pa.a, mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, &pb, pa.min_kpos);
}

extern "C" __global__ void k_attn_b_kivi(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8) {
    k_attn_b_kivi_launch<AQT, 128>(__b1, __b2, __b3, __b5, __b7, __b8);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_attn_b_kivi_16(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5, void * __b6, void * __b7, void * __b8) {
    k_attn_b_kivi_launch<16, 256>(__b1, __b2, __b3, __b5, __b7, __b8);
}

struct PackedKiviBAttnArgs {
    PackedBAttnArgs pa;
    uint n_slots, kivi_bits, tail_pos0_off, pad0;
};

template <int QT, int TH>
__device__ __forceinline__ void k_attn_b_kivi_packed_launch(void * __b1, void * __b2, void * __b3, void * __b5, void * __b7, void * __b8, void * __b9) {
    const uchar * PB = (const uchar *) __b1;
    float * A = (float *) __b2;
    const PackedKiviBAttnArgs & pk = *(const PackedKiviBAttnArgs *) __b5;
    const PackedBAttnArgs & pa = pk.pa;
    const uint * ptab = (const uint *) __b8;
    const uint * META = (const uint *) __b9;
    const uint * qt = META + pa.qtiles_off + blockIdx.x * 4u;
    const uint seq = qt[0], t0 = qt[1], pfirst = qt[2], nq = qt[3];
    const uint min_kpos = (pa.a.window > 0 && pa.pad0 != 0) ? META[pa.pad0 + blockIdx.x] : 0u;
    PagedBRow pb;
    pb.pt = ptab + pa.pt_base + seq * pa.pt_stride;
    pb.sel = (const uint *) __b7;
    pb.n_pages = pa.n_pages; pb.slot = pa.slot; pb.wrap = pa.pt_wrap;
    pb.nkeys = pa.sel_off0 ? META[pa.nkeys0 + blockIdx.x] : 0u;
    pb.sel_off = pa.sel_off0 ? sel_resolve_group(META[pa.sel_off0 + blockIdx.x], pb.nkeys, blockIdx.y) : 0u;
    pb.n_slots = pk.n_slots; pb.seq = seq; pb.tail_pos0 = META[pk.tail_pos0_off + blockIdx.x]; pb.kivi_bits = pk.kivi_bits;
    pb.hot_desc = (const void *) ((ulong) pa.pad[0] | ((ulong) pa.pad[1] << 32));
    AttnBArgs al = pa.a;
    if (al.cap2 != 0u) {
        const uint st0 = META[pk.pad0 + blockIdx.x * 2u + 0u];
        const uint sp0 = META[pk.pad0 + blockIdx.x * 2u + 1u];
        al.k2 = pa.a.k2 + st0 * (HD / sizeof(kv_t));
        al.v2 = pa.a.v2 + st0 * (HD / sizeof(kv_t));
        al.p0_2 = sp0;
    }
    k_attn_b_tile_dispatch<QT, TH, ROWS_KIVI>(PB, A, (kv_t *) __b3, al, blockIdx.y, t0, nq, pfirst, (ushort) threadIdx.x, &pb, min_kpos);
}

extern "C" __global__ void k_attn_b_kivi_packed(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                                void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    k_attn_b_kivi_packed_launch<AQT, 128>(__b1, __b2, __b3, __b5, __b7, __b8, __b9);
}
extern "C" __global__ void __launch_bounds__(256, 1) k_attn_b_kivi_packed16(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                                                           void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    k_attn_b_kivi_packed_launch<16, 256>(__b1, __b2, __b3, __b5, __b7, __b8, __b9);
}

// ================================================================================================
// 5. Page-Aligned Decode Attention (`k_attn_paged_kivi_core<LISTED, HAS_LOCAL>`):
//    - Processes one exact 32-token page per outer iteration (4 wave32s x 8 tokens/wave).
//    - Sealed pages (`page_p0 < tail_pos0`): decodes K FP8 header ONCE per page into `qs_page[3][128]`
//      + `kbias[3]`, runs pure-integer 3b/4b dot + unscaled integer V accumulation, then applies
//      V FP8 `(z, s)` ONCE per page. ZERO WHT-128, ZERO LUT gathers, ZERO per-token scales!
//    - Active tail page (`page_p0 >= tail_pos0`): reads kv8 from `tail_buf[seq][slot]`, and split
//      owning `a.pos` writes the new token `a.pos` directly into `tail_buf[seq][slot][a.pos % 32]`.

struct KiviAttnArgs {
    PagedAttnArgs pa;
    uint n_slots, seq, tail_pos0, kivi_bits;
};
struct KiviSparseAttnArgs {
    SparseAttnArgs sa;
    uint n_slots, seq, tail_pos0, kivi_bits;
};
struct KiviAttnBArgs {
    PagedAttnBArgs ba;
    uint n_slots, kivi_bits, pad0, pad1;
};

template <bool LISTED, bool HAS_LOCAL = false>
__device__ __forceinline__ void k_attn_paged_kivi_core(
    const uchar * PB, float * A, uchar * KV, const uint * ptab, const uint * sel_pages,
    const uchar * LOCAL, float * CS, PagedAttnArgs & pa, uint sel_off,
    uint n_slots, uint seq, uint tail_pos0, uint kivi_bits,
    atomic_uint * CTR, v2u tgp, ushort tid, ushort sg, ushort lane)
{
    AttnArgs & a = pa.a;
    __shared__ v4f qs4[3][HD / 4];      // original unrotated Q (kept in LDS for tail & page rescaling)
    __shared__ v4f qs_page[3][HD / 4];  // per-page pre-scaled Q * s_k (128 floats x 3 heads = 1.5 KiB)
    __shared__ float rs[3][NREL];
    __shared__ float kc[HD], vc[HD];
    __shared__ float red[4][8];
    __shared__ float kbias[3], sink_s[3];
    const uint sp = tgp.x, g = tgp.y;
    if (LISTED) sel_off = sel_resolve_group(sel_off, a.nkeys, g);
    const SteinTok * stein_tok = LISTED ? pa_stein_tok(pa, g) : nullptr;
    const uint j0 = sp * a.kps, j1 = min(a.nkeys, j0 + a.kps);
    const bool owns = (j1 == a.nkeys) && a.noown == 0;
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
            hh[0] = h1; hh[1] = h2; hh[2] = x;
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
        const float s5 = simd_max(fabsf(kx)), s6 = simd_max(fabsf(vx));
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
        const uint ck = kivi_kv8_code(max(max(red[0][5], red[1][5]), max(red[2][5], red[3][5])) * kf);
        const uint cv = kivi_kv8_code(max(max(red[0][6], red[1][6]), max(red[2][6], red[3][6])) * vf);
        const float sk = kivi_kv8_scale(ck), sv = kivi_kv8_scale(cv);
        const float qk = kivi_kv8_quant(k, sk, ck, tid), qv = kivi_kv8_quant(v, sv, cv, tid);
        kc[tid] = qk * sk;
        vc[tid] = qv * sv;
        if (a.pos >= tail_pos0) {
            const uint trow = a.pos - tail_pos0;
            kivi_tail_row_ptr(KV, n_slots, pa.n_pages, kivi_bits, seq, pa.slot, 0u, g, trow)[tid] = (signed char) (int) qk;
            kivi_tail_row_ptr(KV, n_slots, pa.n_pages, kivi_bits, seq, pa.slot, 1u, g, trow)[tid] = (signed char) (int) qv;
        }
    }
    if (tid < 3u) sink_s[tid] = A[a.sink_off + g * 3u + tid];
    threadgroup_barrier(0);

    const float * relb = (const float *) (PB + a.relbias_w);
    const ushort kk = lane / 4, pp = lane % 4;
    const bool k_is_4b = kivi_half_is_4b(0u, kivi_bits);
    const bool v_is_4b = kivi_half_is_4b(1u, kivi_bits);
    const float inv_klv = k_is_4b ? (1.0f / 15.0f) : (1.0f / 7.0f);
    const float inv_vlv = v_is_4b ? (1.0f / 15.0f) : (1.0f / 7.0f);
    const uint base_p = LISTED ? 0u : (a.first_pos & ~31u);

    float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0, 0, 0};
    v4f o[3] = {mk_v4f(0, 0, 0, 0), mk_v4f(0, 0, 0, 0), mk_v4f(0, 0, 0, 0)};

    // Outer loop: EXACTLY one 32-token page per iteration (warp-uniform sealed vs tail decision!).
    for (uint jb = j0; jb < j1; jb += KV_PAGE) {
        const uint page = LISTED ? sel_pages[sel_off + (jb >> 5)] : ((base_p + jb) >> 5);
        const uint page_p0 = page << 5;
        const uint off = sg * 8u + kk;
        const uint p = page_p0 + off;
        const bool valid = (jb + off < j1) && (p <= a.pos) && (p >= a.first_pos);

        if (page_p0 < tail_pos0) {
            // ---- FAST PATH: sealed PF-KIVI64 / LS-KIVI72 page (ZERO LUT, ZERO per-token scale!) ----
            const uint pid = ptab[pg_index(page, pa.pt_wrap)];
            const uchar * rbuf;
            uint rnp, rpid;
            hot_resolve(pa_hot_desc(pa), pa.slot, pid, KV, pa.n_pages, rbuf, rnp, rpid);
            const uchar * kh = kivi_half_cptr(rbuf, rnp, rpid, pa.slot, 0u, g, kivi_bits);
            const uchar * vh = kivi_half_cptr(rbuf, rnp, rpid, pa.slot, 1u, g, kivi_bits);

            // Step 1 (once per 32-token page): load K FP8 header -> pre-scaled Q*s_k & kbias[3]
            const float kz = KIVI_E3M4_LUT[kh[tid]];
            const float ks = KIVI_UFP8_LUT[kh[HD + tid]] * inv_klv;
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                const float qh = ((const float *) qs4[h])[tid];
                ((float *) qs_page[h])[tid] = qh * ks;
                const float bz = simd_sum(qh * kz);
                if (lane == 0u) red[sg][h] = bz;
            }
            threadgroup_barrier(0);
            if (tid < 3u) kbias[tid] = (red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid]) * 0.25f;
            threadgroup_barrier(0);

            // Step 2: 32-token pure-integer K dot + rel_bias + online softmax
            const bool has_self_in_sealed = owns && (a.pos >= page_p0) && (a.pos < page_p0 + KV_PAGE);
            float acc[3] = {0.0f, 0.0f, 0.0f};
            if (valid) {
                if (has_self_in_sealed && p == a.pos) {
                    for (int c = 0; c < 8; c++) {
                        const v4f kf = *(const v4f *) (&kc[pp * 32 + c * 4]);
                        #pragma unroll
                        for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
                    }
                } else {
                    if (k_is_4b) kivi_dot_k32_4b(kh, off, pp, qs_page, acc);
                    else         kivi_dot_k32_3b(kh, off, pp, qs_page, acc);
                    #pragma unroll
                    for (int h = 0; h < 3; h++) acc[h] += kbias[h];
                }
                const uint d = a.pos - p;
                if (d < EXT) {
                    const v4f bb = *(const v4f *) (relb + d * NREL + pp * 4);
                    #pragma unroll
                    for (int h = 0; h < 3; h++) acc[h] += dot(*(const v4f *) (&rs[h][pp * 4]), bb);
                }
                if (a.lastbias != 0.0f && p == a.pos) for (int h = 0; h < 3; h++) acc[h] += a.lastbias * 0.25f;
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                float t = acc[h];
                t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2);
                t = valid ? t - sink_s[h] : -INFINITY;
                const float mx = max(m[h], simd_max(t));
                if (mx == -INFINITY) {
                    pr[h] = 0.0f;
                } else {
                    const float sc_h = (m[h] == -INFINITY) ? 0.0f : exp(m[h] - mx);
                    pr[h] = valid ? exp(t - mx) : 0.0f;
                    l[h] = l[h] * sc_h + simd_sum(pr[h]) * 0.25f;
                    m[h] = mx;
                    o[h] *= sc_h;
                }
            }

            // Step 3: page-amortized pure-integer V accumulate (scale applied ONCE after 8 tokens!)
            v4f raw_v[3] = {mk_v4f(0, 0, 0, 0), mk_v4f(0, 0, 0, 0), mk_v4f(0, 0, 0, 0)};
            float mass[3] = {0.0f, 0.0f, 0.0f};
            #pragma unroll 1
            for (ushort q_i = 0; q_i < 8; q_i++) {
                const uint pq_off = sg * 8u + q_i;
                if (jb + pq_off >= j1) break;
                const uint pq = page_p0 + pq_off;
                if (pq > a.pos || pq < a.first_pos) continue;
                if (has_self_in_sealed && pq == a.pos) continue;
                const v4f qv = v_is_4b ? kivi_load_q4_raw(vh, pq_off, lane)
                                       : kivi_load_q3_raw(vh, pq_off, lane);
                #pragma unroll
                for (int h = 0; h < 3; h++) {
                    const float w = simd_shuffle(pr[h], q_i * 4);
                    raw_v[h] += w * qv;
                    mass[h] += w;
                }
            }
            // Apply V FP8 (z, s) ONCE per page!
            const uint vzb = ((const uint *) vh)[lane];
            const uint vrb = ((const uint *) (vh + HD))[lane];
            const v4f vz = mk_v4f(KIVI_E3M4_LUT[vzb & 0xFFu], KIVI_E3M4_LUT[(vzb >> 8) & 0xFFu],
                                  KIVI_E3M4_LUT[(vzb >> 16) & 0xFFu], KIVI_E3M4_LUT[(vzb >> 24) & 0xFFu]);
            const v4f vs = mk_v4f(KIVI_UFP8_LUT[vrb & 0xFFu], KIVI_UFP8_LUT[(vrb >> 8) & 0xFFu],
                                  KIVI_UFP8_LUT[(vrb >> 16) & 0xFFu], KIVI_UFP8_LUT[(vrb >> 24) & 0xFFu]) * inv_vlv;
            #pragma unroll
            for (int h = 0; h < 3; h++) {
                o[h] += raw_v[h] * vs + mass[h] * vz;
            }
            if (has_self_in_sealed) {
                const uint self_off = a.pos - page_p0;
                if ((self_off >> 3) == sg) {
                    const v4f v_self = *(const v4f *) (&vc[lane * 4]);
                    #pragma unroll
                    for (int h = 0; h < 3; h++) {
                        o[h] += simd_shuffle(pr[h], (self_off & 7u) * 4u) * v_self;
                    }
                }
            }
            // Wait before next iteration overwrites `qs_page` / `red`
            threadgroup_barrier(0);
        } else {
            // ---- TAIL PATH: active kv8 tail page (`page_p0 >= tail_pos0`) ----
            float acc[3] = {0.0f, 0.0f, 0.0f};
            if (valid) {
                const bool klocal = HAS_LOCAL && pa.local_n != 0u && p == a.pos;
                if (p == a.pos && owns && !klocal) {
                    for (int c = 0; c < 8; c++) {
                        const v4f kf = *(const v4f *) (&kc[pp * 32 + c * 4]);
                        for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
                    }
                } else {
                    const signed char * krow = klocal
                        ? ((const signed char *) LOCAL + ((ulong) pa.local_idx * 2u * NKV + g) * pa.local_row_bytes)
                        : kivi_tail_row_cptr(KV, n_slots, pa.n_pages, kivi_bits, seq, pa.slot, 0u, g, p - tail_pos0);
                    const p_c4 * kr = (const p_c4 *) (krow + pp * 32u);
                    for (int c = 0; c < 8; c++) {
                        const v4f kf = mk_v4f(mk_v4c(kr[c]));
                        for (int h = 0; h < 3; h++) acc[h] += dot(qs4[h][pp * 8 + c], kf);
                    }
                    const float ks = kivi_kv8_vscale(krow);
                    for (int h = 0; h < 3; h++) acc[h] *= ks;
                }
                const uint d = a.pos - p;
                if (d < EXT) {
                    const v4f bb = *(const v4f *) (relb + d * NREL + pp * 4);
                    for (int h = 0; h < 3; h++) acc[h] += dot(*(const v4f *) (&rs[h][pp * 4]), bb);
                }
                if (a.lastbias != 0.0f && p == a.pos) for (int h = 0; h < 3; h++) acc[h] += a.lastbias * 0.25f;
            }
            float pr[3];
            for (int h = 0; h < 3; h++) {
                float t = acc[h];
                t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2);
                t = valid ? t - sink_s[h] : -INFINITY;
                const float mx = max(m[h], simd_max(t));
                if (mx == -INFINITY) {
                    pr[h] = 0.0f;
                } else {
                    const float sc_h = (m[h] == -INFINITY) ? 0.0f : exp(m[h] - mx);
                    pr[h] = valid ? exp(t - mx) : 0.0f;
                    l[h] = l[h] * sc_h + simd_sum(pr[h]) * 0.25f;
                    m[h] = mx;
                    o[h] *= sc_h;
                }
            }
            #pragma unroll 1
            for (ushort q_i = 0; q_i < 8; q_i++) {
                const uint pq_off = sg * 8u + q_i;
                if (jb + pq_off >= j1) break;
                const uint pq = page_p0 + pq_off;
                if (pq > a.pos || pq < a.first_pos) continue;
                v4f v;
                const bool vlocal = HAS_LOCAL && pa.local_n != 0u && pq == a.pos;
                if (pq == a.pos && owns && !vlocal) {
                    v = *(const v4f *) (&vc[lane * 4]);
                } else {
                    const signed char * vrow = vlocal
                        ? ((const signed char *) LOCAL + ((ulong) pa.local_idx * 2u * NKV + NKV + g) * pa.local_row_bytes)
                        : kivi_tail_row_cptr(KV, n_slots, pa.n_pages, kivi_bits, seq, pa.slot, 1u, g, pq - tail_pos0);
                    v = mk_v4f(mk_v4c(((const p_c4 *) vrow)[lane])) * kivi_kv8_vscale(vrow);
                }
                for (int h = 0; h < 3; h++) o[h] += simd_shuffle(pr[h], q_i * 4) * v;
            }
        }
    }

    __shared__ float ms_[4][3], ls_[4][3];
    __shared__ v4f os_[4][3][32];
    if (lane == 0) for (int h = 0; h < 3; h++) { ms_[sg][h] = m[h]; ls_[sg][h] = l[h]; }
    for (int h = 0; h < 3; h++) os_[sg][h][lane] = o[h];
    threadgroup_barrier(0);
    if (a.nsplit == 1u && a.pad == 0u) {
        // Direct single-split reduction straight to output (zero global partial write/atomic/readback!).
        for (int h = 0; h < 3; h++) {
            float M = 0.0f;
            for (int s2 = 0; s2 < 4; s2++) M = max(M, ms_[s2][h]);
            float L = exp(-M), O = 0.0f;
            for (int s2 = 0; s2 < 4; s2++) {
                if (ms_[s2][h] != -INFINITY) {
                    const float w = exp(ms_[s2][h] - M);
                    L += w * ls_[s2][h];
                    O += w * ((const float *) os_[s2][h])[tid];
                }
            }
            stein_fold_token(stein_tok, sp, a.sp0, h, tid, M, L, O);
            const uint i = (g * 3u + h) * HD + tid;
            A[a.out_off + i] = (O / L) * sigm(A[a.gate_off + i]);
        }
        return;
    }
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
            A[a.out_off + i] = (O / L) * sigm(A[a.gate_off + i]);
        }
    }
}

extern "C" __global__ void k_attn_paged_kivi_d(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                               void * __b5, void * __b6, void * __b7, void * __b8) {
    KiviAttnArgs ka = *(const KiviAttnArgs *) __b5;
    k_attn_paged_kivi_core<false, false>((const uchar *) __b1, (float *) __b2, (uchar *) __b3, (const uint *) __b8,
                                         nullptr, nullptr, (float *) __b4, ka.pa, 0u,
                                         ka.n_slots, ka.seq, ka.tail_pos0, ka.kivi_bits, (atomic_uint *) __b7,
                                         mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

extern "C" __global__ void k_attn_paged_kivi_sparse_d(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                                      void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    KiviSparseAttnArgs ksa = *(const KiviSparseAttnArgs *) __b5;
    PagedAttnArgs pa = ksa.sa.pa;
    pa.a.nkeys = ksa.sa.n_sel * KV_PAGE;
    pa.a.kps = ksa.sa.pps * KV_PAGE;
    k_attn_paged_kivi_core<true, false>((const uchar *) __b1, (float *) __b2, (uchar *) __b3, (const uint *) __b8,
                                        (const uint *) __b9, nullptr, (float *) __b4, pa, ksa.sa.sel_off,
                                        ksa.n_slots, ksa.seq, ksa.tail_pos0, ksa.kivi_bits, (atomic_uint *) __b7,
                                        mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

template <bool LISTED, bool HAS_LOCAL>
__device__ __forceinline__ void k_attn_paged_kivi_b_launch(void * __b1, void * __b2, void * __b3, void * __b4,
                                                           void * __b5, void * __b6, void * __b7, void * __b8, void * __b9, void * __b10) {
    const KiviAttnBArgs & kb = *(const KiviAttnBArgs *) __b5;
    const PagedAttnBArgs & B = kb.ba;
    const uint tok = blockIdx.z;
    const AttnTok & T = paged_attn_tok(B, tok);
    if (LISTED) { if (blockIdx.x >= T.nsplit - T.sp0) return; }
    else        { if (blockIdx.x >= T.nsplit) return; }
    const uint par = T.par & 1u;
    const uint sm = (T.par >> 8) & 0xFFu;
    const uint seq = sm ? (sm - 1u) : tok;
    const bool packed = ((T.par >> 16) & 1u) != 0u;
    const bool packed_cd = ((T.par >> 17) & 1u) != 0u;
    const uint * ptab = (const uint *) (par ? __b9 : __b8);
    PagedAttnArgs pa;
    float * Abase = paged_attn_b_setup((float *) __b2, B, T, tok, pa);
    if (HAS_LOCAL) pa.local_idx = T.slice;
    const uint tail_pos0 = kb.pad0 ? (kb.pad0 - 1u) : ((packed && !packed_cd) ? ((T.pos + 1u) & ~31u) : (T.pos & ~31u));
    k_attn_paged_kivi_core<LISTED, HAS_LOCAL>(
        (const uchar *) __b1, Abase, (uchar *) __b3,
        ptab + B.pt_base + (ulong) seq * B.pt_stride, LISTED ? (const uint *) __b10 : nullptr,
        HAS_LOCAL ? (const uchar *) __b6 : nullptr, (float *) __b4 + (ulong) seq * B.cs_stride,
        pa, LISTED ? T.sel_off : 0u, kb.n_slots, seq, tail_pos0, kb.kivi_bits, (atomic_uint *) __b7,
        mk_v2u(blockIdx.x, blockIdx.y), (ushort) threadIdx.x, (ushort) (threadIdx.x >> 5), (ushort) (threadIdx.x & 31));
}

extern "C" __global__ void k_attn_paged_kivi_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                               void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    k_attn_paged_kivi_b_launch<false, false>(__b1, __b2, __b3, __b4, __b5, __b6, __b7, __b8, __b9, nullptr);
}
extern "C" __global__ void k_attn_paged_kivi_listed_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                                      void * __b5, void * __b6, void * __b7, void * __b8, void * __b9, void * __b10) {
    k_attn_paged_kivi_b_launch<true, false>(__b1, __b2, __b3, __b4, __b5, __b6, __b7, __b8, __b9, __b10);
}
extern "C" __global__ void k_loopkv_attn_kivi_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                                void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    k_attn_paged_kivi_b_launch<false, true>(__b1, __b2, __b3, __b4, __b5, __b6, __b7, __b8, __b9, nullptr);
}
extern "C" __global__ void k_loopkv_attn_kivi_listed_b(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                                       void * __b5, void * __b6, void * __b7, void * __b8, void * __b9, void * __b10) {
    k_attn_paged_kivi_b_launch<true, true>(__b1, __b2, __b3, __b4, __b5, __b6, __b7, __b8, __b9, __b10);
}

// ================================================================================================
// 6. Utility Kernels: Quest Summary from FP8 header (0 token scan!), Page Copy, Tail Copy,
//    Loop-CD / Loop-KV Tail Backup, and SCR Row Relocation.

// Zero-token-scan Quest summary extraction for KIVI full-attention pages: reads K's 256-byte FP8
// `(z[128], rng[128])` header directly (no 32-token loop!) -> fills `PageQuestSum`.
// Grid = (n_todo, NKV, 1), block = 128. Slot 3 = KIVI pool, 5 = QuestSumArgs (is_kv4 carries kivi_bits),
// 8 = ptab/pids, 9 = SUM.
extern "C" __global__ void k_summarize_full_kivi(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                                 void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    const QuestSumArgs & a = *(const QuestSumArgs *) __b5;
    const uint * ptab = (const uint *) __b8;
    PageQuestSum * SUM = (PageQuestSum *) __b9;
    const uint idx = blockIdx.x, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    if (idx >= a.n_todo) return;
    const bool direct_pids = (a.pt_wrap == 0xFFFFFFFFu);
    const uint page = a.page0 + idx;
    const uint pid = direct_pids ? ptab[idx] : ptab[pg_index(page, a.pt_wrap)];
    if (pid == 0xFFFFFFFFu) return;
    const uint key = (direct_pids || a.key_by_pid) ? pid : page;
    const uint kivi_bits = a.is_kv4; // encoded kivi_bits (1 = Full K4/V3, 3 = KIVI72)

    const uchar * kh = kivi_half_cptr((const uchar *) __b3, a.n_pages, pid, a.slot, 0u, g, kivi_bits);
    const float kmin = KIVI_E3M4_LUT[kh[tid]];
    const float kmax = kmin + KIVI_UFP8_LUT[kh[HD + tid]];

    __shared__ float rmin[4], rmax[4];
    const float amin = simd_max(fabsf(kmin)), amax = simd_max(fabsf(kmax));
    if (lane == 0) { rmin[sg] = amin; rmax[sg] = amax; }
    threadgroup_barrier(0);
    const float sc_min = fmaxf(fmaxf(fmaxf(rmin[0], rmin[1]), fmaxf(rmin[2], rmin[3])) / 127.0f, 1e-7f);
    const float sc_max = fmaxf(fmaxf(fmaxf(rmax[0], rmax[1]), fmaxf(rmax[2], rmax[3])) / 127.0f, 1e-7f);

    PageQuestSum * dst = SUM + ((ulong) key * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
    dst->kmin[tid] = (signed char) clamp((int) floorf(kmin / sc_min), -127, 127);
    dst->kmax[tid] = (signed char) clamp((int) ceilf(kmax / sc_max), -127, 127);
    if (tid == 0) { dst->sc_min = sc_min; dst->sc_max = sc_max; }
}

struct KiviQuestScoreArgs {
    uint slot, n_slots, n_cand, q_off, qclip_w, n_pages, kivi_bits;
    float tau;
};

// Zero-VRAM, zero-copy in-place Quest page scorer for sealed KIVI full-attention pages:
// reads K's 256-byte FP8 `(z[128], rng[128])` header directly from the KIVI page pool (`__b8`)
// with zero separate `PageQuestSum` buffer, zero summarization kernel, and exact FP8 bounds.
// Grid = (ceil(n_cand / QS_CHUNK), NKV, 1), block = 128.
// Slot 1 = PB, Slot 2 = A, Slot 5 = KiviQuestScoreArgs, Slot 8 = KIVI pool, Slot 9 = SCORES, Slot 10 = PIDS.
extern "C" __global__ void k_score_pages_kivi(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                              void * __b5, void * __b6, void * __b7, void * __b8, void * __b9, void * __b10) {
    const uchar * PB = (const uchar *) __b1;
    const float * A = (const float *) __b2;
    const KiviQuestScoreArgs & a = *(const KiviQuestScoreArgs *) __b5;
    const uchar * KV = (const uchar *) __b8;
    float * SCORES = (float *) __b9;
    const uint * PIDS = (const uint *) __b10;
    const uint ci0 = blockIdx.x * QS_CHUNK, g = blockIdx.y;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    if (ci0 >= a.n_cand) return;
    const uint ci1 = min(a.n_cand, ci0 + QS_CHUNK);

    __shared__ float red[4][3];
    const float * qclip = (const float *) (PB + a.qclip_w);
    float q[3];
    for (int h = 0; h < 3; h++) {
        const uint H = g * 3 + h;
        q[h] = A[a.q_off + H * HD + tid] * qclip[H * HD + tid];
    }
    for (int h = 0; h < 3; h++) {
        const float s = simd_sum(q[h] * q[h]);
        if (lane == 0) red[sg][h] = s;
    }
    threadgroup_barrier(0);
    for (int h = 0; h < 3; h++) {
        const float tot = red[0][h] + red[1][h] + red[2][h] + red[3][h];
        const float f = clamp(QK_CLIP / (sqrt(tot) + 1e-6f), 0.0f, 1.0f) * a.tau * 0.08838834764831845f;
        q[h] *= f;
    }
    threadgroup_barrier(0);

    for (uint ci = ci0; ci < ci1; ci++) {
        const uint pid = PIDS[ci];
        const uchar * kh = kivi_half_cptr(KV, a.n_pages, pid, a.slot, 0u, g, a.kivi_bits);
        const float kmin = KIVI_E3M4_LUT[kh[tid]];
        const float kmax = kmin + KIVI_UFP8_LUT[kh[HD + tid]];
        for (int h = 0; h < 3; h++) {
            const float term = fmaxf(q[h] * kmin, q[h] * kmax);
            const float sum_w = simd_sum(term);
            if (lane == 0) red[sg][h] = sum_w;
        }
        threadgroup_barrier(0);
        if (tid == 0) {
            const float s0 = red[0][0] + red[1][0] + red[2][0] + red[3][0];
            const float s1 = red[0][1] + red[1][1] + red[2][1] + red[3][1];
            const float s2 = red[0][2] + red[1][2] + red[2][2] + red[3][2];
            SCORES[ci * NKV + g] = fmaxf(fmaxf(s0, s1), s2);
        }
        threadgroup_barrier(0);
    }
}

#define QUEST_SCORE_TILE 256u

struct QuestBatchReq {
    uint q_off;
    float tau;
    uint slice_off;
    uint n_mapped;
    uint n_sinks;
    uint n_cand;
    uint top_k;
    uint sel_off;
    uint prefetch_k;
    uint pf_off;
};

struct QuestScoreSelectBArgs {
    uint slot, n_slots, qclip_w, n_reqs;
    uint mode, n_pages, kivi_bits, pad0;
    ulong reqs_ptr;
};

// Branchless bitwise IEEE-754 decoders for KIVI FP8 headers (bit-identical to KIVI_E3M4_LUT /
// KIVI_UFP8_LUT across all 256 byte values with zero constant-cache global loads).
__device__ __forceinline__ float kivi_dec_e3m4_alu(uint b) {
    const uint s = (b & 0x80u) << 24;
    const uint e = (b >> 4) & 7u;
    const uint m = b & 15u;
    const uint norm = ((e + 123u) << 23) | (m << 19);
    const uint sub  = __float_as_uint((float) m * 0.0078125f);
    return as_type<float>(s | ((e == 0u) ? sub : norm));
}
__device__ __forceinline__ float kivi_dec_ufp8_alu(uint b) {
    const uint e = b >> 4;
    const uint m = b & 15u;
    const uint norm = ((e + 117u) << 23) | (m << 19);
    const uint sub  = __float_as_uint((float) m * 0.0001220703125f);
    return as_type<float>((e == 0u) ? sub : norm);
}

// RDNA2 (gfx1030) wave32 DPP helpers: 4 single-cycle VALU steps + 1 __shfl instead of 5 ds_bpermutes.
template <int CTRL>
__device__ __forceinline__ float qss_dpp_f32(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xF, 0xF, true));
}
template <int CTRL>
__device__ __forceinline__ uint qss_dpp_u32(uint v) {
    return (uint) __builtin_amdgcn_mov_dpp((int) v, CTRL, 0xF, 0xF, true);
}
// Exact wave32 sum across lanes 0..31 into lane 31 (4 DPP VALU ops + 1 __shfl).
__device__ __forceinline__ float qss_wave32_sum31(float v) {
    v += qss_dpp_f32<0xB1>(v);   // quad_perm:[1,0,3,2]
    v += qss_dpp_f32<0x4E>(v);   // quad_perm:[2,3,0,1]
    v += qss_dpp_f32<0x114>(v);  // row_shr:4
    v += qss_dpp_f32<0x118>(v);  // row_shr:8
    return __shfl(v, 15) + v;    // valid in lane 31
}

// Compute 3-head Quest max score into lane 31 with 3-way interleaved DPP + single __shfl burst
__device__ __forceinline__ float qss_score_3h_max31(
    const float q[3][4],
    float kmin0, float kmin1, float kmin2, float kmin3,
    float kmax0, float kmax1, float kmax2, float kmax3) {
    float s0 = (fmaxf(q[0][0] * kmin0, q[0][0] * kmax0) + fmaxf(q[0][1] * kmin1, q[0][1] * kmax1))
             + (fmaxf(q[0][2] * kmin2, q[0][2] * kmax2) + fmaxf(q[0][3] * kmin3, q[0][3] * kmax3));
    float s1 = (fmaxf(q[1][0] * kmin0, q[1][0] * kmax0) + fmaxf(q[1][1] * kmin1, q[1][1] * kmax1))
             + (fmaxf(q[1][2] * kmin2, q[1][2] * kmax2) + fmaxf(q[1][3] * kmin3, q[1][3] * kmax3));
    float s2 = (fmaxf(q[2][0] * kmin0, q[2][0] * kmax0) + fmaxf(q[2][1] * kmin1, q[2][1] * kmax1))
             + (fmaxf(q[2][2] * kmin2, q[2][2] * kmax2) + fmaxf(q[2][3] * kmin3, q[2][3] * kmax3));
    s0 += qss_dpp_f32<0xB1>(s0);  s1 += qss_dpp_f32<0xB1>(s1);  s2 += qss_dpp_f32<0xB1>(s2);
    s0 += qss_dpp_f32<0x4E>(s0);  s1 += qss_dpp_f32<0x4E>(s1);  s2 += qss_dpp_f32<0x4E>(s2);
    s0 += qss_dpp_f32<0x114>(s0); s1 += qss_dpp_f32<0x114>(s1); s2 += qss_dpp_f32<0x114>(s2);
    s0 += qss_dpp_f32<0x118>(s0); s1 += qss_dpp_f32<0x118>(s1); s2 += qss_dpp_f32<0x118>(s2);
    const float lo0 = __shfl(s0, 15);
    const float lo1 = __shfl(s1, 15);
    const float lo2 = __shfl(s2, 15);
    return fmaxf(fmaxf(lo0 + s0, lo1 + s1), lo2 + s2);
}

__device__ __forceinline__ float qss_kivi_reduce_score(const float q[3][4], uint zw, uint rw) {
    const float kmin0 = kivi_dec_e3m4_alu( zw        & 0xFFu);
    const float kmin1 = kivi_dec_e3m4_alu((zw >>  8) & 0xFFu);
    const float kmin2 = kivi_dec_e3m4_alu((zw >> 16) & 0xFFu);
    const float kmin3 = kivi_dec_e3m4_alu((zw >> 24) & 0xFFu);
    const float kmax0 = kmin0 + kivi_dec_ufp8_alu( rw        & 0xFFu);
    const float kmax1 = kmin1 + kivi_dec_ufp8_alu((rw >>  8) & 0xFFu);
    const float kmax2 = kmin2 + kivi_dec_ufp8_alu((rw >> 16) & 0xFFu);
    const float kmax3 = kmin3 + kivi_dec_ufp8_alu((rw >> 24) & 0xFFu);
    return qss_score_3h_max31(q, kmin0, kmin1, kmin2, kmin3, kmax0, kmax1, kmax2, kmax3);
}

__device__ __forceinline__ float qss_sum_reduce_score(
    const float q[3][4], uint mnw, uint mxw, float sc_min, float sc_max) {
    const float kmin0 = float((int)(signed char)( mnw        & 0xFFu)) * sc_min;
    const float kmin1 = float((int)(signed char)((mnw >>  8) & 0xFFu)) * sc_min;
    const float kmin2 = float((int)(signed char)((mnw >> 16) & 0xFFu)) * sc_min;
    const float kmin3 = float((int)(signed char)((mnw >> 24) & 0xFFu)) * sc_min;
    const float kmax0 = float((int)(signed char)( mxw        & 0xFFu)) * sc_max;
    const float kmax1 = float((int)(signed char)((mxw >>  8) & 0xFFu)) * sc_max;
    const float kmax2 = float((int)(signed char)((mxw >> 16) & 0xFFu)) * sc_max;
    const float kmax3 = float((int)(signed char)((mxw >> 24) & 0xFFu)) * sc_max;
    return qss_score_3h_max31(q, kmin0, kmin1, kmin2, kmin3, kmax0, kmax1, kmax2, kmax3);
}

// Zero-copy fused batched Quest page scorer + deterministic top-K (and optional dual-topK prefetch)
// selector. One 256-thread workgroup (8 wave32s = 8 KV groups) owns one stream `r = blockIdx.x`.
// Supports all KV formats with zero global `scores_buf` and zero PCIe score round-trip:
//   mode == 0: VRAM `PageQuestSum` (`fp16` / `--kv8` / `--kivi* --kv-host`), no WHT
//   mode == 1: VRAM `PageQuestSum` (`--kv4`), register-only WHT-128 + Rademacher sign
//   mode == 2: In-place sealed KIVI FP8 K header (`__b8` = KIVI pool, 0 B `sum_buf`)
// Each lane owns 4 contiguous dims (`lane*4 + 0..3`) for single-instruction 128-byte coalesced
// `uint` header loads, branchless ALU FP8 decode (zero LUT loads), cross-iteration 2-candidate
// software pipelining, RDNA2 DPP wave32 reductions (1 __shfl vs 5 ds_bpermutes), 1-barrier
// double-buffered top-K selection, and parallel coalesced `SEL`/`PF` emission (zero `MAPPED` PCIe
// reads when bit 31 of `n_mapped[r]` signals identity mapping).
// Slots: 1=PB, 2=A, 5=QuestScoreSelectBArgs, 8=SUM or KIVI pool, 9=SEL_BASE, 10=KEYS_BASE, 11=MAPPED_BASE.
// Grid = (n_reqs, 1, 1), block = 256.
extern "C" __global__ void __launch_bounds__(256, 2) k_quest_score_select_b(
    void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5,
    void * __b6, void * __b7, void * __b8, void * __b9, void * __b10, void * __b11) {
    const uchar * PB = (const uchar *) __b1;
    const float * A = (const float *) __b2;
    const QuestScoreSelectBArgs & a = *(const QuestScoreSelectBArgs *) __b5;
    uint * SEL_BASE = (uint *) __b9;
    const uint * KEYS_BASE = (const uint *) __b10;
    const uint * MAPPED_BASE = (const uint *) __b11;

    const uint r = blockIdx.x;
    if (r >= a.n_reqs) return;
    const QuestBatchReq rq = ((const QuestBatchReq *) a.reqs_ptr)[r];

    const uint tid = threadIdx.x;
    const uint g = tid >> 5;
    const uint lane = tid & 31u;

    const uint nc = min(rq.n_cand, 4096u);
    const uint * KEYS = KEYS_BASE + rq.slice_off;
    const uint * MAPPED = MAPPED_BASE + rq.slice_off;
    uint * SEL = SEL_BASE + rq.sel_off;

    __shared__ float sc[4096];
    __shared__ uchar picked[4096];
    __shared__ float gsc[NKV][QUEST_SCORE_TILE];
    __shared__ uint keys_tile[QUEST_SCORE_TILE];
    __shared__ float wv[2][8];
    __shared__ uint wi[2][8];
    __shared__ uint s_out_cnt, s_pf_cnt;

    // 1. Prepare all 24 query heads once per stream in registers (wave g owns group g, 4 dims/lane).
    const float * qptr = A + (ulong) rq.q_off;
    const float * qclip = (const float *) (PB + a.qclip_w);
    const float tau = rq.tau;
    float q[3][4];
    if (a.mode == 1u) {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3u + (uint) h;
            const float * qh = qptr + H * HD;
            const float * ch = qclip + H * HD;
            float v0 = qh[lane]       * ch[lane];
            float v1 = qh[32u + lane] * ch[32u + lane];
            float v2 = qh[64u + lane] * ch[64u + lane];
            float v3 = qh[96u + lane] * ch[96u + lane];
            const float tot = __shfl(qss_wave32_sum31((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)), 31);
            const float f = clamp(QK_CLIP / (sqrt(tot) + 1e-6f), 0.0f, 1.0f) * tau * 0.08838834764831845f;
            v0 *= f * kv4_rademacher_sign(a.slot, g, lane);
            v1 *= f * kv4_rademacher_sign(a.slot, g, 32u + lane);
            v2 *= f * kv4_rademacher_sign(a.slot, g, 64u + lane);
            v3 *= f * kv4_rademacher_sign(a.slot, g, 96u + lane);
            #pragma unroll
            for (int off = 1; off <= 16; off <<= 1) {
                const float o0 = simd_shuffle_xor(v0, off); v0 = (lane & off) ? (o0 - v0) : (v0 + o0);
                const float o1 = simd_shuffle_xor(v1, off); v1 = (lane & off) ? (o1 - v1) : (v1 + o1);
                const float o2 = simd_shuffle_xor(v2, off); v2 = (lane & off) ? (o2 - v2) : (v2 + o2);
                const float o3 = simd_shuffle_xor(v3, off); v3 = (lane & off) ? (o3 - v3) : (v3 + o3);
            }
            const float b0 = v0 + v1, b1 = v0 - v1, b2 = v2 + v3, b3 = v2 - v3;
            gsc[g][lane]       = (b0 + b2) * 0.08838834764831845f;
            gsc[g][32u + lane] = (b1 + b3) * 0.08838834764831845f;
            gsc[g][64u + lane] = (b0 - b2) * 0.08838834764831845f;
            gsc[g][96u + lane] = (b1 - b3) * 0.08838834764831845f;
            threadgroup_barrier(0);
            const uint d0 = lane * 4u;
            q[h][0] = gsc[g][d0];
            q[h][1] = gsc[g][d0 + 1u];
            q[h][2] = gsc[g][d0 + 2u];
            q[h][3] = gsc[g][d0 + 3u];
            threadgroup_barrier(0);
        }
    } else {
        #pragma unroll
        for (int h = 0; h < 3; h++) {
            const uint H = g * 3u + (uint) h;
            const v4f qv = ((const v4f *) (qptr + H * HD))[lane];
            const v4f cv = ((const v4f *) (qclip + H * HD))[lane];
            const float v0 = qv.x * cv.x;
            const float v1 = qv.y * cv.y;
            const float v2 = qv.z * cv.z;
            const float v3 = qv.w * cv.w;
            const float tot = __shfl(qss_wave32_sum31((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)), 31);
            const float f = clamp(QK_CLIP / (sqrt(tot) + 1e-6f), 0.0f, 1.0f) * tau * 0.08838834764831845f;
            q[h][0] = v0 * f;
            q[h][1] = v1 * f;
            q[h][2] = v2 * f;
            q[h][3] = v3 * f;
        }
    }

    // 2. Score all candidate pages in tiles of 256 with cross-iteration software pipelining.
    const PageQuestSum * SUM = (const PageQuestSum *) __b8;
    const uchar * KV = (const uchar *) __b8;
    const uint hb = kivi_head_bytes(a.kivi_bits);
    const uint ksub = kivi_half_sub_off(0u, a.kivi_bits);
    const ulong slot_base = (ulong) a.slot * (ulong) a.n_pages;

    for (uint ci0 = 0u; ci0 < nc; ci0 += QUEST_SCORE_TILE) {
        const uint tlen = min((uint) QUEST_SCORE_TILE, nc - ci0);
        if (tid < tlen) keys_tile[tid] = KEYS[ci0 + tid];
        threadgroup_barrier(0);

        if (a.mode == 2u) {
            if (tlen >= 2u) {
                const uchar * kh0 = KV + ((slot_base + (ulong) keys_tile[0]) * NKV + g) * (ulong) hb + ksub;
                const uchar * kh1 = KV + ((slot_base + (ulong) keys_tile[1]) * NKV + g) * (ulong) hb + ksub;
                uint zw0 = ((const uint *) kh0)[lane], rw0 = ((const uint *) (kh0 + 128u))[lane];
                uint zw1 = ((const uint *) kh1)[lane], rw1 = ((const uint *) (kh1 + 128u))[lane];
                uint t = 0u;
                for (; t + 3u < tlen; t += 2u) {
                    const uchar * nkh0 = KV + ((slot_base + (ulong) keys_tile[t + 2u]) * NKV + g) * (ulong) hb + ksub;
                    const uchar * nkh1 = KV + ((slot_base + (ulong) keys_tile[t + 3u]) * NKV + g) * (ulong) hb + ksub;
                    const uint nzw0 = ((const uint *) nkh0)[lane], nrw0 = ((const uint *) (nkh0 + 128u))[lane];
                    const uint nzw1 = ((const uint *) nkh1)[lane], nrw1 = ((const uint *) (nkh1 + 128u))[lane];
                    const float sc0 = qss_kivi_reduce_score(q, zw0, rw0);
                    const float sc1 = qss_kivi_reduce_score(q, zw1, rw1);
                    if (lane == 31u) { gsc[g][t] = sc0; gsc[g][t + 1u] = sc1; }
                    zw0 = nzw0; rw0 = nrw0; zw1 = nzw1; rw1 = nrw1;
                }
                const float sc0 = qss_kivi_reduce_score(q, zw0, rw0);
                const float sc1 = qss_kivi_reduce_score(q, zw1, rw1);
                if (lane == 31u) { gsc[g][t] = sc0; gsc[g][t + 1u] = sc1; }
                t += 2u;
                if (t < tlen) {
                    const uchar * kh = KV + ((slot_base + (ulong) keys_tile[t]) * NKV + g) * (ulong) hb + ksub;
                    const uint zw = ((const uint *) kh)[lane], rw = ((const uint *) (kh + 128u))[lane];
                    const float s = qss_kivi_reduce_score(q, zw, rw);
                    if (lane == 31u) gsc[g][t] = s;
                }
            } else if (tlen == 1u) {
                const uchar * kh = KV + ((slot_base + (ulong) keys_tile[0]) * NKV + g) * (ulong) hb + ksub;
                const uint zw = ((const uint *) kh)[lane], rw = ((const uint *) (kh + 128u))[lane];
                const float s = qss_kivi_reduce_score(q, zw, rw);
                if (lane == 31u) gsc[g][0] = s;
            }
        } else {
            if (tlen >= 2u) {
                const PageQuestSum * s0 = SUM + ((ulong) keys_tile[0] * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
                const PageQuestSum * s1 = SUM + ((ulong) keys_tile[1] * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
                float smin0 = s0->sc_min, smax0 = s0->sc_max;
                uint mnw0 = ((const uint *) s0->kmin)[lane], mxw0 = ((const uint *) s0->kmax)[lane];
                float smin1 = s1->sc_min, smax1 = s1->sc_max;
                uint mnw1 = ((const uint *) s1->kmin)[lane], mxw1 = ((const uint *) s1->kmax)[lane];
                uint t = 0u;
                for (; t + 3u < tlen; t += 2u) {
                    const PageQuestSum * ns0 = SUM + ((ulong) keys_tile[t + 2u] * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
                    const PageQuestSum * ns1 = SUM + ((ulong) keys_tile[t + 3u] * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
                    const float nsmin0 = ns0->sc_min, nsmax0 = ns0->sc_max;
                    const uint nmnw0 = ((const uint *) ns0->kmin)[lane], nmxw0 = ((const uint *) ns0->kmax)[lane];
                    const float nsmin1 = ns1->sc_min, nsmax1 = ns1->sc_max;
                    const uint nmnw1 = ((const uint *) ns1->kmin)[lane], nmxw1 = ((const uint *) ns1->kmax)[lane];
                    const float sc0 = qss_sum_reduce_score(q, mnw0, mxw0, smin0, smax0);
                    const float sc1 = qss_sum_reduce_score(q, mnw1, mxw1, smin1, smax1);
                    if (lane == 31u) { gsc[g][t] = sc0; gsc[g][t + 1u] = sc1; }
                    smin0 = nsmin0; smax0 = nsmax0; mnw0 = nmnw0; mxw0 = nmxw0;
                    smin1 = nsmin1; smax1 = nsmax1; mnw1 = nmnw1; mxw1 = nmxw1;
                }
                const float sc0 = qss_sum_reduce_score(q, mnw0, mxw0, smin0, smax0);
                const float sc1 = qss_sum_reduce_score(q, mnw1, mxw1, smin1, smax1);
                if (lane == 31u) { gsc[g][t] = sc0; gsc[g][t + 1u] = sc1; }
                t += 2u;
                if (t < tlen) {
                    const PageQuestSum * sp = SUM + ((ulong) keys_tile[t] * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
                    const float s = qss_sum_reduce_score(q, ((const uint *) sp->kmin)[lane], ((const uint *) sp->kmax)[lane], sp->sc_min, sp->sc_max);
                    if (lane == 31u) gsc[g][t] = s;
                }
            } else if (tlen == 1u) {
                const PageQuestSum * sp = SUM + ((ulong) keys_tile[0] * (ulong) a.n_slots + (ulong) a.slot) * NKV + g;
                const float s = qss_sum_reduce_score(q, ((const uint *) sp->kmin)[lane], ((const uint *) sp->kmax)[lane], sp->sc_min, sp->sc_max);
                if (lane == 31u) gsc[g][0] = s;
            }
        }
        threadgroup_barrier(0);

        if (tid < tlen) {
            float mx = -INFINITY;
            #pragma unroll
            for (uint gg = 0u; gg < NKV; gg++) mx = fmaxf(mx, gsc[gg][tid]);
            sc[ci0 + tid] = mx;
            picked[ci0 + tid] = 0u;
        }
        threadgroup_barrier(0);
    }

    // 3. Deterministic top-K (+ optional dual-topK prefetch) selection in LDS (lowest index wins ties).
    //    Uses RDNA2 DPP argmax (1 __shfl vs 5 ds_bpermutes) and double-buffered `wv[2][8]`/`wi[2][8]`
    //    so each `k` iteration takes ONLY 1 `threadgroup_barrier(0)`; `nc <= 256` (<=8K ctx) stays in registers!
    const uint top_k = rq.top_k;
    const uint prefetch_k = rq.prefetch_k;
    const uint k_pick = min(top_k, nc);
    const uint k_wide = (prefetch_k > top_k) ? min(prefetch_k, nc) : k_pick;
    float my_sc = (nc <= 256u && tid < nc) ? sc[tid] : -INFINITY;
    for (uint k = 0u; k < k_wide; k++) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        if (nc <= 256u) {
            if (tid < nc) { bv = my_sc; bi = tid; }
        } else {
            for (uint ci = tid; ci < nc; ci += 256u) {
                const float v = sc[ci];
                if (v > bv || (v == bv && ci < bi)) {
                    bv = v;
                    bi = ci;
                }
            }
        }
        { const float ov = qss_dpp_f32<0xB1>(bv);  const uint oi = qss_dpp_u32<0xB1>(bi);  if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
        { const float ov = qss_dpp_f32<0x4E>(bv);  const uint oi = qss_dpp_u32<0x4E>(bi);  if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
        { const float ov = qss_dpp_f32<0x114>(bv); const uint oi = qss_dpp_u32<0x114>(bi); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
        { const float ov = qss_dpp_f32<0x118>(bv); const uint oi = qss_dpp_u32<0x118>(bi); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
        { const float ov = __shfl(bv, 15);         const uint oi = (uint) __shfl((int) bi, 15); if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } }
        const uint slot_b = k & 1u;
        if (lane == 31u) {
            wv[slot_b][g] = bv;
            wi[slot_b][g] = bi;
        }
        threadgroup_barrier(0);
        float gv = wv[slot_b][0];
        uint gi = wi[slot_b][0];
        #pragma unroll
        for (uint w = 1u; w < 8u; w++) {
            const float cw = wv[slot_b][w];
            const uint ciw = wi[slot_b][w];
            if (cw > gv || (cw == gv && ciw < gi)) {
                gv = cw;
                gi = ciw;
            }
        }
        if (gi < nc && tid == (gi & 255u)) {
            picked[gi] = (k < k_pick) ? 1u : 2u;
            if (nc <= 256u) my_sc = -INFINITY;
            else sc[gi] = -INFINITY;
        }
    }
    threadgroup_barrier(0);

    // 4. Compact ascending indices in LDS (reusing dead `sc[]` and `gsc[][]`) and emit `SEL` / `PF`
    //    in parallel across 256 threads. Bit 31 of `n_mapped[r]` skips all `MAPPED` PCIe reads.
    const uint n_mapped_raw = rq.n_mapped;
    const bool mapped_id = (n_mapped_raw & 0x80000000u) != 0u;
    const uint n_mapped = n_mapped_raw & 0x7FFFFFFFu;
    const bool emit_pf = (prefetch_k > top_k);
    if (tid == 0u) {
        const uint n_sinks = rq.n_sinks;
        const uint n_cand = rq.n_cand;
        uint * out_idx = (uint *) sc;
        uint * pf_idx = (uint *) gsc;
        uint out = 0u, pcnt = 0u;
        for (uint i = 0u; i < n_sinks; i++) out_idx[out++] = i;
        for (uint ci = 0u; ci < nc; ci++) {
            const uchar p = picked[ci];
            if (p == 1u) {
                if (out < 4096u) out_idx[out++] = n_sinks + ci;
            } else if (p == 2u && emit_pf) {
                if (pcnt < (NKV * QUEST_SCORE_TILE)) pf_idx[pcnt++] = n_sinks + ci;
            }
        }
        for (uint i = n_sinks + n_cand; i < n_mapped; i++) {
            if (out < 4096u) out_idx[out++] = i;
        }
        s_out_cnt = out;
        s_pf_cnt = pcnt;
    }
    threadgroup_barrier(0);

    const uint out_cnt = s_out_cnt;
    const uint * out_idx = (const uint *) sc;
    for (uint i = tid; i < out_cnt; i += 256u) {
        const uint idx = out_idx[i];
        SEL[i] = mapped_id ? idx : MAPPED[idx];
    }
    if (emit_pf) {
        const uint pcnt = s_pf_cnt;
        const uint * pf_idx = (const uint *) gsc;
        uint * PF = SEL_BASE + rq.pf_off;
        if (tid == 0u) PF[0] = pcnt;
        for (uint i = tid; i < pcnt; i += 256u) {
            const uint idx = pf_idx[i];
            PF[1u + i] = mapped_id ? idx : MAPPED[idx];
        }
    }
}

// Whole sealed KIVI page copy (`a.pad` carries `head_bytes`: 4096 or 4608).
// Grid = (n_slots, NKV, 1), block = 256. Slot 3 = KIVI pool, 5 = PageCopyArgs.
extern "C" __global__ void k_kivi_page_copy(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    uchar * P = (uchar *) __b3;
    const PageCopyArgs & a = *(const PageCopyArgs *) __b5;
    const uint slot = blockIdx.x, g = blockIdx.y;
    const uint hb = a.pad;
    const ulong sidx = ((ulong) slot * a.n_pages + a.src) * NKV + g;
    const ulong didx = ((ulong) slot * a.n_pages + a.dst) * NKV + g;
    const uint * src = (const uint *) (P + sidx * hb);
    uint * dst = (uint *) (P + didx * hb);
    for (uint i = threadIdx.x; i < hb / 4u; i += blockDim.x) dst[i] = src[i];
}

struct KiviTailCopyArgs {
    uint n_pages, n_slots, src_seq, dst_seq;
    uint kivi_bits, pad0, pad1, pad2;
};

// Copy one stream's entire kv8 active tail buffer to another stream (fork / snapshot / mount).
// Grid = (n_slots, 2 * NKV, 1), block = 256. Slot 3 = KIVI pool, 5 = KiviTailCopyArgs.
extern "C" __global__ void k_kivi_tail_copy(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    uchar * KV = (uchar *) __b3;
    const KiviTailCopyArgs & a = *(const KiviTailCopyArgs *) __b5;
    const uint slot = blockIdx.x, wg = blockIdx.y;
    const uint which = wg / NKV, g = wg % NKV;
    const uint * src = (const uint *) kivi_tail_row_cptr(KV, a.n_slots, a.n_pages, a.kivi_bits, a.src_seq, slot, which, g, 0u);
    uint * dst = (uint *) kivi_tail_row_ptr(KV, a.n_slots, a.n_pages, a.kivi_bits, a.dst_seq, slot, which, g, 0u);
    for (uint i = threadIdx.x; i < KIVI_TAIL_HEAD_B / 4u; i += blockDim.x) dst[i] = src[i];
}

// --loop-cd & INK_LOOP_KV decode backup/restore of 128-byte kv8 row in `tail_buf[seq][slot][pos % 32]`.
// `a.pad[0] = n_slots`, `a.pad[1] = seq`, `a.pad[2] = kivi_bits`.
// Grid = (NKV, a.n, 1), block = 128. Slot 3 = KIVI pool, 5 = KvBakPagedArgs, 8 = BAK.
extern "C" __global__ void k_loopcd_kivi_tail(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                              void * __b5, void * __b6, void * __b7, void * __b8, void * __b9) {
    const KvBakPagedArgs & a = *(const KvBakPagedArgs *) __b5;
    uchar * KV = (uchar *) __b3;
    uchar * BAK = (uchar *) __b8;
    const uint e = blockIdx.y, g = blockIdx.x, tid = threadIdx.x;
    if (e >= a.n || tid >= HD) return;
    const uint which = e & 1u, s = a.slot[e];
    const uint n_slots = a.pad[0], seq = a.pad[1], kivi_bits = a.pad[2];
    const uint off = a.pos % KV_PAGE;
    uchar * p = (uchar *) kivi_tail_row_ptr(KV, n_slots, a.n_pages, kivi_bits, seq, s, which, g, off);
    uchar * b = BAK + (ulong) a.dst[e] + (ulong) g * HD;
    if (a.dir) p[tid] = b[tid]; else b[tid] = p[tid];
}

// Re-quantize `n` rows from arbitrary `[src_pos0 .. src_pos0 + n)` (sealed KIVI or kv8 tail) into
// `dst_seq`'s `tail_buf` at `[dst_row0 .. dst_row0 + n)` as kv8 (used by SCR / .ikv partial relocation).
// Grid = (n, NKV, n_slots), block = 128. Slot 3 = KIVI pool, 5 = KiviRelocToTailArgs, 8 = src_pt.
struct KiviRelocToTailArgs {
    uint n, src_pos0, dst_row0, n_pages;
    uint src_wrap, n_slots, src_seq, dst_seq;
    uint src_tail_pos0, kivi_bits, pad0, pad1;
};

extern "C" __global__ void k_kivi_reloc_to_tail(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4,
                                                void * __b5, void * __b6, void * __b7, void * __b8) {
    uchar * KV = (uchar *) __b3;
    const KiviRelocToTailArgs & a = *(const KiviRelocToTailArgs *) __b5;
    const uint * src_pt = (const uint *) __b8;
    const uint i = blockIdx.x, g = blockIdx.y, slot = blockIdx.z;
    const ushort tid = (ushort) threadIdx.x, sg = tid >> 5, lane = tid & 31;
    if (i >= a.n || slot >= a.n_slots) return;
    const uint sp = a.src_pos0 + i;
    const uint drow = a.dst_row0 + i;
    __shared__ float r4[4];

    #pragma unroll
    for (uint which = 0; which < 2; which++) {
        signed char * dst = kivi_tail_row_ptr(KV, a.n_slots, a.n_pages, a.kivi_bits, a.dst_seq, slot, which, g, drow);
        if (sp >= a.src_tail_pos0) {
            const signed char * src = kivi_tail_row_cptr(KV, a.n_slots, a.n_pages, a.kivi_bits, a.src_seq, slot, which, g, sp - a.src_tail_pos0);
            dst[tid] = src[tid];
        } else {
            const uint spid = src_pt[pg_index(sp / KV_PAGE, a.src_wrap)];
            const uint soff = sp % KV_PAGE;
            const uchar * half = kivi_half_cptr(KV, a.n_pages, spid, slot, which, g, a.kivi_bits);
            const bool is_4b = kivi_half_is_4b(which, a.kivi_bits);
            const float z = KIVI_E3M4_LUT[half[tid]];
            const float r = KIVI_UFP8_LUT[half[HD + tid]];
            uint q;
            if (is_4b) {
                const uchar byte = (half + KIVI4_Q4_OFF + soff * 64u)[tid >> 1];
                q = (tid & 1u) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
            } else {
                const uchar lo = ((half + KIVI3_LO2_OFF + soff * 32u)[tid >> 2] >> ((tid & 3u) * 2u)) & 3u;
                const uchar hi = ((half + KIVI3_HI1_OFF + soff * 16u)[tid >> 3] >> (tid & 7u)) & 1u;
                q = lo | (hi << 2);
            }
            const float val = z + (float) q * (r * (is_4b ? (1.0f / 15.0f) : (1.0f / 7.0f)));
            const float am = simd_max(fabsf(val));
            if (lane == 0) r4[sg] = am;
            threadgroup_barrier(0);
            const uint code = kivi_kv8_code(fmaxf(fmaxf(r4[0], r4[1]), fmaxf(r4[2], r4[3])));
            const float sc = kivi_kv8_scale(code);
            dst[tid] = (signed char) (int) kivi_kv8_quant(val, sc, code, tid);
            threadgroup_barrier(0);
        }
    }
}

#endif
