
// Isolated checks for the IQ4_XS-file kernels in src/hip_dec.hip / src/kernels.hip, against
// double-precision host references of the *same bytes*. No model file, tiny buffers, one kernel per
// test; a kernel that disagrees here must not be wired into the engine.
//
//   cd hip/gemmtest && hipcc -O3 --offload-arch=gfx1030 -I ../../erisinky/src -I ../../erisinky/hip -o iq4 iq4test.hip
//   ./iq4        (or, in the container, with -I /w/src -I /w/hip)
//
// Covered: k_mv's Q8_0 dot (int8-activation/sdot4), k_mv's fp16 PB dot (v_dot2), k_embed's Q8_0 row, deq16_any for F16/Q8_0/IQ4_NL/IQ4_XS
// (the prefill dequantizer), k_moe_gu's IQ4_XS dot and k_moe_down's IQ4_NL dot.
#include "hip_gemm.hip"   // also brings the Hip4 int8 prefill GEMMs (k_quant8/k_gemm_q/k_moe_gemm_q)
#include <vector>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>

static uint rng = 987654321u;
static uint rnd() { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
static float frnd() { return (float)(rnd() % 2000) / 1000.0f - 1.0f; }

// one quantized row of K weights in the given layout, with plausible (random) code bytes
static void make_row(std::vector<uchar> & dst, uint wtype, uint k) {
    if (wtype == 23) {                                     // IQ4_XS: 136 B / 256
        dst.resize(k / 256 * 136);
        for (uint b = 0; b < k / 256; b++) {
            uchar * p = dst.data() + b * 136;
            *(h16 *) p = (h16) 0.01f;
            *(ushort *) (p + 2) = (ushort) rnd();           // scales_h
            for (int i = 0; i < 4; i++) p[4 + i] = (uchar) rnd();   // scales_l
            for (int i = 0; i < 128; i++) p[8 + i] = (uchar) rnd();
        }
    } else if (wtype == 20) {                              // IQ4_NL: 18 B / 32
        dst.resize(k / 32 * 18);
        for (uint b = 0; b < k / 32; b++) {
            uchar * p = dst.data() + b * 18;
            *(h16 *) p = (h16) 0.02f;
            for (int i = 0; i < 16; i++) p[2 + i] = (uchar) rnd();
        }
    } else if (wtype == 8) {                               // Q8_0: 34 B / 32
        dst.resize(k / 32 * 34);
        for (uint b = 0; b < k / 32; b++) {
            uchar * p = dst.data() + b * 34;
            *(h16 *) p = (h16) 0.01f;
            for (int i = 0; i < 32; i++) p[2 + i] = (uchar) rnd();
        }
    } else if (wtype == 12) {                              // Q4_K (k_moe_gu regression partner)
        dst.resize(k / 256 * 144);
        for (uint b = 0; b < k / 256; b++) {
            uchar * p = dst.data() + b * 144;
            *(h16 *) p = (h16) 0.011f;
            *(h16 *) (p + 2) = (h16) 0.007f;
            for (int i = 0; i < 12; i++) p[4 + i] = (uchar) (rnd() & 63);
            for (int i = 0; i < 128; i++) p[16 + i] = (uchar) rnd();
        }
    } else if (wtype == 1) {                                // fp16: 2 B / value
        dst.resize(k * 2);
        h16 * p = (h16 *) dst.data();
        for (uint i = 0; i < k; i++) p[i] = (h16) frnd();
    } else if (wtype == 30) {                               // bf16: 2 B / value
        dst.resize(k * 2);
        ushort * p = (ushort *) dst.data();
        for (uint i = 0; i < k; i++) p[i] = (ushort) (0x3e00u + (rnd() % 0x300u));
    } else { fprintf(stderr, "make_row: bad type %u\n", wtype); exit(2); }
}

static const int8_t KVT[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

// double-precision dequantization of one row (the ground truth for every test below)
static void deq_ref(const uchar * row, uint wtype, uint k, double * y) {
    if (wtype == 8) {
        for (uint b = 0; b < k / 32; b++) {
            const uchar * p = row + b * 34;
            const double d = (double) *(const h16 *) p;
            for (int i = 0; i < 32; i++) y[b * 32 + i] = d * (double) ((const signed char *) (p + 2))[i];
        }
    } else if (wtype == 20) {
        for (uint b = 0; b < k / 32; b++) {
            const uchar * p = row + b * 18;
            const double d = (double) *(const h16 *) p;
            for (int i = 0; i < 16; i++) {
                y[b * 32 + i] = d * (double) KVT[p[2 + i] & 15];
                y[b * 32 + 16 + i] = d * (double) KVT[p[2 + i] >> 4];
            }
        }
    } else if (wtype == 23) {
        for (uint b = 0; b < k / 256; b++) {
            const uchar * p = row + b * 136;
            const double d = (double) *(const h16 *) p;
            const uint sh = *(const ushort *) (p + 2);
            for (uint ib = 0; ib < 8; ib++) {
                const int ls = (int) (((p[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3u) << 4));
                const double dl = d * (double) (ls - 32);
                for (int i = 0; i < 16; i++) {
                    y[b * 256 + ib * 32 + i] = dl * (double) KVT[p[8 + 16 * ib + i] & 15];
                    y[b * 256 + ib * 32 + 16 + i] = dl * (double) KVT[p[8 + 16 * ib + i] >> 4];
                }
            }
        }
    } else if (wtype == 1) {
        for (uint i = 0; i < k; i++) y[i] = (double) *(const h16 *) (row + 2 * i);
    } else if (wtype == 12) {
        for (uint b = 0; b < k / 256; b++) {
            const uchar * p = row + b * 144;
            const double d = (double) *(const h16 *) p, dm = (double) *(const h16 *) (p + 2);
            for (int j = 0; j < 4; j++) {
                double s0, m0, s1, m1;
                auto sm = [&](int jj, double & sc, double & mm) {
                    if (jj < 4) { sc = (double) (p[4 + jj] & 63); mm = (double) (p[8 + jj] & 63); }
                    else { sc = (double) ((p[8 + jj] & 0xF) | ((p[jj] >> 6) << 4)); mm = (double) ((p[8 + jj] >> 4) | ((p[4 + jj] >> 6) << 4)); }
                };
                sm(2 * j, s0, m0); sm(2 * j + 1, s1, m1);
                for (int l = 0; l < 32; l++) {
                    const int lo = p[16 + 32 * j + l] & 15, hi = p[16 + 32 * j + l] >> 4;
                    y[b * 256 + j * 64 + l] = d * s0 * lo - dm * m0;
                    y[b * 256 + j * 64 + 32 + l] = d * s1 * hi - dm * m1;
                }
            }
        }
    } else {
        fprintf(stderr, "deq_ref: bad type %u\n", wtype);
    }
}

static void * dev_alloc(size_t n) { void * p = nullptr; if (hipMalloc(&p, n)) { printf("hipMalloc(%zu) failed\n", n); exit(1); } return p; }
static hipFunction_t fn(const void * sym) { hipFunction_t f = nullptr; if (hipGetFuncBySymbol(&f, sym)) { printf("symbol lookup failed\n"); exit(1); } return f; }

struct TimeIt {
    double best = 1e30;
    void run(hipFunction_t f, uint gx, uint gy, uint bx, void ** args, int reps) {
        for (int i = 0; i < reps; i++) hipModuleLaunchKernel(f, gx, gy, 1, bx, 1, 1, 0, nullptr, args, nullptr);
        hipDeviceSynchronize();
        hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
        hipEventRecord(e0);
        for (int i = 0; i < reps; i++) hipModuleLaunchKernel(f, gx, gy, 1, bx, 1, 1, 0, nullptr, args, nullptr);
        hipEventRecord(e1); hipEventSynchronize(e1);
        float ms = 0; hipEventElapsedTime(&ms, e0, e1);
        best = std::min(best, (double) ms / reps);
        hipEventDestroy(e0); hipEventDestroy(e1);
    }
    double gbs(size_t bytes) const { return (double) bytes / (best * 1e-3) / 1e9; }
    double gmac(size_t macs) const { return (double) macs / (best * 1e-3) / 1e9; }
};

static void report(const char * what, double rel, double limit, bool & ok) {
    const bool good = rel <= limit;
    printf("  %-34s max|diff|/max|ref| = %.2e  %s\n", what, rel, good ? "ok" : "MISMATCH");
    ok &= good;
}

static double rel_err(const float * got, const double * ref, size_t n) {
    double scale = 0, ma = 0;
    for (size_t i = 0; i < n; i++) scale = std::max(scale, fabs(ref[i]));
    for (size_t i = 0; i < n; i++) ma = std::max(ma, fabs((double) got[i] - ref[i]));
    return ma / (scale + 1e-30);
}

// ------------------------------------------------------------------------------------ k_mv, Q8_0
// The Q8_0 dot runs on int8 activations (q8_1 style: d = max|x|/127, q = round(x/d)), so the reference
// quantizes the same way; the distance to the fp32-activation dot is printed for information.
static void quant_x8(const std::vector<float> & x, std::vector<int> & qx, std::vector<double> & dx) {
    const uint nb = (uint) x.size() / 32;
    qx.assign(x.size(), 0); dx.assign(nb, 0);
    for (uint b = 0; b < nb; b++) {
        float mx = 0;
        for (uint i = 0; i < 32; i++) mx = std::max(mx, fabsf(x[b * 32 + i]));
        const float d = mx > 0 ? mx / 127.0f : 0.0f;
        dx[b] = (double) d;
        const float inv = mx > 0 ? 127.0f / mx : 0.0f;
        for (uint i = 0; i < 32; i++) qx[b * 32 + i] = (int) lrintf(x[b * 32 + i] * inv);
    }
}

static bool test_mv_q8_0(uint K, uint ROWS, uint pad0) {
    std::vector<uchar> row, rows;
    for (uint r = 0; r < ROWS; r++) { make_row(row, 8, K); rows.insert(rows.end(), row.begin(), row.end()); }
    std::vector<float> x(K);
    for (auto & v : x) v = (float) (h16) frnd();

    const uint x_off = 0, out_off = K;
    std::vector<float> arena(out_off + ROWS + 8, 0.f);
    memcpy(arena.data() + x_off, x.data(), K * 4);
    void * dW = dev_alloc(rows.size()), * dA = dev_alloc(arena.size() * 4), * dCS = dev_alloc(64), * dCTR = dev_alloc(4), * dPB = dev_alloc(4096);
    hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
    hipMemcpy(dA, arena.data(), arena.size() * 4, hipMemcpyHostToDevice);
    hipMemset(dPB, 0, 4096); hipMemset(dCS, 0, 64); hipMemset(dCTR, 0, 4);

    Seg seg; memset(&seg, 0, sizeof seg);
    seg = Seg{ 0, 0, K / 32 * 34, 8, ROWS, K, 0, x_off, -1, -1, -1, 0, out_off, 0, -1, 0, 0, 0, 0, 0 };
    seg.pad0 = pad0;
    MvArgs a; memset(&a, 0, sizeof a); a.nseg = 1; a.seg[0] = seg;
    void * dArgs = dev_alloc(sizeof a);
    hipMemcpy(dArgs, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[8] = { &dW, &dPB, &dA, &dA, &dCS, &dArgs, &dA, &dCTR };
    hipFunction_t f = fn((const void *) k_mv);

    hipMemset((char *) dA + out_off * 4, 0, ROWS * 4);
    const uint tgs = (ROWS + 4 * pad0 - 1) / (4 * pad0);
    hipModuleLaunchKernel(f, tgs, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    hipDeviceSynchronize();
    std::vector<float> got(ROWS);
    hipMemcpy(got.data(), (char *) dA + out_off * 4, ROWS * 4, hipMemcpyDeviceToHost);

    std::vector<int> qx; std::vector<double> dx;
    quant_x8(x, qx, dx);
    std::vector<double> ref(ROWS, 0), reff(ROWS, 0);
    for (uint r = 0; r < ROWS; r++) {
        const uchar * rp = rows.data() + (size_t) r * (K / 32 * 34);
        double acc = 0, accf = 0;
        for (uint b = 0; b < K / 32; b++) {
            const uchar * p = rp + b * 34;
            const double d = (double) *(const h16 *) p;
            long isum = 0;
            for (uint i = 0; i < 32; i++) isum += (long) ((const signed char *) (p + 2))[i] * qx[b * 32 + i];
            acc += d * dx[b] * (double) isum;
            for (uint i = 0; i < 32; i++) accf += d * (double) ((const signed char *) (p + 2))[i] * (double) x[b * 32 + i];
        }
        ref[r] = acc; reff[r] = accf;
    }
    char buf[128]; snprintf(buf, sizeof buf, "k_mv Q8_0 %ux%u pad0=%u", ROWS, K, pad0);
    bool ok = true;
    report(buf, rel_err(got.data(), ref.data(), ROWS), 3e-5, ok);
    double qe = 0, qs = 0;
    for (uint r = 0; r < ROWS; r++) { qe = std::max(qe, fabs(ref[r] - reff[r])); qs = std::max(qs, fabs(reff[r])); }
    printf("      int8-activation quantisation error vs fp32 x: %.2e (not a bug: the cost of sdot4)\n", qe / (qs + 1e-30));

    TimeIt tt; tt.run(f, tgs, 1, 128, args, 50);
    printf("      %.1f GB/s of Q8_0 rows, %.1f GMAC/s  (%.3f ms per %u rows x %u)\n",
           tt.gbs(rows.size()), tt.gmac((double) ROWS * K), tt.best, ROWS, K);
    hipFree(dW); hipFree(dA); hipFree(dCS); hipFree(dCTR); hipFree(dPB); hipFree(dArgs);
    return ok;
}

// ------------------------------------------------------------------------------------ k_mv, fp16 PB
// The parameter-buffer path: fp16 rows in slot 1 (PB), the dot on v_dot2_f32_f16 with the fp32
// activations rounded to fp16, as dot_f16_w does. Reference: double dot of the fp16 products.
static bool test_mv_f16(uint K, uint ROWS, uint pad0) {
    std::vector<uchar> row, rows;
    for (uint r = 0; r < ROWS; r++) { make_row(row, 1, K); rows.insert(rows.end(), row.begin(), row.end()); }
    std::vector<float> x(K);
    for (auto & v : x) v = frnd();
    const uint x_off = 0, out_off = K;
    std::vector<float> arena(out_off + ROWS + 8, 0.f);
    memcpy(arena.data() + x_off, x.data(), K * 4);
    void * dW = dev_alloc(4096), * dPB = dev_alloc(rows.size()), * dA = dev_alloc(arena.size() * 4);
    void * dCS = dev_alloc(64), * dCTR = dev_alloc(4);
    hipMemcpy(dPB, rows.data(), rows.size(), hipMemcpyHostToDevice);
    hipMemcpy(dA, arena.data(), arena.size() * 4, hipMemcpyHostToDevice);
    hipMemset(dCS, 0, 64); hipMemset(dCTR, 0, 4);
    Seg seg; memset(&seg, 0, sizeof seg);
    seg = Seg{ 0, 0, 2 * K, 1, ROWS, K, 0, x_off, -1, -1, -1, 0, out_off, 0, -1, 0, 0, 0, 0, 0 };
    seg.pad0 = pad0;
    MvArgs a; memset(&a, 0, sizeof a); a.nseg = 1; a.seg[0] = seg;
    void * dArgs = dev_alloc(sizeof a); hipMemcpy(dArgs, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[8] = { &dW, &dPB, &dA, &dA, &dCS, &dArgs, &dA, &dCTR };
    hipFunction_t f = fn((const void *) k_mv);
    hipMemset((char *) dA + out_off * 4, 0, ROWS * 4);
    const uint tgs = (ROWS + 4 * pad0 - 1) / (4 * pad0);
    hipModuleLaunchKernel(f, tgs, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    hipDeviceSynchronize();
    std::vector<float> got(ROWS);
    hipMemcpy(got.data(), (char *) dA + out_off * 4, ROWS * 4, hipMemcpyDeviceToHost);
    std::vector<double> ref(ROWS, 0);
    for (uint r = 0; r < ROWS; r++) {
        const h16 * rp = (const h16 *) (rows.data() + (size_t) r * 2 * K);
        double acc = 0;
        for (uint k = 0; k < K; k++) acc += (double) rp[k] * (double) (h16) x[k];
        ref[r] = acc;
    }
    char buf[128]; snprintf(buf, sizeof buf, "k_mv fp16 %ux%u pad0=%u", ROWS, K, pad0);
    bool ok = true;
    report(buf, rel_err(got.data(), ref.data(), ROWS), 3e-5, ok);
    TimeIt tt; tt.run(f, tgs, 1, 128, args, 50);
    printf("      %.1f GB/s of fp16 rows, %.1f GMAC/s\n", tt.gbs(rows.size()), tt.gmac((double) ROWS * K));
    hipFree(dW); hipFree(dPB); hipFree(dA); hipFree(dCS); hipFree(dCTR); hipFree(dArgs);
    return ok;
}

// ------------------------------------------------------------------------------------ k_embed, Q8_0
static bool test_embed_q8_0(uint K, uint NEMB) {
    const uint tok = NEMB - 2;
    std::vector<uchar> row, emb;
    for (uint r = 0; r < NEMB; r++) { make_row(row, 8, K); emb.insert(emb.end(), row.begin(), row.end()); }
    std::vector<float> pw(K); for (auto & v : pw) v = 0.5f + 0.5f * fabsf(frnd());
    const uint norm_off = 0, out_off = 0;
    void * dW = dev_alloc(emb.size()), * dPB = dev_alloc(K * 4 + 64), * dA = dev_alloc(8 * E * 4), * dT = dev_alloc(64);
    hipMemcpy(dW, emb.data(), emb.size(), hipMemcpyHostToDevice);
    hipMemcpy(dPB, pw.data(), K * 4, hipMemcpyHostToDevice);
    hipMemset(dA, 0, 8 * E * 4);
    int toks[2] = { (int) tok, 0 };
    hipMemcpy(dT, toks, sizeof toks, hipMemcpyHostToDevice);
    // k_embed writes A[out0 + tok*E + i] with E = 2304 values and reads 9 * 256 of them
    EmbedArgs a; memset(&a, 0, sizeof a);
    a.emb_lo = 0; a.emb_hi = 0; a.row_bytes = K / 32 * 34; a.norm_off = norm_off;
    a.out0 = 0; a.out1 = 0; a.tok_index = 0; a.ty = 8; a.eps = 1e-6f;
    void * dArgs = dev_alloc(sizeof a); hipMemcpy(dArgs, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[7] = { &dW, &dPB, &dA, &dA, &dA, &dArgs, &dT };
    hipFunction_t f = fn((const void *) k_embed);
    hipModuleLaunchKernel(f, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr);
    hipDeviceSynchronize();
    // k_embed reads row toks[tok_index + blockIdx.x] and writes A[out0 + blockIdx.x * E]: block 0 here
    std::vector<float> got(K); hipMemcpy(got.data(), (char *) dA, K * 4, hipMemcpyDeviceToHost);

    std::vector<double> y(K); deq_ref(emb.data() + (size_t) tok * (K / 32 * 34), 8, K, y.data());
    double ss = 0; for (uint i = 0; i < K; i++) ss += y[i] * y[i];
    const double r = 1.0 / sqrt(ss / E + 1e-6);
    std::vector<double> ref(K); for (uint i = 0; i < K; i++) ref[i] = y[i] * r * pw[i];
    bool ok = true;
    report("k_embed Q8_0 row", rel_err(got.data(), ref.data(), K), 3e-5, ok);
    hipFree(dW); hipFree(dPB); hipFree(dA); hipFree(dT); hipFree(dArgs);
    return ok;
}

// ------------------------------------------------------------------------------------ deq16 (prefill)
struct DeqProbeArgs { uint w_lo, w_hi, row_bytes, wtype, rows, k, src_row0, dst_stride; };
__global__ void k_deq_probe(void * __b0, void * __b1, void * __b2, void * __b3, void * __b4, void * __b5) {
    const uchar * W = (const uchar *) __b0;
    h16 * D = (h16 *) __b2;
    const DeqProbeArgs & a = *(const DeqProbeArgs *) __b5;
    const uint row = blockIdx.y;
    if (row >= a.rows) return;
    const uchar * src = W + (ulong) (a.src_row0 + row) * a.row_bytes;
    const uint k0 = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (k0 >= a.k) return;
    deq16_any(src, a.wtype, k0, D + (ulong) row * a.dst_stride + k0);
}

static bool test_deq16(uint wtype, uint K, uint ROWS) {
    std::vector<uchar> row, rows;
    const uint rb = wtype == 23 ? K / 256 * 136 : (wtype == 20 ? K / 32 * 18 : K / 32 * 34);
    for (uint r = 0; r < ROWS; r++) { make_row(row, wtype, K); rows.insert(rows.end(), row.begin(), row.end()); }
    void * dW = dev_alloc(rows.size()), * dD = dev_alloc((size_t) ROWS * K * 2);
    hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
    hipMemset(dD, 0, (size_t) ROWS * K * 2);
    DeqProbeArgs a; memset(&a, 0, sizeof a);
    a.row_bytes = rb; a.wtype = wtype; a.rows = ROWS; a.k = K; a.dst_stride = K;
    void * dArgs = dev_alloc(sizeof a); hipMemcpy(dArgs, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[6] = { &dW, &dD, &dD, &dD, &dD, &dArgs };
    hipFunction_t f = fn((const void *) k_deq_probe);
    const uint thr = 16, gx = (K / 16 + thr - 1) / thr;
    hipModuleLaunchKernel(f, gx, ROWS, 1, thr, 1, 1, 0, nullptr, args, nullptr);
    hipDeviceSynchronize();
    std::vector<h16> got((size_t) ROWS * K); hipMemcpy(got.data(), dD, (size_t) ROWS * K * 2, hipMemcpyDeviceToHost);
    double worst = 0, scale = 0;
    for (uint r = 0; r < ROWS; r++) {
        std::vector<double> y(K); deq_ref(rows.data() + (size_t) r * rb, wtype, K, y.data());
        for (uint i = 0; i < K; i++) { scale = std::max(scale, fabs(y[i])); worst = std::max(worst, fabs((double) got[(size_t) r * K + i] - y[i])); }
    }
    char buf[96]; snprintf(buf, sizeof buf, "deq16 type %u (fp16 out)", wtype);
    // fp16 rounding of the output is the only difference allowed: <= 2^-11 of the row scale
    const double rel = worst / (scale + 1e-30);
    bool ok = true;
    report(buf, rel, 1.0 / 2048.0 + 1e-6, ok);
    TimeIt tt; tt.run(f, gx, ROWS, thr, args, 20);
    printf("      %.1f GB/s of %u rows x %u (%u values)\n", tt.gbs((size_t) ROWS * K * 2), ROWS, K, ROWS * K);
    hipFree(dW); hipFree(dD); hipFree(dArgs);
    return ok;
}

// ------------------------------------------------------------------------------------ k_moe_gu
static bool test_moe_gu(uint gu_type) {
    const uint NEXP_T = 8;
    const uint rb = gu_type == 23 ? E / 256 * 136 : E / 256 * 144;
    std::vector<uchar> row, gu;
    for (uint e = 0; e < NEXP_T; e++)
        for (uint r = 0; r < 2 * FF; r++) { make_row(row, gu_type, E); gu.insert(gu.end(), row.begin(), row.end()); }
    const uint x_off = 0, sel_o = E, act_off = sel_o + 16, out_off = act_off + NEXP_T * FF, res_off = out_off + E;
    std::vector<float> arena(res_off + E, 0.f);
    for (uint i = 0; i < E; i++) arena[x_off + i] = (float) (h16) frnd();
    for (uint k = 0; k < NEXP_T; k++) { arena[sel_o + k] = (float) k; arena[sel_o + TOPK + k] = 0.125f; }
    void * dW = dev_alloc(gu.size()), * dA = dev_alloc(arena.size() * 4), * dCS = dev_alloc(E * 3 * 4), * dPB = dev_alloc(E * 16);
    hipMemcpy(dW, gu.data(), gu.size(), hipMemcpyHostToDevice);
    hipMemcpy(dA, arena.data(), arena.size() * 4, hipMemcpyHostToDevice);
    hipMemset(dCS, 0, E * 3 * 4); hipMemset(dPB, 0, E * 16);
    MoeArgs a; memset(&a, 0, sizeof a);
    a.sel_off = sel_o; a.x_off = x_off; a.act_off = act_off; a.out_off = out_off; a.res_off = (int) res_off;
    a.gu_lo = (uint) (uintptr_t) dW; a.gu_hi = (uint) ((uintptr_t) dW >> 32); a.gu_expert_bytes = 2 * FF * rb; a.gu_row_bytes = rb;
    a.gu_type = gu_type; a.dn_type = 0; a.beta = 4.0f; a.lbeta = 25.0f; a.wscale = 1.0f; a.eps = 1e-6f;
    void * dArgs = dev_alloc(sizeof a); hipMemcpy(dArgs, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[6] = { &dW, &dPB, &dA, &dA, &dCS, &dArgs };
    hipFunction_t f = fn((const void *) k_moe_gu);
    hipMemset((char *) dA + act_off * 4, 0, NEXP_T * FF * 4);
    hipModuleLaunchKernel(f, FF / 4, NEXP_T, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    hipDeviceSynchronize();
    std::vector<float> got(NEXP_T * FF); hipMemcpy(got.data(), (char *) dA + act_off * 4, NEXP_T * FF * 4, hipMemcpyDeviceToHost);

    // reference: gate/up dots in double against the same fp32 activations, SiTU in double
    std::vector<double> ref(NEXP_T * FF);
    std::vector<double> y(E), yg(E);
    for (uint k = 0; k < NEXP_T; k++) {
        const double wk = arena[sel_o + TOPK + k];
        const uchar * eb = gu.data() + (size_t) k * 2 * FF * rb;
        for (uint i = 0; i < FF; i++) {
            deq_ref(eb + (size_t) i * rb, gu_type, E, yg.data());
            deq_ref(eb + (size_t) (FF + i) * rb, gu_type, E, y.data());
            double gt = 0, up = 0;
            for (uint j = 0; j < E; j++) { gt += yg[j] * arena[x_off + j]; up += y[j] * arena[x_off + j]; }
            const double beta = 4.0, lbeta = 25.0;
            ref[k * FF + i] = beta * tanh(gt / beta) / (1.0 + exp(-gt)) * (lbeta * tanh(up / lbeta));
        }
        (void) wk;
    }
    bool ok = true;
    char buf[96]; snprintf(buf, sizeof buf, "k_moe_gu type %u (gate+up+SiTU)", gu_type);
    report(buf, rel_err(got.data(), ref.data(), NEXP_T * FF), 3e-5, ok);
    TimeIt tt; tt.run(f, FF / 4, NEXP_T, 128, args, 20);
    const size_t bytes = (size_t) NEXP_T * 2 * FF * rb;
    printf("      %.1f GB/s, %.1f GMAC/s (%.3f ms for %u experts x 2304 rows)\n", tt.gbs(bytes), tt.gmac((double) NEXP_T * 2 * FF * E), tt.best, NEXP_T);
    hipFree(dW); hipFree(dA); hipFree(dCS); hipFree(dPB); hipFree(dArgs);
    return ok;
}

// ------------------------------------------------------------------------------------ k_moe_down
static bool test_moe_down(uint dn_type, uint nr, uint pad1) {
    const uint NEXP_T = 8;
    const uint rb = dn_type == 20 ? FF / 32 * 18 : FF / 32 * 34;
    std::vector<uchar> row, dn;
    for (uint e = 0; e < NEXP_T; e++)
        for (uint r = 0; r < E; r++) { make_row(row, dn_type, FF); dn.insert(dn.end(), row.begin(), row.end()); }
    const uint x_off = 0, sel_o = E, act_off = sel_o + 16, out_off = act_off + NEXP_T * FF, res_off = out_off + E;
    std::vector<float> arena(res_off + E, 0.f);
    for (uint i = 0; i < E; i++) arena[x_off + i] = (float) (h16) frnd();
    for (uint k = 0; k < NEXP_T; k++) { arena[sel_o + k] = (float) k; arena[sel_o + TOPK + k] = 0.125f * (float) (k + 1); }
    for (uint i = 0; i < NEXP_T * FF; i++) arena[act_off + i] = (float) (h16) frnd();
    for (uint i = 0; i < E; i++) arena[res_off + i] = (float) (h16) frnd();
    std::vector<float> convw(E * 4); for (auto & v : convw) v = frnd() * 0.1f;
    std::vector<float> cs0(E * 3); for (auto & v : cs0) v = frnd() * 0.1f;
    void * dW = dev_alloc(dn.size()), * dA = dev_alloc(arena.size() * 4), * dCS = dev_alloc(E * 3 * 4), * dPB = dev_alloc(E * 16);
    hipMemcpy(dW, dn.data(), dn.size(), hipMemcpyHostToDevice);
    hipMemcpy(dA, arena.data(), arena.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dCS, cs0.data(), E * 3 * 4, hipMemcpyHostToDevice);
    hipMemcpy(dPB, convw.data(), E * 16, hipMemcpyHostToDevice);
    MoeArgs a; memset(&a, 0, sizeof a);
    a.sel_off = sel_o; a.x_off = x_off; a.act_off = act_off; a.out_off = out_off; a.res_off = (int) res_off;
    a.dn_lo = (uint) (uintptr_t) dW; a.dn_hi = (uint) ((uintptr_t) dW >> 32); a.dn_expert_bytes = E * rb; a.dn_row_bytes = rb;
    a.dn_type = dn_type; a.beta = 4.0f; a.lbeta = 25.0f; a.convw_off = 0; a.cs_off = 0; a.wscale = 1.0f; a.eps = 1e-6f;
    a.pad0 = nr; a.pad1 = pad1;
    void * dArgs = dev_alloc(sizeof a); hipMemcpy(dArgs, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[6] = { &dW, &dPB, &dA, &dA, &dCS, &dArgs };
    hipFunction_t f = fn((const void *) k_moe_down);
    hipModuleLaunchKernel(f, E / nr / 4, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    hipDeviceSynchronize();
    std::vector<float> got(E); hipMemcpy(got.data(), (char *) dA + out_off * 4, E * 4, hipMemcpyDeviceToHost);

    // IQ4_NL now runs on int8-staged activations (q8 style: d = max|x|/127 per 32 values), so the
    // reference quantizes them the same way; the distance to the fp32-activation answer is printed.
    const uint NB = TOPK * FF / 32;
    std::vector<int> qa(TOPK * FF); std::vector<double> da(NB);
    for (uint b = 0; b < NB; b++) {
        float mx = 0;
        for (uint i = 0; i < 32; i++) mx = std::max(mx, fabsf(arena[act_off + b * 32 + i]));
        const float d = mx > 0 ? mx / 127.0f : 0.0f;
        da[b] = d;
        const float inv = mx > 0 ? 127.0f / mx : 0.0f;
        for (uint i = 0; i < 32; i++) qa[b * 32 + i] = (int) lrintf(arena[act_off + b * 32 + i] * inv);
    }
    std::vector<double> ref(E), reff(E), y(FF);
    for (uint r = 0; r < E; r++) {
        double yy = 0, yyf = 0;
        for (uint k = 0; k < TOPK; k++) {
            const double wk = arena[sel_o + TOPK + k];
            const uint e = (uint) arena[sel_o + k];
            deq_ref(dn.data() + ((size_t) e * E + r) * rb, dn_type, FF, y.data());
            double dot = 0, dotf = 0;
            for (uint j = 0; j < FF; j++) {
                const uint blk = k * (FF / 32) + j / 32;
                dot += y[j] * da[blk] * (double) qa[blk * 32 + (j % 32)];
                dotf += y[j] * (double) arena[act_off + k * FF + j];
            }
            yy += wk * dot; yyf += wk * dotf;
        }
        const float * w = &convw[r * 4];
        const double conv = w[0] * cs0[r * 3] + w[1] * cs0[r * 3 + 1] + w[2] * cs0[r * 3 + 2] + w[3] * yy;
        ref[r] = arena[res_off + r] + (yy + conv) * 0.4472135954999579;
        const double convf = w[0] * cs0[r * 3] + w[1] * cs0[r * 3 + 1] + w[2] * cs0[r * 3 + 2] + w[3] * yyf;
        reff[r] = arena[res_off + r] + (yyf + convf) * 0.4472135954999579;
    }
    bool ok = true;
    char buf[96]; snprintf(buf, sizeof buf, "k_moe_down type %u rows/wave %u %s", dn_type, nr, pad1 ? "fp32-x (exact)" : "int8-x");
    report(buf, rel_err(got.data(), (pad1 ? reff : ref).data(), E), 3e-5, ok);
    if (!pad1) { double qe = 0, qs = 0;      // only meaningful when the kernel staged int8 activations
      for (uint r = 0; r < E; r++) { qe = std::max(qe, fabs(ref[r] - reff[r])); qs = std::max(qs, fabs(reff[r])); }
      printf("      int8-activation quantisation error vs fp32 activations: %.2e\n", qe / (qs + 1e-30)); }
    TimeIt tt; tt.run(f, E / nr / 4, 1, 128, args, 20);
    printf("      %.1f GB/s, %.1f GMAC/s (%.3f ms, %u experts x 2304 rows x 1152)\n", tt.gbs((size_t) NEXP_T * E * rb),
           tt.gmac((double) NEXP_T * E * FF), tt.best, NEXP_T);
    hipFree(dW); hipFree(dA); hipFree(dCS); hipFree(dPB); hipFree(dArgs);
    return ok;
}


// ================================================================================================
// int8 prefill GEMM: k_quant8 + k_gemm_q (dense) + k_moe_gemm_q (experts, gate+up and down).
// Reference: double-precision dot of the SAME quantized bytes (deq_ref) against the int8 activation
// values the quantiser produces, so a packing bug cannot hide behind a tolerance.

// quantise one [rows][k] f32 slab exactly as k_quant8 does; returns int8 codes + per-32 scales
static void quant8_ref(const std::vector<float> & x, uint rows, uint k, std::vector<signed char> & q, std::vector<float> & d) {
    q.assign((size_t) rows * k, 0); d.assign((size_t) rows * (k / 32), 0.0f);
    for (uint r = 0; r < rows; r++) for (uint b = 0; b < k / 32; b++) {
        float mx = 0;
        for (uint i = 0; i < 32; i++) mx = std::max(mx, fabsf(x[(size_t) r * k + b * 32 + i]));
        const float inv = mx > 0 ? 127.0f / mx : 0.0f;
        d[(size_t) r * (k / 32) + b] = mx > 0 ? mx / 127.0f : 0.0f;
        for (uint i = 0; i < 32; i++) q[(size_t) r * k + b * 32 + i] = (signed char) std::min(std::max((int) lrintf(x[(size_t) r * k + b * 32 + i] * inv), -127), 127);
    }
}

static bool test_gemm_q(uint wtype) {
    const uint ROWS = 128, K = 256, T = 32;
    const uint rb = wtype == 8 ? 34 * K / 32 : (wtype == 20 ? 18 * K / 32 : 136 * K / 256);
    std::vector<uchar> row, rows;
    for (uint r = 0; r < ROWS; r++) { make_row(row, wtype, K); rows.insert(rows.end(), row.begin(), row.end()); }
    std::vector<double> wd((size_t) ROWS * K);
    for (uint r = 0; r < ROWS; r++) deq_ref(rows.data() + (size_t) r * rb, wtype, K, &wd[(size_t) r * K]);
    std::vector<float> x((size_t) T * K);
    for (auto & v : x) v = frnd();
    std::vector<signed char> qx; std::vector<float> dx;
    quant8_ref(x, T, K, qx, dx);

    void * dW = dev_alloc(rows.size()), * dA = dev_alloc((size_t) (T * ROWS + 64) * 4);
    void * dQ = dev_alloc((size_t) T * K), * dQS = dev_alloc((size_t) T * (K / 32) * 4);
    void * dArg = dev_alloc(sizeof(QGemmArgs));
    hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
    hipMemcpy(dQ, qx.data(), (size_t) T * K, hipMemcpyHostToDevice);
    hipMemcpy(dQS, dx.data(), (size_t) T * (K / 32) * 4, hipMemcpyHostToDevice);
    hipMemset(dA, 0, (size_t) (T * ROWS + 64) * 4);
    QGemmArgs a = {};
    a.nseg = 1; a.t = T;
    a.seg[0] = QSeg { 0, 0, rb, wtype, ROWS, K, 0, 0, 0, 0, ROWS, 0 };
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);

    void * args[6] = { &dW, &dW, &dA, &dQ, &dQS, &dArg };
    hipModuleLaunchKernel(fn((const void *) k_gemm_q), ROWS / 64, (T + 31) / 32, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    if (hipDeviceSynchronize()) { printf("  k_gemm_q type %u: launch failed\n", wtype); return false; }
    std::vector<float> got((size_t) T * ROWS);
    hipMemcpy(got.data(), dA, got.size() * 4, hipMemcpyDeviceToHost);
    std::vector<double> ref(got.size(), 0.0);
    for (uint t = 0; t < T; t++) for (uint r = 0; r < ROWS; r++) {
        double s = 0;
        for (uint k = 0; k < K; k++) s += wd[(size_t) r * K + k] * (double) dx[(size_t) t * (K / 32) + k / 32] * (double) qx[(size_t) t * K + k];
        ref[(size_t) t * ROWS + r] = s;
    }
    bool ok = true;
    char buf[96]; snprintf(buf, sizeof buf, "k_gemm_q type %u (int8 x int8, 2 row tiles)", wtype);
    report(buf, rel_err(got.data(), ref.data(), got.size()), 3e-6, ok);
    hipFree(dW); hipFree(dA); hipFree(dQ); hipFree(dQS); hipFree(dArg);
    return ok;
}

// gate+up (situ) and down through k_moe_gemm_q, real FF/E geometry, one expert, one tile
// k_gemm_qx: the dense int8 consumer (64 rows x 64 columns per block, 2 segments, 2 column tiles of
// which the second is partial). Reference: the same double-precision dot of the quantised bytes.
static bool test_gemm_qx(uint wtype) {
    const uint K = 256, T = 96, N0 = 128, N1 = 40;
    const uint rb = wtype == 8 ? 34 * K / 32 : (wtype == 20 ? 18 * K / 32 : 136 * K / 256);
    std::vector<uchar> row, rows;
    for (uint r = 0; r < N0 + N1; r++) { make_row(row, wtype, K); rows.insert(rows.end(), row.begin(), row.end()); }
    std::vector<double> wd((size_t) (N0 + N1) * K);
    for (uint r = 0; r < N0 + N1; r++) deq_ref(rows.data() + (size_t) r * rb, wtype, K, &wd[(size_t) r * K]);
    std::vector<float> x((size_t) T * K);
    for (auto & v : x) v = frnd();
    std::vector<signed char> qx; std::vector<float> dx;
    quant8_ref(x, T, K, qx, dx);

    const uint LDO = N0;                              // seg 0 writes [tok][N0], seg 1 an N1-row slab after it
    const uint OUT = N0 * T;
    void * dW = dev_alloc(rows.size()), * dA = dev_alloc((size_t) (OUT + N1 * T + 64) * 4);
    void * dQ = dev_alloc((size_t) T * K), * dQS = dev_alloc((size_t) T * (K / 32) * 4);
    void * dArg = dev_alloc(sizeof(QxArgs));
    hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
    hipMemcpy(dQ, qx.data(), (size_t) T * K, hipMemcpyHostToDevice);
    hipMemcpy(dQS, dx.data(), (size_t) T * (K / 32) * 4, hipMemcpyHostToDevice);
    hipMemset(dA, 0, (size_t) (OUT + N1 * T + 64) * 4);
    QxArgs a = {};
    a.nseg = 2; a.t = T;
    a.seg[0] = QxSeg { 0, 0, rb, wtype, N0, K, 0, 0, LDO, 0 };
    a.seg[1] = QxSeg { (uint) ((ulong) N0 * rb), 0, rb, wtype, N1, K, 2, OUT, N1, 0 };
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);

    void * args[6] = { &dW, &dW, &dA, &dQ, &dQS, &dArg };
    hipModuleLaunchKernel(fn((const void *) k_gemm_qx), 3, (T + 63) / 64, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    if (hipDeviceSynchronize()) { printf("  k_gemm_qx type %u: launch failed\n", wtype); return false; }
    std::vector<float> got((size_t) (OUT + N1 * T));
    hipMemcpy(got.data(), dA, got.size() * 4, hipMemcpyDeviceToHost);
    std::vector<double> ref(got.size(), 0.0);
    for (uint t = 0; t < T; t++) for (uint r = 0; r < N0; r++) {
        double s = 0;
        for (uint k = 0; k < K; k++) s += wd[(size_t) r * K + k] * (double) dx[(size_t) t * (K / 32) + k / 32] * (double) qx[(size_t) t * K + k];
        ref[(size_t) t * LDO + r] = s;
    }
    for (uint t = 0; t < T; t++) for (uint r = 0; r < N1; r++) {
        double s = 0;
        for (uint k = 0; k < K; k++) s += wd[(size_t) (N0 + r) * K + k] * (double) dx[(size_t) t * (K / 32) + k / 32] * (double) qx[(size_t) t * K + k];
        ref[OUT + (size_t) t * N1 + r] = s;
    }
    bool ok = true;
    char buf[96]; snprintf(buf, sizeof buf, "k_gemm_qx type %u (int8 x int8, 3 row tiles, 2 segments)", wtype);
    report(buf, rel_err(got.data(), ref.data(), got.size()), 3e-6, ok);
    hipFree(dW); hipFree(dA); hipFree(dQ); hipFree(dQS); hipFree(dArg);
    return ok;
}

// gate+up (situ) and down through k_moe_gemm_q, real FF/E geometry, one expert, one tile
static bool test_moe_q(uint wtype, uint situ, uint cnt) {
    const uint K = situ ? E : FF, ROWS = situ ? 2 * FF : E, T = 8;
    const uint rb = wtype == 8 ? 34 * K / 32 : (wtype == 20 ? 18 * K / 32 : 136 * K / 256);
    std::vector<uchar> row, rows;
    for (uint r = 0; r < ROWS; r++) { make_row(row, wtype, K); rows.insert(rows.end(), row.begin(), row.end()); }
    std::vector<double> wd((size_t) ROWS * K);
    for (uint r = 0; r < ROWS; r++) deq_ref(rows.data() + (size_t) r * rb, wtype, K, &wd[(size_t) r * K]);
    std::vector<float> x((size_t) T * K);
    for (auto & v : x) v = frnd();
    std::vector<signed char> qx; std::vector<float> dx;
    quant8_ref(x, T, K, qx, dx);

    // arena: [ntiles | tiles | perm | out]
    const uint A_NT = 0, A_TL = 4, A_PM = 4 + 8, A_OUT = 4 + 8 + 32;
    const uint out_rows = situ ? cnt : cnt, ldo = situ ? FF : E;
    const size_t arena = A_OUT + (size_t) out_rows * ldo + 64;
    void * dW = dev_alloc(rows.size()), * dA = dev_alloc(arena * 4);
    void * dQ = dev_alloc((size_t) T * K), * dQS = dev_alloc((size_t) T * (K / 32) * 4);
    void * dArg = dev_alloc(sizeof(QMoeArgs));
    hipMemset(dA, 0, arena * 4);
    hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
    hipMemcpy(dQ, qx.data(), (size_t) T * K, hipMemcpyHostToDevice);
    hipMemcpy(dQS, dx.data(), (size_t) T * (K / 32) * 4, hipMemcpyHostToDevice);
    uint nt = 1, tl[4] = { 0, 0, cnt, 0 };
    std::vector<uint> pm(cnt);                       // one permutation entry per staged assignment
    for (uint i = 0; i < cnt; i++) pm[i] = (i * 5) % T;
    hipMemcpy((char *) dA + A_NT * 4, &nt, 4, hipMemcpyHostToDevice);
    hipMemcpy((char *) dA + A_TL * 4, tl, 16, hipMemcpyHostToDevice);
    hipMemcpy((char *) dA + A_PM * 4, pm.data(), cnt * 4, hipMemcpyHostToDevice);
    QMoeArgs a = {};
    const ulong wa = (ulong) dW;                       // the MoE kernels take the weight base as a raw address
    a.w_lo = (uint) (wa & 0xFFFFFFFFull); a.w_hi = (uint) (wa >> 32);
    a.expert_bytes = (uint) rows.size(); a.row_bytes = rb; a.wtype = wtype; a.nrows = ROWS; a.k = K;
    a.q_off = 0; a.s_off = 0; a.gather = 1; a.perm_off = A_PM; a.tiles_off = A_TL; a.ntiles_off = A_NT;
    a.out_off = A_OUT; a.ldo = ldo; a.situ = situ; a.beta = 4.0f; a.lbeta = 4.0f;
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[6] = { &dW, &dW, &dA, &dQ, &dQS, &dArg };
    const uint gx = situ ? FF / 32 : E / 64;
    printf("      [probe] type %u situ %u cnt %u gx %u K %u rows %u ldo %u arena %zu dW %zu\n",
           wtype, situ, cnt, gx, K, ROWS, ldo, arena * 4, rows.size());
    hipModuleLaunchKernel(fn((const void *) k_moe_gemm_q), gx, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    if (hipDeviceSynchronize()) { printf("  k_moe_gemm_q type %u situ %u: launch failed\n", wtype, situ); return false; }
    std::vector<float> got((size_t) cnt * ldo);
    hipMemcpy(got.data(), (char *) dA + A_OUT * 4, got.size() * 4, hipMemcpyDeviceToHost);

    auto dot = [&](uint trow, uint r) {
        double s = 0;
        for (uint k = 0; k < K; k++) s += wd[(size_t) r * K + k] * (double) dx[(size_t) trow * (K / 32) + k / 32] * (double) qx[(size_t) trow * K + k];
        return s;
    };
    auto sigm = [](double v) { return 1.0 / (1.0 + exp(-v)); };
    std::vector<double> ref(got.size(), 0.0);
    for (uint asg = 0; asg < cnt; asg++) {
        const uint trow = pm[asg];
        if (situ) {
            for (uint c = 0; c < FF; c++) {
                const double g = dot(trow, c), u = dot(trow, FF + c);
                ref[(size_t) asg * FF + c] = 4.0 * tanh(g / 4.0) * sigm(g) * (4.0 * tanh(u / 4.0));
            }
        } else {
            for (uint c = 0; c < E; c++) ref[(size_t) asg * ldo + c] = dot(trow, c);
        }
    }
    bool ok = true;
    char buf[96]; snprintf(buf, sizeof buf, "k_moe_gemm_q %s type %u (cnt %u)", situ ? "gate+up+SiTU" : "down", wtype, cnt);
    // The gate dot cancels: 72 block-scaled terms with partial sums ~1e2 add up to O(1), so the
    // kernel's fp32 reassociation moves it by a few 1e-4 absolute, and the SiTU epilogue then runs
    // in fp32. The int8 factorization itself is exact -- the block-term double reference matches
    // this per-element double to 2e-13 -- so the GPU result cannot be pinned tighter than this; it
    // measured 4.2e-5 at cnt 32. The fp16 SiTU kernel uses the same 5e-4. Down has neither the
    // cancellation nor SiTU and stays at 3e-6 (measured 1.2e-7).
    report(buf, rel_err(got.data(), ref.data(), got.size()), situ ? 5e-4 : 3e-6, ok);
    hipFree(dW); hipFree(dA); hipFree(dQ); hipFree(dQS); hipFree(dArg);
    return ok;
}


// --------------------------------------------------------------------------------- k_moe_down_q (int8)
// The int8 down consumer at k_moe_down_p's geometry. Its block sums, k order and per-block fold are the
// ones k_moe_gemm_q8 already runs with situ = 0, so the two must agree exactly on the same bytes and
// the same tile; that equality is the test, and test_moe_q(20, 0, ...) is what pins the int8
// factorisation to the double reference.
static bool test_down_q(uint cnt) {
    const uint K = FF, ROWS = E, T = 64;
    const uint rb = 18 * K / 32;
    std::vector<uchar> row, rows;
    for (uint r = 0; r < ROWS; r++) { make_row(row, 20, K); rows.insert(rows.end(), row.begin(), row.end()); }
    std::vector<float> x((size_t) T * K);
    for (auto & v : x) v = frnd();

    // arena: [ntiles | tiles | x | out_q8 | out_dq]
    const uint A_NT = 0, A_TL = 4, A_X = 4 + 8;
    const uint A_O1 = A_X + T * K, A_O2 = A_O1 + cnt * ROWS;
    const size_t arena = (size_t) A_O2 + (size_t) cnt * ROWS + 64;
    void * dW = dev_alloc(rows.size()), * dA = dev_alloc(arena * 4), * dArg = dev_alloc(sizeof(MoeGemmArgs));
    hipMemset(dA, 0, arena * 4);
    hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
    hipMemcpy((char *) dA + A_X * 4, x.data(), x.size() * 4, hipMemcpyHostToDevice);
    uint nt = 1, tl[4] = { 0, 0, cnt, 0 };
    hipMemcpy((char *) dA + A_NT * 4, &nt, 4, hipMemcpyHostToDevice);
    hipMemcpy((char *) dA + A_TL * 4, tl, 16, hipMemcpyHostToDevice);
    MoeGemmArgs a = {};
    const ulong wa = (ulong) dW;
    a.w_lo = (uint) (wa & 0xFFFFFFFFull); a.w_hi = (uint) (wa >> 32);
    a.expert_bytes = (uint) rows.size(); a.row_bytes = rb; a.wtype = 20; a.nrows = ROWS; a.K = K;
    a.x_off = A_X; a.gather = 0; a.perm_off = 0; a.tiles_off = A_TL; a.ntiles_off = A_NT;
    a.out_off = A_O1; a.ldo = ROWS; a.situ = 0; a.pad = 0;
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[6] = { &dW, &dW, &dA, &dA, &dA, &dArg };
    hipModuleLaunchKernel(fn((const void *) k_moe_gemm_q8), ROWS / 128, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    a.out_off = A_O2;
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    hipModuleLaunchKernel(fn((const void *) k_moe_down_q), ROWS / DQROW, 1, 1, DQPT, 1, 1, 0, nullptr, args, nullptr);
    if (hipDeviceSynchronize()) { printf("  k_moe_down_q: launch failed\n"); return false; }
    std::vector<float> o1((size_t) cnt * ROWS), o2((size_t) cnt * ROWS);
    hipMemcpy(o1.data(), (char *) dA + A_O1 * 4, o1.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(o2.data(), (char *) dA + A_O2 * 4, o2.size() * 4, hipMemcpyDeviceToHost);
    double md = 0;
    for (size_t i = 0; i < o1.size(); i++) md = std::max(md, (double) fabs(o2[i] - o1[i]));

    const bool eq = md == 0.0;
    char buf[96]; snprintf(buf, sizeof buf, "k_moe_down_q == k_moe_gemm_q8 down (cnt %u)", cnt);
    printf("  %-38s max|diff| = %.2e  %s\n", buf, md, eq ? "ok" : "MISMATCH");
    TimeIt t; t.run(fn((const void *) k_moe_down_q), ROWS / DQROW, 1, 256, args, 100);
    printf("      %.1f GMAC/s (%.3f ms, %u x %u x %u)\n", t.gmac((double) cnt * ROWS * K), t.best, cnt, ROWS, K);
    hipFree(dW); hipFree(dA); hipFree(dArg);
    return eq;
}

// ---------------------------------------------------------------------------------------------------
// fp16 prefill GEMM (k_gemm_p / k_moe_gemm_p): the prefillbench-scheduled consumer. Reference, as
// everywhere here, is a double-precision dot of the SAME quantized bytes; the operands are the fp16
// values the tile actually stages, so fp16 rounding of either operand cannot hide behind the tolerance
// and only the fp32 reassociation of the dot remains.


// deq16's own values: the fp16 GEMM consumes what deq16 writes, so its reference must be deq16's exact
// arithmetic, not the double-precision dequantisation (IQ4_XS rounds the effective block scale to fp16
// before the multiply, which is 3e-4 of a weight and would otherwise read as a kernel error).
static inline float as_type_f32(uint u) { float f; memcpy(&f, &u, 4); return f; }
static void deq16_ref(const uchar * row, uint wtype, uint k, double * y) {
    for (uint i = 0; i < k; i++) {
        double v = 0;
        if (wtype == 8) {
            const uchar * p = row + (i / 32) * 34;
            const float d = (float) *(const h16 *) p;
            v = (double) (h16) ((float) ((const signed char *) (p + 2))[i % 32] * d);
        } else if (wtype == 20) {
            const uchar * p = row + (i / 32) * 18;
            const float d = (float) *(const h16 *) p;
            const uint j = i % 32;
            const int code = j < 16 ? KVT[p[2 + j] & 15] : KVT[p[2 + j - 16] >> 4];
            v = (double) (h16) ((float) code * d);
        } else if (wtype == 1) {
            v = (double) *(const h16 *) (row + 2 * i);
        } else if (wtype == 30) {
            const float f = as_type_f32((uint) ((const ushort *) row)[i] << 16);
            v = (double) (h16) f;
        } else if (wtype == 23) {
            const uchar * p = row + (i / 256) * 136;
            const float d = (float) *(const h16 *) p;
            const uint sh = *(const ushort *) (p + 2), ib = (i % 256) / 32;
            const int ls = (int) (((p[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3u) << 4));
            const float df = (float) (h16) (d * (float) (ls - 32));
            const uint j = i % 32;
            const int code = j < 16 ? KVT[p[8 + 16 * ib + j] & 15] : KVT[p[8 + 16 * ib + j - 16] >> 4];
            v = (double) (h16) ((float) code * df);
        }
        y[i] = v;
    }
}

static uint rb_of(uint wtype, uint k) { return wtype == 1 ? 2 * k : (wtype == 8 ? 34 * k / 32 : (wtype == 20 ? 18 * k / 32 : 136 * k / 256)); }

static bool test_gemm_p(uint wtype, uint K, uint T, uint ROWS, uint nseg2) {
    const uint rb = rb_of(wtype, K);
    std::vector<uchar> row, rows;
    const uint ROWS_ALL = ROWS + nseg2;
    for (uint r = 0; r < ROWS_ALL; r++) { make_row(row, wtype, K); rows.insert(rows.end(), row.begin(), row.end()); }
    std::vector<double> wd((size_t) ROWS_ALL * K);
    for (uint r = 0; r < ROWS_ALL; r++) {
        deq16_ref(rows.data() + (size_t) r * rb, wtype, K, &wd[(size_t) r * K]);
    }
    std::vector<float> x((size_t) T * K);
    for (auto & v : x) v = frnd();
    const uint A_X = 0, A_OUT = (uint) ((T * K + 63) & ~63u);
    const size_t arena = A_OUT + (size_t) T * ROWS_ALL + 64;
    std::vector<float> host(arena, 0.0f);
    memcpy(host.data() + A_X, x.data(), x.size() * 4);
    void * dW = dev_alloc(rows.size()), * dA = dev_alloc(arena * 4), * dArg = dev_alloc(sizeof(GemmArgs));
    hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
    GemmArgs a = {};
    a.nseg = nseg2 ? 2 : 1; a.T = T;
    a.seg[0] = GSeg{ 0, 0, rb, wtype, ROWS, K, 0, A_X, A_OUT, ROWS_ALL, 0, 0 };
    if (nseg2) a.seg[1] = GSeg{ ROWS * rb, 0, rb, wtype, nseg2, K, (ROWS + 127) / 128, A_X, A_OUT + ROWS, ROWS_ALL, 0, 0 };
    hipMemcpy(dA, host.data(), arena * 4, hipMemcpyHostToDevice);
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[6] = { &dW, &dW, &dA, &dA, &dA, &dArg };
    const uint gx = (ROWS + nseg2 + 127) / 128, gy = (T + 31) / 32;
    TimeIt tt;
    tt.run(fn((const void *) k_gemm_p), gx, gy, 128, args, 20);
    if (hipDeviceSynchronize()) { printf("  k_gemm_p type %u: launch failed\n", wtype); return false; }
    hipMemcpy(host.data(), dA, arena * 4, hipMemcpyDeviceToHost);
    std::vector<double> ref((size_t) T * ROWS_ALL, 0.0);
    for (uint t = 0; t < T; t++) for (uint r = 0; r < ROWS_ALL; r++) {
        double s = 0;
        for (uint k = 0; k < K; k++) s += wd[(size_t) r * K + k] * (double) (h16) x[(size_t) t * K + k];
        ref[(size_t) t * ROWS_ALL + r] = s;
    }
    bool ok = true;
    char buf[96]; snprintf(buf, sizeof buf, "k_gemm_p type %u K %u T %u rows %u+%u", wtype, K, T, ROWS, nseg2);
    report(buf, rel_err(host.data() + A_OUT, ref.data(), ref.size()), 3e-5, ok);
    if (!ok) {
        int shown = 0;
        for (uint t = 0; t < T && shown < 8; t++) for (uint r = 0; r < ROWS_ALL && shown < 8; r++) {
            const double gv = host[(size_t) A_OUT + (size_t) t * ROWS_ALL + r], rv = ref[(size_t) t * ROWS_ALL + r];
            if (fabs(gv - rv) > 1e-3 * fabs(rv) + 1e-6) { printf("      [t %u r %u] got %.6f ref %.6f\n", t, r, gv, rv); shown++; }
        }
    }
    printf("      %.1f GMAC/s  (%.3f ms for %ux%ux%u)\n",
           tt.gmac((double) T * (ROWS + nseg2) * K), tt.best, ROWS_ALL, K, T);
    hipFree(dW); hipFree(dA); hipFree(dArg);
    return ok;
}

// gate+up (situ) and down through k_moe_gemm_p: one expert, one tile list entry, real FF/E geometry
static bool test_moe_p(uint wtype, uint situ, uint cnt, uint legacy) {
    const uint K = situ ? E : FF, ROWS = situ ? 2 * FF : E, T = 8;
    const uint rb = rb_of(wtype, K);
    std::vector<uchar> row, rows;
    for (uint r = 0; r < ROWS; r++) { make_row(row, wtype, K); rows.insert(rows.end(), row.begin(), row.end()); }
    std::vector<double> wd((size_t) ROWS * K);
    for (uint r = 0; r < ROWS; r++) {
        deq16_ref(rows.data() + (size_t) r * rb, wtype, K, &wd[(size_t) r * K]);
    }
    std::vector<float> x((size_t) T * K);
    for (auto & v : x) v = frnd();
    const uint A_NT = 0, A_TL = 4, A_PM = 4 + 8, A_X = 4 + 8 + 32, A_OUT = A_X + T * K;
    const uint ldo = situ ? FF : E;
    const size_t arena = A_OUT + (size_t) cnt * ldo + 64;
    std::vector<float> host(arena, 0.0f);
    memcpy(host.data() + A_X, x.data(), x.size() * 4);
    std::vector<uint> pm(cnt);
    for (uint i = 0; i < cnt; i++) pm[i] = (i * 5) % T;
    uint nt[2] = { 1, 0 }, tl[4] = { 0, 0, cnt, 0 };   // k_moe_gemm / k_moe_gemm_p both read [ntiles_off] as the count

    memcpy(host.data() + A_NT, nt, 8);
    memcpy(host.data() + A_TL, tl, 16);
    memcpy(host.data() + A_PM, pm.data(), cnt * 4);
    void * dW = dev_alloc(rows.size()), * dA = dev_alloc(arena * 4), * dArg = dev_alloc(sizeof(MoeGemmArgs));
    hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
    hipMemcpy(dA, host.data(), arena * 4, hipMemcpyHostToDevice);
    MoeGemmArgs a = {};
    const ulong wa = (ulong) dW;
    a.w_lo = (uint) (wa & 0xFFFFFFFFull); a.w_hi = (uint) (wa >> 32);
    a.expert_bytes = (uint) rows.size(); a.row_bytes = rb; a.wtype = wtype; a.nrows = ROWS; a.K = K; a.x_off = A_X;
    a.gather = 1; a.perm_off = A_PM; a.tiles_off = A_TL; a.ntiles_off = A_NT;
    a.out_off = A_OUT; a.ldo = ldo; a.situ = situ; a.beta = 4.0f; a.lbeta = 4.0f;
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[6] = { &dW, &dW, &dA, &dA, &dA, &dArg };
    const uint gx = legacy ? (situ ? FF / 32 : E / 64) : (situ ? FF / 64 : E / 128);
    TimeIt tt;
    tt.run(fn(legacy ? (const void *) k_moe_gemm : (const void *) k_moe_gemm_p), gx, 1, 128, args, 20);
    if (hipDeviceSynchronize()) { printf("  k_moe_gemm_p type %u situ %u: launch failed\n", wtype, situ); return false; }
    hipMemcpy(host.data(), dA, arena * 4, hipMemcpyDeviceToHost);

    auto dot = [&](uint trow, uint r) {
        double s = 0;
        for (uint k = 0; k < K; k++) s += wd[(size_t) r * K + k] * (double) (h16) x[(size_t) trow * K + k];
        return s;
    };
    auto sigmd = [](double v) { return 1.0 / (1.0 + exp(-v)); };
    std::vector<double> ref((size_t) cnt * ldo, 0.0);
    for (uint asg = 0; asg < cnt; asg++) {
        const uint trow = pm[asg];
        if (situ) {
            for (uint c = 0; c < FF; c++) {
                const double g = dot(trow, c), u = dot(trow, FF + c);
                ref[(size_t) asg * FF + c] = 4.0 * tanh(g / 4.0) * sigmd(g) * (4.0 * tanh(u / 4.0));
            }
        } else for (uint c = 0; c < E; c++) ref[(size_t) asg * ldo + c] = dot(trow, c);
    }
    bool ok = true;
    char buf[96]; snprintf(buf, sizeof buf, "%s %s type %u (cnt %u)", legacy ? "k_moe_gemm(legacy)" : "k_moe_gemm_p",
                           situ ? "gate+up+SiTU" : "down", wtype, cnt);
    // the SiTU epilogue evaluates tanh/sigm in fp32 on an fp32 accumulator, which departs from the
    // double reference by ~1e-4 (the legacy kernel does the same: 6.2e-5 on this tile), so the
    // tolerances differ. The dots themselves are exact to ~1e-6 either way.
    report(buf, rel_err(host.data() + A_OUT, ref.data(), ref.size()), situ ? 5e-4 : 3e-5, ok);
    if (!ok) {
        int shown = 0;
        for (uint asg = 0; asg < cnt && shown < 6; asg++) for (uint c = 0; c < ldo && shown < 6; c++) {
            const double gv = host[(size_t) A_OUT + (size_t) asg * ldo + c], rv = ref[(size_t) asg * ldo + c];
            if (fabs(gv - rv) > 1e-3 * fabs(rv) + 1e-6) { printf("      [asg %u c %u] got %.6f ref %.6f\n", asg, c, gv, rv); shown++; }
        }
    }
    printf("      %.1f GMAC/s  (%.3f ms, %u x %u x %u)\n", tt.gmac((double) cnt * ROWS * K), tt.best, ROWS, K, cnt);
    hipFree(dW); hipFree(dA); hipFree(dArg);
    return ok;
}


// k_moe_down_p (256 rows, KC 48, no SiTU scratch) against k_moe_gemm_p (128 rows, KC 64): the down
// GEMM the engine now dispatches, on tiny buffers, both against a double-precision reference of the
// same bytes and against each other. The arithmetic is the same deq16 + fdot2 in the same k order, so
// the two kernels must agree bit for bit; the fp64 column shows both are right.
static bool test_down_p(uint wtype, uint cnt) {
    const uint K = FF, ROWS = E, T = 8;
    const uint rb = rb_of(wtype, K);
    std::vector<uchar> row, rows;
    for (uint r = 0; r < ROWS; r++) { make_row(row, wtype, K); rows.insert(rows.end(), row.begin(), row.end()); }
    std::vector<double> wd((size_t) ROWS * K);
    for (uint r = 0; r < ROWS; r++) deq16_ref(rows.data() + (size_t) r * rb, wtype, K, &wd[(size_t) r * K]);
    std::vector<float> x((size_t) T * K);
    for (auto & v : x) v = frnd();
    const uint A_NT = 0, A_TL = 4, A_PM = 4 + 8, A_X = 4 + 8 + 32;
    const uint A_SH = A_X + T * K;                       // the staged fp16 slab (pad = 1)
    const uint A_OUT = (A_SH + (T * K + 1) / 2 + 3) & ~3u;
    const uint A_OUT2 = A_OUT + (size_t) cnt * ROWS;
    const size_t arena = A_OUT2 + (size_t) cnt * ROWS + 64;
    std::vector<float> host(arena, 0.0f);
    memcpy(host.data() + A_X, x.data(), x.size() * 4);
    { h16 * sh = (h16 *) &host[A_SH]; for (uint i = 0; i < T * K; i++) sh[i] = (h16) x[i]; }
    std::vector<uint> pm(cnt);
    for (uint i = 0; i < cnt; i++) pm[i] = (i * 3) % T;
    uint nt[2] = { 1, 0 }, tl[4] = { 0, 0, cnt, 0 };
    memcpy(host.data() + A_NT, nt, 8);
    memcpy(host.data() + A_TL, tl, 16);
    memcpy(host.data() + A_PM, pm.data(), cnt * 4);
    void * dW = dev_alloc(rows.size()), * dA = dev_alloc(arena * 4), * dArg = dev_alloc(sizeof(MoeGemmArgs));
    hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
    hipMemcpy(dA, host.data(), arena * 4, hipMemcpyHostToDevice);
    MoeGemmArgs a = {};
    const ulong wa = (ulong) dW;
    a.w_lo = (uint) (wa & 0xFFFFFFFFull); a.w_hi = (uint) (wa >> 32);
    a.expert_bytes = (uint) rows.size(); a.row_bytes = rb; a.wtype = wtype; a.nrows = ROWS; a.K = K; a.x_off = A_X;
    a.gather = 1; a.perm_off = A_PM; a.tiles_off = A_TL; a.ntiles_off = A_NT;
    a.ldo = ROWS; a.situ = 0; a.pad = A_SH + 1;
    void * args[6] = { &dW, &dW, &dA, &dA, &dA, &dArg };
    a.out_off = A_OUT; hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    hipModuleLaunchKernel(fn((const void *) k_moe_gemm_p), ROWS / 128, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    if (hipDeviceSynchronize()) { printf("  k_moe_gemm_p: launch failed\n"); return false; }
    a.out_off = A_OUT2; hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    hipModuleLaunchKernel(fn((const void *) k_moe_down_p), ROWS / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr);
    if (hipDeviceSynchronize()) { printf("  k_moe_down_p: launch failed\n"); return false; }
    hipMemcpy(host.data(), dA, arena * 4, hipMemcpyDeviceToHost);
    std::vector<double> ref((size_t) cnt * ROWS, 0.0);
    for (uint asg = 0; asg < cnt; asg++) {
        const uint trow = pm[asg];
        for (uint r = 0; r < ROWS; r++) {
            double s = 0;
            for (uint k = 0; k < K; k++) s += wd[(size_t) r * K + k] * (double) (h16) x[(size_t) trow * K + k];
            ref[(size_t) asg * ROWS + r] = s;
        }
    }
    bool ok = true;
    char buf[112]; snprintf(buf, sizeof buf, "k_moe_down_p vs k_moe_gemm_p type %u (cnt %u)", wtype, cnt);
    report(buf, rel_err(host.data() + A_OUT2, ref.data(), ref.size()), 3e-5, ok);
    double worst = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        const double d = fabs((double) host[A_OUT2 + i] - (double) host[A_OUT + i]) / (fabs((double) ref[i]) + 1e-9);
        if (d > worst) worst = d;
    }
    report("  both kernels identical          ", worst, 1e-9, ok);
    hipFree(dW); hipFree(dA); hipFree(dArg);
    return ok;
}

// the real dense segment list of a layer (q/gate/k/v/rel/sink row counts, K = E): six segments in one
// dispatch, rows 3072/3072/1024/1024/384/24, i.e. two row tiles, two, two, six and one
static bool test_gemm_p6(uint wtype) {
    const uint K = E;
    const uint rows[6] = { 3072, 3072, 1024, 1024, 384, 24 };
    const uint T = 32;
    const uint rb = rb_of(wtype, K);
    std::vector<uchar> row, all;
    uint total = 0;
    for (int s = 0; s < 6; s++) { for (uint r = 0; r < rows[s]; r++) { make_row(row, wtype, K); all.insert(all.end(), row.begin(), row.end()); } total += rows[s]; }
    std::vector<double> wd((size_t) total * K);
    for (uint r = 0; r < total; r++) deq16_ref(all.data() + (size_t) r * rb, wtype, K, &wd[(size_t) r * K]);
    std::vector<float> x((size_t) T * K);
    for (auto & v : x) v = frnd();
    // each segment owns a [T][rows_s] block; lay them out one after another
    uint off = 0; std::vector<uint> out_off(6), out_col(6);
    const uint A_X = 0;
    for (int s = 0; s < 6; s++) { out_off[s] = (uint) ((T * K + 63) & ~63u) + off; out_col[s] = off; off += T * rows[s]; }
    const size_t arena = (size_t) ((T * K + 63) & ~63u) + off + 64;
    std::vector<float> host(arena, 0.0f);
    memcpy(host.data() + A_X, x.data(), x.size() * 4);
    void * dW = dev_alloc(all.size()), * dA = dev_alloc(arena * 4), * dArg = dev_alloc(sizeof(GemmArgs));
    hipMemcpy(dW, all.data(), all.size(), hipMemcpyHostToDevice);
    hipMemcpy(dA, host.data(), arena * 4, hipMemcpyHostToDevice);
    GemmArgs a = {};
    a.nseg = 6; a.T = T;
    uint wo = 0, tiles = 0;
    for (int s = 0; s < 6; s++) {
        a.seg[s] = GSeg{ wo, 0, rb, wtype, rows[s], K, tiles, A_X, out_off[s], rows[s], 0, 0 };
        wo += rows[s] * rb; tiles += (rows[s] + 127) / 128;
    }
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[6] = { &dW, &dW, &dA, &dA, &dA, &dArg };
    hipModuleLaunchKernel(fn((const void *) k_gemm_p), tiles, (T + 31) / 32, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    if (hipDeviceSynchronize()) { printf("  k_gemm_p6: launch failed\n"); return false; }
    hipMemcpy(host.data(), dA, arena * 4, hipMemcpyDeviceToHost);
    std::vector<float> got((size_t) total * T, 0.0f); std::vector<double> ref((size_t) total * T, 0.0);
    uint base = 0;
    for (int s = 0; s < 6; s++) {
        for (uint t = 0; t < T; t++) for (uint r = 0; r < rows[s]; r++) {
            got[(size_t) (base + r) * T + t] = host[(size_t) out_off[s] + (size_t) t * rows[s] + r];
            double acc = 0;
            for (uint k = 0; k < K; k++) acc += wd[(size_t) (base + r) * K + k] * (double) (h16) x[(size_t) t * K + k];
            ref[(size_t) (base + r) * T + t] = acc;
        }
        base += rows[s];
    }
    bool ok = true;
    char buf[96]; snprintf(buf, sizeof buf, "k_gemm_p real qkv list type %u (3072/3072/1024/1024/384/24)", wtype);
    report(buf, rel_err(got.data(), ref.data(), got.size()), 3e-5, ok);
    hipFree(dW); hipFree(dA); hipFree(dArg);
    return ok;
}



// the in-staging int8 (MMQ) gate+up consumer: reference is the double dot of the same quantized bytes against
// the int8 activations the staging produces (quant8_ref), with the SiTU epilogue, same as the parked path's test
static bool test_moe_q8(uint wtype, uint cnt) {
    const uint K = E, ROWS = 2 * FF, T = 8;
    const uint rb = rb_of(wtype, K);
    std::vector<uchar> row, rows;
    for (uint r = 0; r < ROWS; r++) { make_row(row, wtype, K); rows.insert(rows.end(), row.begin(), row.end()); }
    std::vector<double> wd((size_t) ROWS * K);
    for (uint r = 0; r < ROWS; r++) deq_ref(rows.data() + (size_t) r * rb, wtype, K, &wd[(size_t) r * K]);
    std::vector<float> x((size_t) T * K);
    for (auto & v : x) v = frnd();
    std::vector<signed char> qx; std::vector<float> dx;
    quant8_ref(x, T, K, qx, dx);
    const uint A_NT = 0, A_TL = 4, A_PM = 4 + 8;
    const uint A_X = A_PM + cnt, A_OUT = A_X + T * K;
    const size_t arena = A_OUT + (size_t) cnt * FF + 64;
    std::vector<float> host(arena, 0.0f);
    memcpy(host.data() + A_X, x.data(), x.size() * 4);
    std::vector<uint> pm(cnt);
    for (uint i = 0; i < cnt; i++) pm[i] = (i * 5) % T;
    uint nt[2] = { 1, 0 }, tl[4] = { 0, 0, cnt, 0 };
    memcpy(host.data() + A_NT, nt, 8);
    memcpy(host.data() + A_TL, tl, 16);
    memcpy(host.data() + A_PM, pm.data(), cnt * 4);
    void * dW = dev_alloc(rows.size()), * dA = dev_alloc(arena * 4), * dArg = dev_alloc(sizeof(MoeGemmArgs));
    hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
    hipMemcpy(dA, host.data(), arena * 4, hipMemcpyHostToDevice);
    MoeGemmArgs a = {};
    const ulong wa = (ulong) dW;
    a.w_lo = (uint) (wa & 0xFFFFFFFFull); a.w_hi = (uint) (wa >> 32);
    a.expert_bytes = (uint) rows.size(); a.row_bytes = rb; a.wtype = wtype; a.nrows = ROWS; a.K = K; a.x_off = A_X;
    a.gather = 1; a.perm_off = A_PM; a.tiles_off = A_TL; a.ntiles_off = A_NT;
    a.out_off = A_OUT; a.ldo = FF; a.situ = 1; a.beta = 4.0f; a.lbeta = 4.0f;
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[6] = { &dW, &dW, &dA, &dA, &dA, &dArg };
    hipModuleLaunchKernel(fn((const void *) k_moe_gemm_q8), FF / 64, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    if (hipDeviceSynchronize()) { printf("  k_moe_gemm_q8: launch failed\n"); return false; }
    hipMemcpy(host.data(), dA, arena * 4, hipMemcpyDeviceToHost);
    auto dot = [&](uint trow, uint r) {
        double s = 0;
        for (uint k = 0; k < K; k++) s += wd[(size_t) r * K + k] * (double) dx[(size_t) trow * (K / 32) + k / 32] * (double) qx[(size_t) trow * K + k];
        return s;
    };
    auto sigmd = [](double v) { return 1.0 / (1.0 + exp(-v)); };
    std::vector<double> ref((size_t) cnt * FF, 0.0);
    for (uint asg = 0; asg < cnt; asg++) {
        const uint trow = pm[asg];
        for (uint c = 0; c < FF; c++) {
            const double g = dot(trow, c), u = dot(trow, FF + c);
            ref[(size_t) asg * FF + c] = 4.0 * tanh(g / 4.0) * sigmd(g) * (4.0 * tanh(u / 4.0));
        }
    }
    bool ok = true;
    char buf[96]; snprintf(buf, sizeof buf, "k_moe_gemm_q8 gate+up+SiTU type %u (cnt %u)", wtype, cnt);
    report(buf, rel_err(host.data() + A_OUT, ref.data(), ref.size()), 5e-3, ok);
    hipFree(dW); hipFree(dA); hipFree(dArg);
    return ok;
}

// k_moe_gemm_q10 consumes a 64-assignment tile of one expert (the engine runs the routing with tile = 64
// for it). Reference is the same double dot of the quantized bytes as test_moe_q8; tile 1 starts an expert
// of its own, as the routing emits after a run ends, so the expert offset is covered too.
static bool test_moe_q10(uint wtype, uint cnt0, uint cnt1) {
    const uint K = E, ROWS = 2 * FF, T = 8, NE = 2;
    const uint rb = rb_of(wtype, K);
    std::vector<uchar> row, rows;
    for (uint e = 0; e < NE; e++) for (uint r = 0; r < ROWS; r++) { make_row(row, wtype, K); rows.insert(rows.end(), row.begin(), row.end()); }
    std::vector<double> wd((size_t) NE * ROWS * K);
    for (uint e = 0; e < NE; e++) for (uint r = 0; r < ROWS; r++)
        deq_ref(rows.data() + ((size_t) e * ROWS + r) * rb, wtype, K, &wd[((size_t) e * ROWS + r) * K]);
    std::vector<float> x((size_t) T * K);
    for (auto & v : x) v = frnd();
    std::vector<signed char> qx; std::vector<float> dx;
    quant8_ref(x, T, K, qx, dx);
    const uint nt = cnt1 ? 2 : 1, total = cnt0 + cnt1;
    const uint A_NT = 0, A_TL = 4, A_PM = 4 + 8;
    const uint A_X = A_PM + total, A_OUT = A_X + T * K;
    const size_t arena = A_OUT + (size_t) total * FF + 64;
    std::vector<float> host(arena, 0.0f);
    memcpy(host.data() + A_X, x.data(), x.size() * 4);
    std::vector<uint> pm(total);
    for (uint i = 0; i < total; i++) pm[i] = (i * 5) % T;
    uint nts[2] = { nt, 0 }, tl[8] = { 0, 0, cnt0, 0, 1, cnt0, cnt1, 0 };
    memcpy(host.data() + A_NT, nts, 8);
    memcpy(host.data() + A_TL, tl, nt * 16);
    memcpy(host.data() + A_PM, pm.data(), total * 4);
    void * dW = dev_alloc(rows.size()), * dA = dev_alloc(arena * 4), * dArg = dev_alloc(sizeof(MoeGemmArgs));
    hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
    hipMemcpy(dA, host.data(), arena * 4, hipMemcpyHostToDevice);
    MoeGemmArgs a = {};
    const ulong wa = (ulong) dW;
    a.w_lo = (uint) wa; a.w_hi = (uint) (wa >> 32);
    a.expert_bytes = ROWS * rb; a.row_bytes = rb; a.wtype = wtype; a.nrows = ROWS; a.K = K; a.x_off = A_X;
    a.gather = 1; a.perm_off = A_PM; a.tiles_off = A_TL; a.ntiles_off = A_NT;
    a.out_off = A_OUT; a.ldo = FF; a.situ = 1; a.beta = 4.0f; a.lbeta = 4.0f;
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[6] = { &dW, &dW, &dA, &dA, &dA, &dArg };
    hipModuleLaunchKernel(fn((const void *) k_moe_gemm_q10), FF / 64, nt, 1, 256, 1, 1, 0, nullptr, args, nullptr);
    if (hipDeviceSynchronize()) { printf("  k_moe_gemm_q10: launch failed\n"); return false; }
    hipMemcpy(host.data(), dA, arena * 4, hipMemcpyDeviceToHost);
    auto dot = [&](uint trow, uint r, uint e) {
        double s = 0;
        for (uint k = 0; k < K; k++) s += wd[((size_t) e * ROWS + r) * K + k] * (double) dx[(size_t) trow * (K / 32) + k / 32] * (double) qx[(size_t) trow * K + k];
        return s;
    };
    auto sigmd = [](double v) { return 1.0 / (1.0 + exp(-v)); };
    std::vector<double> ref((size_t) total * FF, 0.0);
    for (uint tile = 0; tile < nt; tile++) {
        const uint e = tl[tile * 4], as0 = tl[tile * 4 + 1], c = tl[tile * 4 + 2];
        for (uint asg = 0; asg < c; asg++) {
            const uint trow = pm[as0 + asg];
            for (uint col = 0; col < FF; col++) {
                const double g = dot(trow, col, e), u = dot(trow, FF + col, e);
                ref[(size_t) (as0 + asg) * FF + col] = 4.0 * tanh(g / 4.0) * sigmd(g) * (4.0 * tanh(u / 4.0));
            }
        }
    }
    bool ok = true;
    char buf[96]; snprintf(buf, sizeof buf, "k_moe_gemm_q10 gate+up+SiTU type %u (cnt %u+%u)", wtype, cnt0, cnt1);
    report(buf, rel_err(host.data() + A_OUT, ref.data(), ref.size()), 5e-3, ok);
    hipFree(dW); hipFree(dA); hipFree(dArg);
    return ok;
}

// Multi-input QxSeg (per-segment q_off/s_off) + live-col k_gemm_qx + bit-exact k_gemm_qx32
static bool test_gemm_qx_multi_qx32(uint wtype, uint T) {
    const uint K = E, N0 = 128, N1 = 96, LDO = N0 + 16;
    const uint rb = rb_of(wtype, K);
    std::vector<uchar> row, rows;
    for (uint r = 0; r < N0 + N1; r++) { make_row(row, wtype, K); rows.insert(rows.end(), row.begin(), row.end()); }
    std::vector<double> wd((size_t)(N0 + N1) * K);
    for (uint r = 0; r < N0 + N1; r++) deq_ref(rows.data() + (size_t)r * rb, wtype, K, &wd[(size_t)r * K]);

    std::vector<float> x0((size_t)T * K), x1((size_t)T * K);
    for (auto & v : x0) v = frnd();
    for (auto & v : x1) v = frnd();
    std::vector<signed char> q0, q1; std::vector<float> d0, d1;
    quant8_ref(x0, T, K, q0, d0);
    quant8_ref(x1, T, K, q1, d1);

    const uint qb = ((T * K + 63u) / 64u) * 64u;
    const uint sf = ((T * (K / 32u) + 15u) / 16u) * 16u;
    std::vector<signed char> qall(2 * qb, 0);
    std::vector<float> dall(2 * sf, 0.0f);
    memcpy(qall.data(), q0.data(), q0.size());
    memcpy(qall.data() + qb, q1.data(), q1.size());
    memcpy(dall.data(), d0.data(), d0.size() * 4);
    memcpy(dall.data() + sf, d1.data(), d1.size() * 4);

    const uint OUT1 = ((LDO * T + 63u) & ~63u);
    const uint TOTAL = ((OUT1 + N1 * T + 63u) & ~63u);
    void * dW = dev_alloc(rows.size());
    void * dQ = dev_alloc(qall.size());
    void * dQS = dev_alloc(dall.size() * 4);
    void * dA = dev_alloc((size_t)2 * TOTAL * 4);
    void * dArg = dev_alloc(sizeof(QxArgs));
    hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
    hipMemcpy(dQ, qall.data(), qall.size(), hipMemcpyHostToDevice);
    hipMemcpy(dQS, dall.data(), dall.size() * 4, hipMemcpyHostToDevice);
    hipMemset(dA, 0, (size_t)2 * TOTAL * 4);

    QxArgs a = {};
    a.nseg = 2; a.t = T;
    a.seg[0] = QxSeg { 0, 0, rb, wtype, N0, K, 0, 0, LDO, 0, 0, 0 };
    a.seg[1] = QxSeg { (uint)((ulong)N0 * rb), 0, rb, wtype, N1, K, (N0 + 63) / 64, OUT1, N1, 0, qb, sf };
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[6] = { &dW, &dW, &dA, &dQ, &dQS, &dArg };
    const uint tiles64 = (N0 + 63) / 64 + (N1 + 63) / 64;
    hipModuleLaunchKernel(fn((const void *) k_gemm_qx), tiles64, (T + 63) / 64, 1, 128, 1, 1, 0, nullptr, args, nullptr);

    QxArgs a32 = a;
    a32.seg[0].out_off = TOTAL;
    a32.seg[1].tile_start = (N0 + 31) / 32;
    a32.seg[1].out_off = TOTAL + OUT1;
    hipMemcpy(dArg, &a32, sizeof a32, hipMemcpyHostToDevice);
    const uint tiles32 = (N0 + 31) / 32 + (N1 + 31) / 32;
    hipModuleLaunchKernel(fn((const void *) k_gemm_qx32), tiles32, (T + 31) / 32, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    if (hipDeviceSynchronize()) { printf("  k_gemm_qx/qx32 T=%u: launch failed\n", T); return false; }

    std::vector<float> got((size_t)2 * TOTAL);
    hipMemcpy(got.data(), dA, got.size() * 4, hipMemcpyDeviceToHost);
    std::vector<double> ref(TOTAL, 0.0);
    for (uint t = 0; t < T; t++) for (uint r = 0; r < N0; r++) {
        double s = 0;
        for (uint k = 0; k < K; k++) s += wd[(size_t)r * K + k] * (double)d0[(size_t)t * (K / 32) + k / 32] * (double)q0[(size_t)t * K + k];
        ref[(size_t)t * LDO + r] = s;
    }
    for (uint t = 0; t < T; t++) for (uint r = 0; r < N1; r++) {
        double s = 0;
        for (uint k = 0; k < K; k++) s += wd[(size_t)(N0 + r) * K + k] * (double)d1[(size_t)t * (K / 32) + k / 32] * (double)q1[(size_t)t * K + k];
        ref[OUT1 + (size_t)t * N1 + r] = s;
    }
    double md = 0.0;
    for (uint i = 0; i < TOTAL; i++) md = std::max(md, (double)fabsf(got[i] - got[TOTAL + i]));
    bool ok = true;
    char buf[112];
    snprintf(buf, sizeof buf, "k_gemm_qx multi-in type %u T=%u", wtype, T);
    report(buf, rel_err(got.data(), ref.data(), TOTAL), 3e-6, ok);
    snprintf(buf, sizeof buf, "  k_gemm_qx32 == k_gemm_qx T=%u", T);
    report(buf, md, 0.0, ok);
    hipFree(dW); hipFree(dQ); hipFree(dQS); hipFree(dA); hipFree(dArg);
    return ok;
}

// Bit-exact small-M FP16 GEMM (k_gemm_p_sm8 / k_gemm_p_sm32) vs k_gemm_p, including split-input in2 != 0
static bool test_gemm_p_sm(uint T, bool split_in2) {
    const uint ROWS = split_in2 ? 64u : 128u;
    const uint K = split_in2 ? (2u * E) : E;
    const uint Kx = split_in2 ? E : K;
    const uint rb = K * 2u;
    std::vector<uchar> row, rows;
    for (uint r = 0; r < ROWS; r++) { make_row(row, 1, K); rows.insert(rows.end(), row.begin(), row.end()); }
    std::vector<float> x1((size_t)T * Kx), x2((size_t)T * Kx);
    for (auto & v : x1) v = frnd();
    for (auto & v : x2) v = frnd();

    const uint A_X1 = 0, A_X2 = T * Kx, A_O1 = A_X2 + T * Kx, A_O2 = A_O1 + T * ROWS, A_O3 = A_O2 + T * ROWS;
    const size_t arena = (size_t)A_O3 + (size_t)T * ROWS + 64;
    std::vector<float> host(arena, 0.0f);
    memcpy(host.data() + A_X1, x1.data(), x1.size() * 4);
    memcpy(host.data() + A_X2, x2.data(), x2.size() * 4);

    void * dW = dev_alloc(rows.size()), * dA = dev_alloc(arena * 4), * dArg = dev_alloc(sizeof(GemmArgs));
    hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
    hipMemcpy(dA, host.data(), arena * 4, hipMemcpyHostToDevice);

    GemmArgs a = {}; a.nseg = 1; a.T = T;
    a.seg[0] = GSeg{ 0, 0, rb, 1, ROWS, K, 0, A_X1, A_O1, ROWS, 1, split_in2 ? A_X2 : 0u };
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    void * args[6] = { &dW, &dW, &dA, &dA, &dA, &dArg };
    hipModuleLaunchKernel(fn((const void *) k_gemm_p), (ROWS + 127) / 128, (T + 31) / 32, 1, 128, 1, 1, 0, nullptr, args, nullptr);

    a.seg[0].out_off = A_O2;
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    hipModuleLaunchKernel(fn((const void *) k_gemm_p_sm8), (ROWS + 7) / 8, (T + 15) / 16, 1, 64, 1, 1, 0, nullptr, args, nullptr);

    a.seg[0].out_off = A_O3;
    hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
    hipModuleLaunchKernel(fn((const void *) k_gemm_p_sm32), (ROWS + 31) / 32, (T + 15) / 16, 1, 128, 1, 1, 0, nullptr, args, nullptr);
    if (hipDeviceSynchronize()) { printf("  k_gemm_p_sm T=%u: launch failed\n", T); return false; }

    hipMemcpy(host.data(), dA, arena * 4, hipMemcpyDeviceToHost);
    double d8 = 0.0, d32 = 0.0;
    for (size_t i = 0; i < (size_t)T * ROWS; i++) {
        d8  = std::max(d8,  (double)fabsf(host[A_O2 + i] - host[A_O1 + i]));
        d32 = std::max(d32, (double)fabsf(host[A_O3 + i] - host[A_O1 + i]));
    }
    bool ok = true;
    char buf[112];
    snprintf(buf, sizeof buf, "k_gemm_p_sm8  == k_gemm_p T=%u %s", T, split_in2 ? "split" : "plain");
    report(buf, d8, 0.0, ok);
    snprintf(buf, sizeof buf, "k_gemm_p_sm32 == k_gemm_p T=%u %s", T, split_in2 ? "split" : "plain");
    report(buf, d32, 0.0, ok);
    hipFree(dW); hipFree(dA); hipFree(dArg);
    return ok;
}

// Single-launch per-tile hybrid MoE kernels (k_moe_gu_hyb + k_moe_dn_hyb) with mixed cold+hot tiles
static bool test_moe_hyb() {
    bool ok = true;
    // ---- Gate+Up IQ4_XS: 6 tiles covering cold (1, 5, 6) + hot (7, 17, 32) across 3 experts
    {
        const uint K = E, ROWS = 2 * FF, NE = 3, T = 37;
        const uint cnts[6] = { 1, 3, 4, 5, 17, 32 };
        const uint exps[6] = { 0, 1, 2, 0, 1, 2 };
        const uint rb = rb_of(23, K);
        std::vector<uchar> row, rows;
        for (uint e = 0; e < NE; e++)
            for (uint r = 0; r < ROWS; r++) { make_row(row, 23, K); rows.insert(rows.end(), row.begin(), row.end()); }
        std::vector<double> wd((size_t)NE * ROWS * K);
        for (uint e = 0; e < NE; e++)
            for (uint r = 0; r < ROWS; r++)
                deq_ref(rows.data() + ((size_t)e * ROWS + r) * rb, 23, K, &wd[((size_t)e * ROWS + r) * K]);
        std::vector<float> x((size_t)T * K);
        for (auto & v : x) v = frnd();
        std::vector<signed char> qx; std::vector<float> dx;
        quant8_ref(x, T, K, qx, dx);

        uint total = 0;
        std::vector<uint> pm, tl;
        for (int i = 0; i < 6; i++) {
            tl.push_back(exps[i]); tl.push_back(total); tl.push_back(cnts[i]); tl.push_back(0);
            for (uint j = 0; j < cnts[i]; j++) pm.push_back((total + j * 3) % T);
            total += cnts[i];
        }
        const uint A_NT = 0, A_TL = 4, A_PM = A_TL + 32, A_O1 = A_PM + total + 16, A_O2 = A_O1 + total * FF + 16;
        const size_t arena = (size_t)A_O2 + (size_t)total * FF + 64;
        std::vector<float> host(arena, 0.0f);
        uint nts[2] = { 6, 0 };
        memcpy(host.data() + A_NT, nts, 8);
        memcpy(host.data() + A_TL, tl.data(), tl.size() * 4);
        memcpy(host.data() + A_PM, pm.data(), pm.size() * 4);

        void * dW = dev_alloc(rows.size()), * dA = dev_alloc(arena * 4);
        void * dQ = dev_alloc(qx.size()), * dQS = dev_alloc(dx.size() * 4), * dArg = dev_alloc(sizeof(MoeGemmArgs));
        hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
        hipMemcpy(dA, host.data(), arena * 4, hipMemcpyHostToDevice);
        hipMemcpy(dQ, qx.data(), qx.size(), hipMemcpyHostToDevice);
        hipMemcpy(dQS, dx.data(), dx.size() * 4, hipMemcpyHostToDevice);

        MoeGemmArgs a = {};
        const ulong wa = (ulong)dW;
        a.w_lo = (uint)wa; a.w_hi = (uint)(wa >> 32);
        a.expert_bytes = ROWS * rb; a.row_bytes = rb; a.wtype = 23; a.nrows = ROWS; a.K = K;
        a.gather = 1; a.perm_off = A_PM; a.tiles_off = A_TL; a.ntiles_off = A_NT;
        a.out_off = A_O1; a.ldo = FF; a.situ = 1; a.pad = 1; a.beta = 4.0f; a.lbeta = 25.0f;
        hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
        void * args[6] = { &dW, &dW, &dA, &dQ, &dQS, &dArg };
        hipModuleLaunchKernel(fn((const void *) k_moe_gemm_q9), FF / 64, 8, 1, 128, 1, 1, 0, nullptr, args, nullptr);
        a.out_off = A_O2;
        hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
        hipModuleLaunchKernel(fn((const void *) k_moe_gu_hyb), FF / 64, 8, 1, 128, 1, 1, 0, nullptr, args, nullptr);
        if (hipDeviceSynchronize()) { printf("  k_moe_gu_hyb: launch failed\n"); return false; }

        hipMemcpy(host.data(), dA, arena * 4, hipMemcpyDeviceToHost);
        auto dot = [&](uint trow, uint r, uint e) {
            double s = 0;
            for (uint k = 0; k < K; k++) s += wd[((size_t)e * ROWS + r) * K + k] * (double)dx[(size_t)trow * (K / 32) + k / 32] * (double)qx[(size_t)trow * K + k];
            return s;
        };
        auto sigmd = [](double v) { return 1.0 / (1.0 + exp(-v)); };
        std::vector<double> ref((size_t)total * FF, 0.0);
        double all_diff = 0.0;
        for (int ti = 0; ti < 6; ti++) {
            const uint e = tl[ti * 4], as0 = tl[ti * 4 + 1], c = tl[ti * 4 + 2];
            for (uint asg = 0; asg < c; asg++) {
                const uint trow = pm[as0 + asg];
                for (uint col = 0; col < FF; col++) {
                    const double g = dot(trow, col, e), u = dot(trow, FF + col, e);
                    ref[(size_t)(as0 + asg) * FF + col] = 4.0 * tanh(g / 4.0) * sigmd(g) * (25.0 * tanh(u / 25.0));
                    const size_t idx = (size_t)(as0 + asg) * FF + col;
                    all_diff = std::max(all_diff, (double)fabsf(host[A_O2 + idx] - host[A_O1 + idx]));
                }
            }
        }
        report("k_moe_gu_hyb mixed (1,3,4|5,17,32)", rel_err(host.data() + A_O2, ref.data(), ref.size()), 5e-4, ok);
        report("  ALL tiles == q9 bit-exact       ", all_diff, 0.0, ok);
        hipFree(dW); hipFree(dA); hipFree(dQ); hipFree(dQS); hipFree(dArg);
    }

    // ---- Down IQ4_NL: 6 tiles covering cold (1, 5, 8) + hot (9, 17, 32) across 3 experts
    {
        const uint K = FF, ROWS = E, NE = 3;
        const uint cnts[6] = { 1, 4, 6, 7, 17, 32 };
        const uint exps[6] = { 0, 1, 2, 0, 1, 2 };
        const uint rb = rb_of(20, K);
        std::vector<uchar> row, rows;
        for (uint e = 0; e < NE; e++)
            for (uint r = 0; r < ROWS; r++) { make_row(row, 20, K); rows.insert(rows.end(), row.begin(), row.end()); }
        std::vector<double> wd((size_t)NE * ROWS * K);
        for (uint e = 0; e < NE; e++)
            for (uint r = 0; r < ROWS; r++)
                deq_ref(rows.data() + ((size_t)e * ROWS + r) * rb, 20, K, &wd[((size_t)e * ROWS + r) * K]);

        uint total = 0;
        std::vector<uint> tl;
        for (int i = 0; i < 6; i++) {
            tl.push_back(exps[i]); tl.push_back(total); tl.push_back(cnts[i]); tl.push_back(0);
            total += cnts[i];
        }
        std::vector<float> x((size_t)total * K);
        for (auto & v : x) v = frnd();
        std::vector<signed char> qx; std::vector<float> dx;
        quant8_ref(x, total, K, qx, dx);

        const uint A_NT = 0, A_TL = 4, A_O1 = A_TL + 32, A_O2 = A_O1 + total * ROWS + 16;
        const size_t arena = (size_t)A_O2 + (size_t)total * ROWS + 64;
        std::vector<float> host(arena, 0.0f);
        uint nts[2] = { 6, 0 };
        memcpy(host.data() + A_NT, nts, 8);
        memcpy(host.data() + A_TL, tl.data(), tl.size() * 4);

        void * dW = dev_alloc(rows.size()), * dA = dev_alloc(arena * 4);
        void * dQ = dev_alloc(qx.size()), * dQS = dev_alloc(dx.size() * 4), * dArg = dev_alloc(sizeof(MoeGemmArgs));
        hipMemcpy(dW, rows.data(), rows.size(), hipMemcpyHostToDevice);
        hipMemcpy(dA, host.data(), arena * 4, hipMemcpyHostToDevice);
        hipMemcpy(dQ, qx.data(), qx.size(), hipMemcpyHostToDevice);
        hipMemcpy(dQS, dx.data(), dx.size() * 4, hipMemcpyHostToDevice);

        MoeGemmArgs a = {};
        const ulong wa = (ulong)dW;
        a.w_lo = (uint)wa; a.w_hi = (uint)(wa >> 32);
        a.expert_bytes = ROWS * rb; a.row_bytes = rb; a.wtype = 20; a.nrows = ROWS; a.K = K;
        a.gather = 0; a.tiles_off = A_TL; a.ntiles_off = A_NT;
        a.out_off = A_O1; a.ldo = ROWS; a.situ = 0; a.pad = 1;
        hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
        void * args[6] = { &dW, &dW, &dA, &dQ, &dQS, &dArg };
        hipModuleLaunchKernel(fn((const void *) k_moe_down_q), ROWS / DQROW, 8, 1, DQPT, 1, 1, 0, nullptr, args, nullptr);
        a.out_off = A_O2;
        hipMemcpy(dArg, &a, sizeof a, hipMemcpyHostToDevice);
        hipModuleLaunchKernel(fn((const void *) k_moe_dn_hyb), ROWS / DQROW, 8, 1, DQPT, 1, 1, 0, nullptr, args, nullptr);
        if (hipDeviceSynchronize()) { printf("  k_moe_dn_hyb: launch failed\n"); return false; }

        hipMemcpy(host.data(), dA, arena * 4, hipMemcpyDeviceToHost);
        std::vector<double> ref((size_t)total * ROWS, 0.0);
        double all_diff = 0.0;
        for (int ti = 0; ti < 6; ti++) {
            const uint e = tl[ti * 4], as0 = tl[ti * 4 + 1], c = tl[ti * 4 + 2];
            for (uint asg = 0; asg < c; asg++) {
                const uint src = as0 + asg;
                for (uint r = 0; r < ROWS; r++) {
                    double s = 0;
                    for (uint k = 0; k < K; k++) s += wd[((size_t)e * ROWS + r) * K + k] * (double)dx[(size_t)src * (K / 32) + k / 32] * (double)qx[(size_t)src * K + k];
                    ref[(size_t)src * ROWS + r] = s;
                    const size_t idx = (size_t)src * ROWS + r;
                    all_diff = std::max(all_diff, (double)fabsf(host[A_O2 + idx] - host[A_O1 + idx]));
                }
            }
        }
        report("k_moe_dn_hyb mixed (1,4,6|7,17,32)", rel_err(host.data() + A_O2, ref.data(), ref.size()), 3e-6, ok);
        report("  ALL tiles == down_q bit-exact   ", all_diff, 0.0, ok);
        hipFree(dW); hipFree(dA); hipFree(dQ); hipFree(dQS); hipFree(dArg);
    }
    return ok;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    hipDeviceProp_t prop; hipGetDeviceProperties(&prop, 0);
    printf("device: %s (%d CUs)\n", prop.name, prop.multiProcessorCount);
    bool ok = true;
    if (argc > 1 && !strcmp(argv[1], "p")) {           // focused probe of the fp16 schedule
        ok &= test_gemm_p(23, 256, 32, 64, 0);
        ok &= test_gemm_p(23, 512, 32, 64, 0);
        ok &= test_gemm_p(23, 2304, 32, 64, 0);
        ok &= test_gemm_p(8, 2304, 32, 64, 0);
        ok &= test_gemm_p(20, 2304, 32, 64, 0);
        printf("\nint8 in-staging consumers (k_moe_gemm_q8 / k_moe_gemm_q10)\n");
    ok &= test_moe_q8(23, 32);                // IQ4_XS gate+up, full tile
    ok &= test_moe_q8(23, 5);
    ok &= test_moe_q10(23, 64, 0);            // one full 64-assignment tile
    ok &= test_moe_q10(23, 5, 0);             // a partial tile
    ok &= test_moe_q10(23, 32, 17);           // two tiles, the second an expert of its own
    printf("\nsmall-batch GEMMs & hybrid MoE (k_gemm_qx multi-in, k_gemm_qx32, k_gemm_p_sm8/32, k_moe_gu_hyb/dn_hyb)\n");
    ok &= test_gemm_qx_multi_qx32(8, 17);     // Q8_0 multi-input, partial tile (ng=3)
    ok &= test_gemm_qx_multi_qx32(8, 53);     // Q8_0 multi-input, partial tile (ng=7!)
    ok &= test_gemm_qx_multi_qx32(23, 40);    // IQ4_XS multi-input (ng=5)
    ok &= test_gemm_qx_multi_qx32(20, 64);    // IQ4_NL multi-input, full tile (ng=8)
    ok &= test_gemm_p_sm(17, false);          // router, partial 16-col tile
    ok &= test_gemm_p_sm(49, true);           // ctrl_down split-input (in2 != 0), 49 tokens
    ok &= test_gemm_p_sm(135, false);         // router, >128 tokens (k_gemm_p_sm32)
    ok &= test_moe_hyb();                     // mixed cold+hot tiles in single launch
    printf("\n%s\n", ok ? "ALL OK" : "FAILED");
        return ok ? 0 : 1;
    }
    printf("\nk_mv / k_embed: Q8_0 with int8 activations (sdot4)\n");
    ok &= test_mv_q8_0(E, 2304, 8);          // lm_head-like long segment, 8 rows/wave
    ok &= test_mv_q8_0(E, 2304, 2);          // short per-layer segments, 2 rows/wave
    ok &= test_mv_q8_0(3072, 2304, 2);       // attn_output: K = 3072
    ok &= test_mv_f16(E, 128, 4);            // the fp16 router (NEXP x E)
    ok &= test_mv_f16(2 * E, 64, 4);         // the fp16 loop controller down (64 x 2E)
    ok &= test_embed_q8_0(E, 8);
    printf("\nprefill deq16 (weight -> fp16)\n");
    ok &= test_deq16(8, E, 9);
    ok &= test_deq16(20, E, 9);
    ok &= test_deq16(23, E, 9);
    ok &= test_deq16(1, E, 9);               // fp16 PB rows: a direct copy
    printf("\nexperts\n");
    ok &= test_moe_gu(23);                   // IQ4_XS gate+up
    ok &= test_moe_gu(12);                   // Q4_K regression partner
    ok &= test_moe_down(20, 4, 0);           // IQ4_NL, the in-situ default: 4 rows/wave + int8 activations
    ok &= test_moe_down(20, 4, 1);           // IQ4_NL: 4 rows/wave + fp32 activations
    ok &= test_moe_down(20, 8, 1);           // IQ4_NL, INK_STRICT_PARITY: 8 rows/wave + fp32 activations
    ok &= test_moe_down(20, 8, 0);           // IQ4_NL, 8 rows/wave + int8 activations
    printf("\nint8 prefill GEMM (k_quant8 + k_gemm_q / k_moe_gemm_q)\n");
    ok &= test_gemm_q(8);
    ok &= test_gemm_q(20);
    ok &= test_gemm_q(23);
    ok &= test_gemm_qx(8);                    // the dense consumer the engine dispatches
    ok &= test_gemm_qx(23);
    ok &= test_moe_q(20, 0, 5);              // IQ4_NL down
    ok &= test_moe_q(8, 0, 32);              // Q8_0 down through the same kernel
    ok &= test_moe_q(23, 1, 5);              // IQ4_XS gate+up + SiTU, a 5-assignment tile
    ok &= test_moe_q(23, 1, 32);             // ... a full 32-assignment tile
    printf("\nfp16 prefill GEMM (k_gemm_p / k_moe_gemm_p, prefillbench schedule)\n");
    ok &= test_gemm_p(8, 256, 32, 128, 0);    // 2 row tiles, full 32-token tile
    ok &= test_gemm_p(8, 384, 17, 64, 0);     // 3 K tiles, a partial token tile (live 17)
    ok &= test_gemm_p(23, 2304, 32, 128, 128); // IQ4_XS, real K, two segments (tile_start)
    ok &= test_down_q(5);                     // int8 down, partial tile
    ok &= test_down_q(32);                    // ... a full 32-assignment tile
    ok &= test_gemm_p(30, 2304, 32, 128, 0);   // the bf16 router GEMM (NEXP x E)
    ok &= test_gemm_p(1, 2304, 32, 128, 0);    // the fp16 router GEMM
    ok &= test_gemm_p6(8);                    // the real six-segment qkv list
    ok &= test_moe_p(20, 0, 5, 0);            // IQ4_NL down, 5 assignments
    ok &= test_moe_p(8, 0, 32, 0);            // Q8_0 down, full tile
    ok &= test_moe_p(23, 1, 5, 0);            // IQ4_XS gate+up + SiTU, 5 assignments
    ok &= test_moe_p(23, 1, 32, 0);           // ... full 32-assignment tile
    ok &= test_moe_p(23, 1, 32, 1);           // the same through the legacy FMA kernel, for the delta
    ok &= test_moe_p(20, 0, 32, 1);           // ... and a down tile
    printf("\ndown consumer (k_moe_down_p, 256 rows x 48 k)\n");
    ok &= test_down_p(20, 32);                // IQ4_NL, the in-situ format
    ok &= test_down_p(20, 5);                 // a partial tile
    ok &= test_down_p(23, 17);                // IQ4_XS through the same kernel
    ok &= test_gemm_qx(8);
    ok &= test_gemm_qx(23);
    printf("\nint8 in-staging consumers (k_moe_gemm_q8 / k_moe_gemm_q10)\n");
    ok &= test_moe_q8(23, 32);                // IQ4_XS gate+up, full tile
    ok &= test_moe_q8(23, 5);
    ok &= test_moe_q10(23, 64, 0);            // one full 64-assignment tile
    ok &= test_moe_q10(23, 5, 0);             // a partial tile
    ok &= test_moe_q10(23, 32, 17);           // two tiles, the second an expert of its own
    printf("\nsmall-batch GEMMs & hybrid MoE (k_gemm_qx multi-in, k_gemm_qx32, k_gemm_p_sm8/32, k_moe_gu_hyb/dn_hyb)\n");
    ok &= test_gemm_qx_multi_qx32(8, 17);     // Q8_0 multi-input, partial tile (ng=3)
    ok &= test_gemm_qx_multi_qx32(8, 53);     // Q8_0 multi-input, partial tile (ng=7!)
    ok &= test_gemm_qx_multi_qx32(23, 40);    // IQ4_XS multi-input (ng=5)
    ok &= test_gemm_qx_multi_qx32(20, 64);    // IQ4_NL multi-input, full tile (ng=8)
    ok &= test_gemm_p_sm(17, false);          // router, partial 16-col tile
    ok &= test_gemm_p_sm(49, true);           // ctrl_down split-input (in2 != 0), 49 tokens
    ok &= test_gemm_p_sm(135, false);         // router, >128 tokens (k_gemm_p_sm32)
    ok &= test_moe_hyb();                     // mixed cold+hot tiles in single launch
    printf("\n%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
