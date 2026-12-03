#!/usr/bin/env python3
"""Fit the SwarmEvolve latent projection W_a from a GGUF (Q8_0 token_embd/output rows).

    uv run --python 3.12 --with numpy python tools/fit_wa.py \
        --model /models/Inkling-2-Mini-AD-IQ4_XS.gguf --vocab 200058 --holdout 50 --out wa.bin

Writes the engine's `WAV1` file (`src/swarm/fit.rs`): magic, d u32, pad u32, gamma f32,
rho f64, then the d*d row-major f32 matrix with `e = W_a h` (the paper's `W_a`).

The Gram matrices, ridge and solve are f64. `--check PATH` compares an existing WAV1 file to
this optimum instead of writing; `--holdout N` fits on `v % N != 0` and reports `v % N == 0`.
"""
import argparse, json, struct, sys, time
import numpy as np

Q8_0 = 8

def gguf_open(path):
    f = open(path, 'rb')
    def rd(n): return f.read(n)
    assert rd(4) == b'GGUF', "not a GGUF"
    ver, = struct.unpack('<I', rd(4)); nt, = struct.unpack('<Q', rd(8)); nkv, = struct.unpack('<Q', rd(8))
    def rstr():
        n, = struct.unpack('<Q', rd(8)); return rd(n).decode('utf-8', errors='replace')
    def rval(t):
        if t == 0: return rd(1)[0]
        if t == 1: return struct.unpack('<b', rd(1))[0]
        if t == 2: return struct.unpack('<H', rd(2))[0]
        if t == 3: return struct.unpack('<h', rd(2))[0]
        if t == 4: return struct.unpack('<I', rd(4))[0]
        if t == 5: return struct.unpack('<i', rd(4))[0]
        if t == 6: return struct.unpack('<f', rd(4))[0]
        if t == 7: return rd(1)[0] != 0
        if t == 8: return rstr()
        if t == 9:
            et, = struct.unpack('<I', rd(4)); n, = struct.unpack('<Q', rd(8))
            return [rval(et) for _ in range(n)]
        if t == 10: return struct.unpack('<Q', rd(8))[0]
        if t == 11: return struct.unpack('<q', rd(8))[0]
        if t == 12: return struct.unpack('<d', rd(8))[0]
        raise ValueError(t)
    kvs = {}
    for _ in range(nkv):
        k = rstr(); t, = struct.unpack('<I', rd(4)); kvs[k] = rval(t)
    tensors = {}
    for _ in range(nt):
        nm = rstr(); nd, = struct.unpack('<I', rd(4))
        dims = [struct.unpack('<Q', rd(8))[0] for _ in range(nd)]
        ty, = struct.unpack('<I', rd(4)); off, = struct.unpack('<Q', rd(8))
        tensors[nm] = (ty, dims, off)
    align = int(kvs.get('general.alignment', 32))
    pos = f.tell(); data = (pos + align - 1) // align * align
    f.close()
    return kvs, tensors, data

def load_rows(path, tensors, data, name, rows, d):
    ty, dims, off = tensors[name]
    assert ty == Q8_0 and dims[0] == d, (name, ty, dims)
    rb = d // 32 * 34
    out = np.empty((rows, d), np.float32)
    blk = 16384
    with open(path, 'rb') as fh:
        base = data + off
        for lo in range(0, rows, blk):
            hi = min(rows, lo + blk)
            fh.seek(base + lo * rb)
            raw = np.frombuffer(fh.read((hi - lo) * rb), np.uint8).reshape(hi - lo, d // 32, 34)
            sc = raw[:, :, 0:2].copy().view(np.float16).reshape(hi - lo, d // 32)
            q = raw[:, :, 2:34].copy().view(np.int8).reshape(hi - lo, d // 32, 32)
            out[lo:hi] = (sc[:, :, None].astype(np.float32) * q.astype(np.float32)).reshape(hi - lo, d)
    return out

def block_grams(Wout, Win, rows, d, want, acc, blk=8192):
    for lo in range(0, rows, blk):
        hi = min(rows, lo + blk)
        Y = Wout[lo:hi].astype(np.float64)
        X = Win[lo:hi].astype(np.float64)
        acc['G'] += Y.T @ Y
        acc['C'] += Y.T @ X
        if want is not None:
            idx = np.arange(lo, hi)
            m = (idx % want) == 0
            if m.any():
                Yh = Y[m]; Xh = X[m]
                acc['Gh'] += Yh.T @ Yh
                acc['Ch'] += Yh.T @ Xh

def flat_cos(A, B):
    a = A.ravel().astype(np.float64); b = B.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/models/Inkling-2-Mini-AD-IQ4_XS.gguf')
    ap.add_argument('--vocab', type=int, default=0)
    ap.add_argument('--holdout', type=int, default=0)
    ap.add_argument('--rho-rel', type=float, default=1e-4)
    ap.add_argument('--out', default='wa.bin')
    ap.add_argument('--check', default='')
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    t0 = time.time()
    kvs, tensors, data = gguf_open(a.model)
    d = tensors['token_embd.weight'][1][0]
    V = a.vocab or int(kvs['inkling2_loop.vocab_size_unpadded'])
    print(f'[fit_wa] d={d} V={V} holdout={a.holdout} rho_rel={a.rho_rel}', file=sys.stderr)
    Wout = load_rows(a.model, tensors, data, 'output.weight', V, d)
    Win = load_rows(a.model, tensors, data, 'token_embd.weight', V, d)
    print(f'[fit_wa] loaded rows in {time.time()-t0:.1f}s', file=sys.stderr)
    gamma = float(np.linalg.norm(Win, axis=1).astype(np.float64).mean())
    acc = {k: np.zeros((d, d), np.float64) for k in ('G', 'C', 'Gh', 'Ch')}
    block_grams(Wout, Win, V, d, a.holdout if a.holdout > 1 else None, acc)
    G = acc['G'] - acc['Gh']; C = acc['C'] - acc['Ch']
    mean_diag = float(np.trace(G)) / d
    rho = a.rho_rel * mean_diag
    M = np.linalg.solve(G + rho * np.eye(d), C)     # (Wout^T Wout + rho I) M = Wout^T Win
    Wa = M.T.astype(np.float32)                     # paper's W_a, e = W_a h
    print(f'[fit_wa] grams+solve {time.time()-t0:.1f}s  gamma={gamma:.6f} rho={rho:.6e} mean_diag={mean_diag:.6e}', file=sys.stderr)
    # residual and held-out cosines in row blocks
    held = np.arange(0, V, a.holdout) if a.holdout > 1 else np.arange(min(V, 16))
    Wo = Wout[held].astype(np.float64); Xi = Win[held].astype(np.float64)
    E = Wo @ Wa.T
    cos = (E * Xi).sum(1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(Xi, axis=1) + 1e-30)
    cos_self = (E * Wo).sum(1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(Wo, axis=1) + 1e-30)
    num = den = 0.0
    for lo in range(0, V, 8192):
        hi = min(V, lo + 8192)
        idx = np.arange(lo, hi)
        m = (idx % a.holdout) != 0 if a.holdout > 1 else np.ones(hi - lo, bool)
        if not m.any(): continue
        Y = Wout[lo:hi][m].astype(np.float64); X = Win[lo:hi][m].astype(np.float64)
        D = Y @ Wa.T - X
        num += float((D * D).sum()); den += float((X * X).sum())
    res = (num / den) ** 0.5
    rep = dict(d=d, V=V, holdout=a.holdout, rho=rho, mean_diag=mean_diag, gamma=gamma, residual=res,
               cos_mean=float(cos.mean()), cos_min=float(cos.min()), cos_p1=float(np.percentile(cos, 1)),
               cos_max=float(cos.max()), cos_self_mean=float(cos_self.mean()),
               first8=cos[:8].tolist())
    print('[fit_wa] held-out cos(W_a Wout[v], Win[v]): '
          f'mean {rep["cos_mean"]:.6f} min {rep["cos_min"]:.6f} p1 {rep["cos_p1"]:.6f} max {rep["cos_max"]:.6f}', file=sys.stderr)
    print(f'[fit_wa] cos(W_a Wout[v], Wout[v]) mean {rep["cos_self_mean"]:.6f}  residual {res:.6e}', file=sys.stderr)
    print('[fit_wa] first8 cos: ' + ' '.join(f'{x:.4f}' for x in rep['first8']), file=sys.stderr)
    if a.json:
        json.dump(rep, open(a.json, 'w'), indent=1)
    if a.check:
        b = open(a.check, 'rb').read()
        assert b[:4] == b'WAV1'
        cd = struct.unpack('<I', b[4:8])[0]; cg = struct.unpack('<f', b[12:16])[0]; cr = struct.unpack('<d', b[16:24])[0]
        Cw = np.frombuffer(b[24:], dtype='<f4').reshape(cd, cd)
        print(f'[fit_wa] check {a.check}: d={cd} gamma={cg:.6f} rho={cr:.6e} '
              f'flat_cos={flat_cos(Cw, Wa):.6f} rel_err={np.linalg.norm(Cw-Wa)/np.linalg.norm(Wa):.6e}', file=sys.stderr)
        return
    with open(a.out, 'wb') as f:
        f.write(b'WAV1'); f.write(struct.pack('<I', d)); f.write(struct.pack('<I', 0))
        f.write(struct.pack('<f', gamma)); f.write(struct.pack('<d', rho))
        f.write(Wa.astype('<f4').tobytes())
    print(f'[fit_wa] wrote {a.out} ({24 + d*d*4} bytes)', file=sys.stderr)

if __name__ == '__main__':
    main()
