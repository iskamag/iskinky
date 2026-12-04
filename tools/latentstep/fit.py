#!/usr/bin/env python3
"""Offline closed-form fits over a `latentstep cap` dump (one load on the GPU, linear algebra here).

Reads `art/cap_train.bin` (teacher-forced `fout`, token ids, top-32 next-token distribution) and
writes WAV1 maps (`src/swarm/fit.rs`) for the driver's `roll`/`dagger` arms. No gradients.

    uv run --python 3.12 --with numpy python fit.py --mode hard --lambda 2
    uv run --python 3.12 --with numpy python fit.py --mode soft --temp 2 --topk 256
    uv run --python 3.12 --with numpy python fit.py --mode kstep --k 2
"""
import argparse, json, struct, sys, time
import numpy as np

Q8_0 = 8
D = 2304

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

def load_rows(path, tensors, data, name, ids, d=D):
    """rows at arbitrary ids of a Q8_0 [d, V] tensor"""
    ty, dims, off = tensors[name]
    assert ty == Q8_0 and dims[0] == d, (name, ty, dims)
    rb = d // 32 * 34
    ids = np.asarray(ids, np.int64)
    out = np.empty((len(ids), d), np.float32)
    with open(path, 'rb') as fh:
        base = data + off
        for i, v in enumerate(ids):
            fh.seek(base + int(v) * rb)
            raw = np.frombuffer(fh.read(rb), np.uint8).reshape(-1, 34)
            sc = raw[:, 0:2].copy().view(np.float16).reshape(-1, 1).astype(np.float32)
            q = raw[:, 2:34].copy().view(np.int8).astype(np.float32)
            out[i] = (sc * q).reshape(-1)
    return out

def load_f32(path, tensors, data, name, d=D):
    ty, dims, off = tensors[name]
    assert ty == 0, (name, ty)
    with open(path, 'rb') as fh:
        fh.seek(data + off)
        return np.frombuffer(fh.read(d * 4), np.float32).copy()

def read_cap(path):
    b = open(path, 'rb').read()
    assert b[:4] == b'LSC1'
    n, d = struct.unpack('<II', b[4:12])
    k = 32
    rec = 16 + k * 4 + k * 4 + d * 4
    assert len(b) == 12 + n * rec, (len(b), 12 + n * rec)
    arr = np.frombuffer(b[12:], np.uint8)
    out = {'n': n, 'd': d, 'prompt': np.empty(n, np.int32), 'pos': np.empty(n, np.int32),
           'tok': np.empty(n, np.uint32), 'next': np.empty(n, np.uint32),
           'ids': np.empty((n, k), np.uint32), 'probs': np.empty((n, k), np.float32),
           'fout': np.empty((n, d), np.float32)}
    for i in range(n):
        r = np.frombuffer(arr[i * rec:(i + 1) * rec].tobytes(), np.uint8)
        out['prompt'][i], out['pos'][i], out['tok'][i], out['next'][i] = struct.unpack('<IIII', r[:16].tobytes())
        out['ids'][i] = np.frombuffer(r[16:16 + k * 4].tobytes(), np.uint32)
        out['probs'][i] = np.frombuffer(r[16 + k * 4:16 + k * 8].tobytes(), np.float32)
        out['fout'][i] = np.frombuffer(r[16 + k * 8:].tobytes(), np.float32)
    return out

def tnorm_rows(model, tensors, data, ids, norm_w):
    raw = load_rows(model, tensors, data, 'token_embd.weight', ids)
    ms = (raw.astype(np.float64) ** 2).mean(1)
    return (raw * (1.0 / np.sqrt(ms + 1e-6))[:, None] * norm_w[None, :]).astype(np.float32)

def fit_ridge(X, Y, lam_rel):
    X = X.astype(np.float64); Y = Y.astype(np.float64)
    G = X.T @ X; C = Y.T @ X
    tr = np.trace(G) / X.shape[0]
    lam = lam_rel * tr
    W = np.linalg.solve(G + lam * np.eye(G.shape[0]), C.T).T   # e = W x
    return W.astype(np.float32), float(lam)

def save_wav(path, W, gamma=44.976, rho=0.0):
    d = W.shape[0]
    with open(path, 'wb') as f:
        f.write(b'WAV1'); f.write(struct.pack('<II', d, 0))
        f.write(struct.pack('<f', float(gamma))); f.write(struct.pack('<d', float(rho)))
        f.write(W.astype(np.float32).tobytes())

def cos_rows(A, B):
    a = A.astype(np.float64); b = B.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cap', default='art/cap_train.bin')
    ap.add_argument('--model', default='/models/Inkling-2-Mini-AD-IQ4_XS.gguf')
    ap.add_argument('--mode', default='hard', choices=['hard', 'soft', 'kstep'])
    ap.add_argument('--temp', type=float, default=2.0)
    ap.add_argument('--topk', type=int, default=256)
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--lambda', dest='lam', type=float, default=2.0)
    ap.add_argument('--out', default='art/fit.wav')
    ap.add_argument('--json', default='')
    ap.add_argument('--tap', default='', help='probe npy [tokens, execs, d] to use as X instead of fout')
    ap.add_argument('--exec-idx', type=int, default=-1, help='index into the probe execs axis')
    ap.add_argument('--probe-meta', default='art/probe_train/meta.json')
    ap.add_argument('--diag', type=int, default=0, help='1 = fit only the diagonal (per-dim LS)')
    a = ap.parse_args()
    t0 = time.time()
    kvs, tensors, data = gguf_open(a.model)
    norm_w = load_f32(a.model, tensors, data, 'token_embd_norm.weight')
    cap = read_cap(a.cap)
    n = cap['n']
    print(f'[fit] {n} positions, mode {a.mode}', file=sys.stderr)

    # per-prompt sequence index for k-step targets
    key = {(int(p), int(q)): i for i, (p, q) in enumerate(zip(cap['prompt'], cap['pos']))}

    def hard_target(i, k=1):
        p, q = int(cap['prompt'][i]), int(cap['pos'][i])
        j = key.get((p, q + k))
        return None if j is None else int(cap['next'][j])

    # every token row we need
    need = set(int(v) for v in cap['next'])
    if a.mode == 'soft':
        need |= set(int(v) for row in cap['ids'] for v in row)
    need |= set(int(v) for v in cap['tok'])
    ids_sorted = np.array(sorted(need), np.int64)
    rows = tnorm_rows(a.model, tensors, data, ids_sorted, norm_w)
    lut = {int(v): rows[i] for i, v in enumerate(ids_sorted)}
    tn = lambda v: lut[int(v)]
    mean_n = float(np.mean([np.linalg.norm(r) for r in rows]))
    print(f'[fit] {len(ids_sorted)} unique token rows, mean tnorm norm {mean_n:.3f} ({time.time()-t0:.1f}s)', file=sys.stderr)

    Y = np.zeros((n, D), np.float32)
    for i in range(n):
        if a.mode == 'hard':
            v = hard_target(i)
            if v is not None: Y[i] = tn(v)
        elif a.mode == 'kstep':
            v = hard_target(i, a.k)
            if v is not None: Y[i] = tn(v)
        else:
            p = cap['probs'][i].astype(np.float64) ** (1.0 / a.temp)
            idx = cap['ids'][i][:a.topk]
            w = p[:a.topk] / p[:a.topk].sum()
            acc = np.zeros(D, np.float64)
            for v, wv in zip(idx, w):
                if wv > 0: acc += wv * lut[int(v)].astype(np.float64)
            Y[i] = acc
    ok = np.linalg.norm(Y, axis=1) > 0
    X = cap['fout']
    if a.tap:
        meta = json.load(open(a.probe_meta))
        samples = meta['samples']
        tap = np.load(a.tap, mmap_mode='r')
        assert tap.shape[0] == sum(r for _, r in samples), (tap.shape, samples)
        ei = a.exec_idx if a.exec_idx >= 0 else tap.shape[1] - 1
        rows_i = np.array([samples[int(pi)][0] + int(q) for pi, q in zip(cap['prompt'], cap['pos'])], np.int64)
        X = np.asarray(tap[rows_i, ei, :], np.float32)
        print(f'[fit] X <- {a.tap} execs[{ei}] shape {X.shape}', file=sys.stderr)
    tr = (cap['prompt'] % 4 != 0) & ok
    va = (cap['prompt'] % 4 == 0) & ok
    print(f'[fit] train {tr.sum()} val {va.sum()}', file=sys.stderr)
    if a.diag:
        x = X[tr].astype(np.float64); y = Y[tr].astype(np.float64)
        num = (x * y).sum(0); den = (x * x).sum(0) + a.lam * (x * x).mean() * x.shape[0]
        W = np.zeros((D, D), np.float32)
        W[np.arange(D), np.arange(D)] = (num / den).astype(np.float32)
        lam = float(a.lam * (x * x).mean())
    else:
        W, lam = fit_ridge(X[tr], Y[tr], a.lam)
    cv = cos_rows(X[va] @ W.T, Y[va])
    ct = cos_rows(X[tr] @ W.T, Y[tr])
    # target-space norms
    print(f'[fit] lambda {lam:.4e}  train cos {ct.mean():.4f}  held-out cos {cv.mean():.4f} '
          f'median {np.median(cv):.4f} p10 {np.percentile(cv,10):.4f} frac>0.6 {(cv>0.6).mean():.3f} '
          f'frac<0.1 {(cv<0.1).mean():.3f}', file=sys.stderr)
    save_wav(a.out, W, gamma=mean_n, rho=lam)
    print(f'[fit] wrote {a.out} ({time.time()-t0:.1f}s)', file=sys.stderr)
    if a.json:
        json.dump({'mode': a.mode, 'temp': a.temp, 'topk': a.topk, 'k': a.k, 'lambda_rel': a.lam,
                   'lambda': lam, 'n_train': int(tr.sum()), 'n_val': int(va.sum()),
                   'train_cos': float(ct.mean()), 'val_cos': float(cv.mean()),
                   'val_cos_median': float(np.median(cv)),
                   'val_cos_p10': float(np.percentile(cv, 10)),
                   'val_frac_gt06': float((cv > 0.6).mean()),
                   'mean_tnorm_norm': mean_n}, open(a.json, 'w'), indent=1)

if __name__ == '__main__':
    main()
