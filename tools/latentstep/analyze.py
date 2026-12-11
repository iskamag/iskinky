#!/usr/bin/env python3
"""Entropy / conditional-mean ceiling analysis over a cap dump."""
import os, sys, json, numpy as np
from fit import gguf_open, read_cap, tnorm_rows, load_f32, cos_rows

model = os.environ.get('INK_MODEL', '/models/Inkling-2-Mini-AD-IQ4_XS.gguf')
cap = read_cap('art/cap_train.bin')
kvs, tensors, data = gguf_open(model)
norm_w = load_f32(model, tensors, data, 'token_embd_norm.weight')
n = cap['n']
need = set(int(v) for v in cap['next']) | set(int(v) for row in cap['ids'] for v in row)
ids = np.array(sorted(need), np.int64)
rows = tnorm_rows(model, tensors, data, ids, norm_w)
lut = {int(v): rows[i] for i, v in enumerate(ids)}

va = cap['prompt'] % 4 == 0
Y = np.stack([lut[int(v)] for v in cap['next']])
# soft targets at several temperatures, top-32 of the captured distribution
def soft(i, T):
    p = cap['probs'][i].astype(np.float64) ** (1.0 / T)
    p /= p.sum()
    return sum(w * lut[int(v)].astype(np.float64) for v, w in zip(cap['ids'][i], p))
for T in (1.0, 2.0, 4.0):
    M = np.stack([soft(i, T) for i in range(n)]).astype(np.float32)
    c = cos_rows(Y[va], M[va])
    # entropy of the captured top-32 distribution (lower bound on the full entropy)
    P = cap['probs'].astype(np.float64)
    Pe = np.where(P > 0, P, 1e-30)
    H = -(P * np.log(Pe)).sum(1)
    print(f'cos(true token, soft T={T}) held-out: mean {c.mean():.4f} median {np.median(c):.4f} p10 {np.percentile(c,10):.4f} '
          f'frac>0.6 {(c>0.6).mean():.3f} frac>0.8 {(c>0.8).mean():.3f}')
print(f'captured top-32 entropy: mean {H[va].mean():.3f} nats (median {np.median(H[va]):.3f})')
# correlation of cos(true,mean) with entropy
for T in (1.0, 2.0):
    M = np.stack([soft(i, T) for i in range(n)]).astype(np.float32)
    c = cos_rows(Y, M)
    r = np.corrcoef(c[va], H[va])[0,1]
    print(f'corr(cos to soft T={T}, entropy) = {r:.3f}')
    lo = c[va][H[va] < np.median(H[va])].mean(); hi = c[va][H[va] >= np.median(H[va])].mean()
    print(f'  low-entropy half cos {lo:.3f} | high-entropy half cos {hi:.3f}')
# how much of the target is the mean?  E||y - mean|| / E||y||
for T in (1.0, 2.0):
    M = np.stack([soft(i, T) for i in range(n)]).astype(np.float32)
    num = np.linalg.norm(Y[va] - M[va], axis=1).mean(); den = np.linalg.norm(Y[va], axis=1).mean()
    print(f'T={T}: E||y-mean||/E||y|| = {num/den:.3f}')
