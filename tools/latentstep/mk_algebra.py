#!/usr/bin/env python3
"""Hand-built (zero-shot, no fit) diagonal maps fout -> post-token_embd_norm space."""
import os, numpy as np, struct
from fit import gguf_open, load_f32, save_wav
m=os.environ.get('INK_MODEL', '/models/Inkling-2-Mini-AD-IQ4_XS.gguf')
kvs,tensors,data=gguf_open(m)
tok=load_f32(m,tensors,data,'token_embd_norm.weight')
out=load_f32(m,tensors,data,'output_norm.weight')
W=np.diag((tok/out)).astype(np.float32)
save_wav('art/diag_ratio.wav', W, gamma=44.976)
print('tok_norm norm', np.linalg.norm(tok), 'output_norm norm', np.linalg.norm(out))
