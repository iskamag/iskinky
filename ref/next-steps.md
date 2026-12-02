# After the kernel agents land

1. Tier policy by per-token cost (src/tier.rs, ~30 lines): rank tensors by `bytes_read_per_token /
   bytes_resident` instead of "experts only". `token_embd.weight` is read as ONE row per token
   (~2.3 KiB) but costs 260 MiB of VRAM, so it should be tiered before any expert (1/16 of its bytes
   per token). That frees ~260 MiB on the device, which brings one more 0.36 GiB expert tensor back
   into VRAM (~0.8 ms/token at the measured ~14 GB/s PCIe read rate). Order: token_embd (free),
   experts (1/16), then everything else (full read -- never tier).
2. If decode still lands short of 60 tok/s, the remaining lever is the 1.5 GB of weights read per
   token: attention projections (24 x 14 MiB) + lm_head (290 MiB) + 8/128 experts. A Q6_K lm_head at
   290 MiB is 20% of that; it is only read to produce logits, so sampling from a truncated vocabulary
   (top-k over a candidate slice) is not possible without changing the model, but a 8-bit re-quant of
   the lm_head would halve it at some quality cost.
3. Prefill past ~400 tok/s needs the MoE GEMM to stop being "many 64x32x2304 tiles": group all
   assignments of an expert into one GEMM (N up to 256+) either by widening the tile in
   `k_moe_route`/`Engine::gemm` or by a host-side per-expert loop over rocBLAS with the dequantized
   rows staged once.
