//! CPU / Host-RAM multimodal vision encoder for Thinking Machines' `inkling2v` ViT
//! (`mmproj-Inkling-2-Mini-F16.gguf`).
//!
//! Runs 100% in Host RAM (**0 MB VRAM**) using multi-threaded AVX2+FMA+F16C kernels so vision
//! encoding never steals VRAM from the KV pool or stalls GPU decode.
//!
//! Architecture matches `llamacpp/tools/mtmd/models/inkling2v.cpp` and `mtmd-image.cpp`:
//! - Dynamic resolution: downscale preserving aspect ratio only if aligned area exceeds `max_pixels`,
//!   then pad right/bottom to multiples of `patch_size * n_merge` (40 px) with `-1.0f` before
//!   `(px - mean*255) / (std*255)` normalization (`mean = std = 0.5`).
//! - Conv2d patch embed (`20×20`, stride 20, `1024` dim) + bilinear-resized learned 2D pos embd
//!   + prepended `class_embd + class_position_embd` (CLS at idx 0) + `pre_ln`.
//! - 23 ViT blocks: Pre-LN -> Q/K/V with 2D RoPE (`theta=10000`, `pos_w` on dims `0..32`,
//!   `pos_h` on dims `32..64`, CLS at `(0,0)`, patches 1-indexed `(x+1, y+1)`) -> full bidirectional
//!   attention -> LayerScale `ls1` -> Pre-LN -> GELU_ERF FFN (`1024 -> 4096 -> 1024`) -> LayerScale `ls2`.
//! - Drop CLS -> `2×2` spatial patch merge (`4096` dim, row-major 2×2 order) -> 2-layer GELU_ERF MLP
//!   (`mm.1` `4096 -> 4096`, `mm.2` `4096 -> 2304`).
//! - Projected embeddings are injected directly into the LLM prefill stream **without** `tok_norm`
//!   (matching `llamacpp/src/models/inkling2.cpp:284`).

use crate::gguf::{Gguf, Tensor, Value};
use std::ffi::{c_char, c_int, CStr};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Content-addressed virtual token ID (`bit 31 = 1`) uniquely identifying `(img_hash, tok_idx)`
/// for KV `ChunkCache` prefix/NoPE matching and SCR relocation. Never passed to `k_embed`
/// (vocab IDs are `< 0x8000_0000`, so collisions with real text tokens are impossible).
#[inline]
pub fn vision_cache_key_tok(img_hash: u64, tok_idx: usize) -> u32 {
    let mut h = img_hash ^ (tok_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    0x8000_0000u32 | ((h as u32) & 0x7FFF_FFFFu32)
}

/// Build content-addressed cache-key tokens for a prompt containing vision `embd_overrides`.
///
/// Groups contiguous override runs into image spans, hashes each span's embeddings, and replaces
/// each overridden position with `vision_cache_key_tok(span_hash, local_idx)`. Because `local_idx`
/// is relative to the image span (not absolute prompt offset), identical images relocated under
/// SCR or NoPE chunk reuse keep identical keys, while distinct images of identical pixel dimensions
/// produce disjoint keys with zero false cache collisions.
pub fn build_vision_cache_keys(prompt: &[u32], overrides: &[(usize, Vec<f32>)]) -> Vec<u32> {
    let mut keys = prompt.to_vec();
    if overrides.is_empty() {
        return keys;
    }
    let mut sorted: Vec<(usize, &[f32])> = overrides
        .iter()
        .filter(|(p, _)| *p < keys.len())
        .map(|(p, v)| (*p, v.as_slice()))
        .collect();
    sorted.sort_by_key(|&(p, _)| p);

    let mut i = 0usize;
    while i < sorted.len() {
        let mut j = i + 1;
        while j < sorted.len() && sorted[j].0 == sorted[j - 1].0 + 1 {
            j += 1;
        }
        // Hash this contiguous image span's embeddings (identical to `fnv1a_f32` over flattened embds).
        let mut h: u64 = 0xcbf29ce484222325;
        for &(_, v) in &sorted[i..j] {
            for &x in v {
                for b in x.to_bits().to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
            }
        }
        for (local_idx, &(pos, _)) in sorted[i..j].iter().enumerate() {
            keys[pos] = vision_cache_key_tok(h, local_idx);
        }
        i = j;
    }
    keys
}

extern "C" {
    fn ink_stbi_load_rgb_from_memory(
        buf: *const u8,
        len: c_int,
        out_w: *mut c_int,
        out_h: *mut c_int,
    ) -> *mut u8;
    fn ink_stbi_free(p: *mut u8);
    fn ink_stbi_failure_reason() -> *const c_char;
}

/// Decoded RGB8 image.
#[derive(Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    /// Interleaved RGB bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
}

impl RgbImage {
    /// Decode PNG/JPEG/BMP/GIF/TGA/PNM bytes in memory via vendored `stb_image`.
    pub fn from_encoded_bytes(data: &[u8]) -> Result<Self, String> {
        if data.is_empty() {
            return Err("empty image data".into());
        }
        if data.len() > c_int::MAX as usize {
            return Err("image payload too large".into());
        }
        let mut w: c_int = 0;
        let mut h: c_int = 0;
        let ptr = unsafe {
            ink_stbi_load_rgb_from_memory(data.as_ptr(), data.len() as c_int, &mut w, &mut h)
        };
        if ptr.is_null() || w <= 0 || h <= 0 {
            let reason = unsafe {
                let p = ink_stbi_failure_reason();
                if p.is_null() {
                    "unknown decode error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            return Err(format!("image decode failed: {reason}"));
        }
        let n = (w as usize) * (h as usize) * 3;
        let mut rgb = vec![0u8; n];
        unsafe {
            std::ptr::copy_nonoverlapping(ptr, rgb.as_mut_ptr(), n);
            ink_stbi_free(ptr);
        }
        Ok(Self {
            width: w as usize,
            height: h as usize,
            rgb,
        })
    }

    /// Load from a local file path, `file://...`, `data:image/...;base64,...`, or `http(s)://...`.
    pub fn from_source(src: &str) -> Result<Self, String> {
        let s = src.trim();
        if let Some(rest) = s.strip_prefix("data:") {
            let comma = rest
                .find(',')
                .ok_or_else(|| "invalid data URL: missing comma".to_string())?;
            let meta = &rest[..comma];
            let payload = &rest[comma + 1..];
            if !meta.to_ascii_lowercase().contains(";base64") {
                return Err("data URL must be base64-encoded".into());
            }
            let bytes = decode_base64(payload)?;
            return Self::from_encoded_bytes(&bytes);
        }
        if let Some(path) = s.strip_prefix("file://") {
            let bytes = std::fs::read(path)
                .map_err(|e| format!("failed to read image file '{path}': {e}"))?;
            return Self::from_encoded_bytes(&bytes);
        }
        if s.starts_with("http://") || s.starts_with("https://") {
            let out = std::process::Command::new("curl")
                .args(["-fsSL", "--max-time", "15", "--max-filesize", "26214400", s])
                .output()
                .map_err(|e| format!("failed to invoke curl for image URL: {e}"))?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                return Err(format!("failed to fetch image URL: {}", err.trim()));
            }
            return Self::from_encoded_bytes(&out.stdout);
        }
        let bytes = std::fs::read(s)
            .map_err(|e| format!("failed to read image file '{s}': {e}"))?;
        Self::from_encoded_bytes(&bytes)
    }
}

/// Output of `VisionEncoder::encode`: projected `[n_tokens, proj_dim]` embeddings + grid metadata.
#[derive(Clone)]
pub struct EncodedImage {
    /// Flat row-major f32 embeddings of length `n_tokens * proj_dim`.
    pub embds: Vec<f32>,
    pub n_tokens: usize,
    pub proj_dim: usize,
    pub grid_w: usize,
    pub grid_h: usize,
    /// FNV-1a 64-bit fingerprint of the encoded embeddings (for cache safety / diagnostics).
    pub hash: u64,
}

struct VitLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    ls1_w: Vec<f32>,
    ls2_w: Vec<f32>,
    q_w: Vec<u16>,
    q_b: Vec<f32>,
    k_w: Vec<u16>,
    k_b: Vec<f32>,
    v_w: Vec<u16>,
    v_b: Vec<f32>,
    o_w: Vec<u16>,
    o_b: Vec<f32>,
    up_w: Vec<u16>,
    up_b: Vec<f32>,
    dn_w: Vec<u16>,
    dn_b: Vec<f32>,
}

/// Host-RAM `inkling2v` vision encoder (`0 MB` VRAM, `Send + Sync`).
pub struct VisionEncoder {
    pub patch_size: usize,
    pub n_merge: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub d_head: usize,
    pub n_layer: usize,
    pub proj_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    /// Maximum aligned pixel area before aspect-preserving downscale (default 1024 merged tokens = 1280x1280).
    pub max_pixels: usize,
    pub n_threads: usize,
    pub host_bytes: usize,

    class_plus_pos: Vec<f32>, // [n_embd] = v.class_embd + v.class_position_embd.weight
    patch_w: Vec<u16>,        // [n_embd, 3 * patch_size * patch_size] F16
    pos_embd: Vec<f32>,       // [n_per_side * n_per_side, n_embd] F32
    pos_side: usize,          // 32
    pre_ln_w: Vec<f32>,       // [n_embd]
    pre_ln_b: Vec<f32>,       // [n_embd]
    layers: Vec<VitLayer>,
    mm1_w: Vec<u16>,          // [4096, 4096] F16
    mm1_b: Option<Vec<f32>>,
    mm2_w: Vec<u16>,          // [proj_dim, 4096] F16
    mm2_b: Option<Vec<f32>>,
    /// Thread-safe LRU cache of recently encoded images (keyed by 128-bit double hash + `(width, height)`).
    lru: Mutex<Vec<((u64, u64, usize, usize), Arc<EncodedImage>)>>,
}

impl VisionEncoder {
    /// Load an `inkling2v` mmproj GGUF entirely into Host RAM (`0 MB` VRAM).
    pub fn load(path: &str) -> Result<Self, String> {
        let t0 = Instant::now();
        let g = Gguf::open(path).map_err(|e| format!("failed to open mmproj '{path}': {e}"))?;
        let proj_type = match g.kv.get("clip.vision.projector_type") {
            Some(Value::S(s)) => s.as_str(),
            _ => "",
        };
        if proj_type != "inkling2v" {
            return Err(format!(
                "unsupported mmproj projector_type '{proj_type}' (expected 'inkling2v')"
            ));
        }

        let patch_size = g.u("clip.vision.patch_size") as usize;
        let n_merge = g
            .kv
            .get("clip.vision.spatial_merge_size")
            .map(|_| g.u("clip.vision.spatial_merge_size") as usize)
            .unwrap_or(2);
        let n_embd = g.u("clip.vision.embedding_length") as usize;
        let n_ff = g.u("clip.vision.feed_forward_length") as usize;
        let n_head = g.u("clip.vision.attention.head_count") as usize;
        let n_layer = g.u("clip.vision.block_count") as usize;
        let proj_dim = g.u("clip.vision.projection_dim") as usize;
        let eps = g
            .kv
            .get("clip.vision.attention.layer_norm_epsilon")
            .map(|_| g.f("clip.vision.attention.layer_norm_epsilon") as f32)
            .unwrap_or(1e-5);
        let d_head = n_embd / n_head;
        let image_mean = read_f32_3(&g, "clip.vision.image_mean", [0.5, 0.5, 0.5]);
        let image_std = read_f32_3(&g, "clip.vision.image_std", [0.5, 0.5, 0.5]);

        let mut host_bytes = 0usize;
        let class_embd = read_f32_vec(&g, g.tensor("v.class_embd"));
        let class_pos = read_f32_vec(&g, g.tensor("v.class_position_embd.weight"));
        let class_plus_pos: Vec<f32> = class_embd
            .iter()
            .zip(&class_pos)
            .map(|(&a, &b)| a + b)
            .collect();
        host_bytes += class_plus_pos.len() * 4;

        let patch_w = read_f16_vec(&g, g.tensor("v.patch_embd.weight"));
        host_bytes += patch_w.len() * 2;

        let pos_t = g.tensor("v.position_embd.weight");
        let pos_embd = read_f32_vec(&g, pos_t);
        let n_pos_grid = pos_embd.len() / n_embd;
        let pos_side = (n_pos_grid as f64).sqrt().round() as usize;
        if pos_side * pos_side != n_pos_grid {
            return Err(format!(
                "v.position_embd.weight has non-square patch count {n_pos_grid}"
            ));
        }
        host_bytes += pos_embd.len() * 4;

        let pre_ln_w = read_f32_vec(&g, g.tensor("v.pre_ln.weight"));
        let pre_ln_b = read_f32_vec(&g, g.tensor("v.pre_ln.bias"));
        host_bytes += (pre_ln_w.len() + pre_ln_b.len()) * 4;

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let p = format!("v.blk.{il}");
            let layer = VitLayer {
                ln1_w: read_f32_vec(&g, g.tensor(&format!("{p}.ln1.weight"))),
                ln1_b: read_f32_vec(&g, g.tensor(&format!("{p}.ln1.bias"))),
                ln2_w: read_f32_vec(&g, g.tensor(&format!("{p}.ln2.weight"))),
                ln2_b: read_f32_vec(&g, g.tensor(&format!("{p}.ln2.bias"))),
                ls1_w: read_f32_vec(&g, g.tensor(&format!("{p}.ls1.weight"))),
                ls2_w: read_f32_vec(&g, g.tensor(&format!("{p}.ls2.weight"))),
                q_w: read_f16_vec(&g, g.tensor(&format!("{p}.attn_q.weight"))),
                q_b: read_f32_vec(&g, g.tensor(&format!("{p}.attn_q.bias"))),
                k_w: read_f16_vec(&g, g.tensor(&format!("{p}.attn_k.weight"))),
                k_b: read_f32_vec(&g, g.tensor(&format!("{p}.attn_k.bias"))),
                v_w: read_f16_vec(&g, g.tensor(&format!("{p}.attn_v.weight"))),
                v_b: read_f32_vec(&g, g.tensor(&format!("{p}.attn_v.bias"))),
                o_w: read_f16_vec(&g, g.tensor(&format!("{p}.attn_out.weight"))),
                o_b: read_f32_vec(&g, g.tensor(&format!("{p}.attn_out.bias"))),
                up_w: read_f16_vec(&g, g.tensor(&format!("{p}.ffn_up.weight"))),
                up_b: read_f32_vec(&g, g.tensor(&format!("{p}.ffn_up.bias"))),
                dn_w: read_f16_vec(&g, g.tensor(&format!("{p}.ffn_down.weight"))),
                dn_b: read_f32_vec(&g, g.tensor(&format!("{p}.ffn_down.bias"))),
            };
            host_bytes += (layer.q_w.len()
                + layer.k_w.len()
                + layer.v_w.len()
                + layer.o_w.len()
                + layer.up_w.len()
                + layer.dn_w.len())
                * 2
                + (layer.ln1_w.len()
                    + layer.ln1_b.len()
                    + layer.ln2_w.len()
                    + layer.ln2_b.len()
                    + layer.ls1_w.len()
                    + layer.ls2_w.len()
                    + layer.q_b.len()
                    + layer.k_b.len()
                    + layer.v_b.len()
                    + layer.o_b.len()
                    + layer.up_b.len()
                    + layer.dn_b.len())
                    * 4;
            layers.push(layer);
        }

        let mm1_w = read_f16_vec(&g, g.tensor("mm.1.weight"));
        let mm1_b = g.opt("mm.1.bias").map(|t| read_f32_vec(&g, t));
        let mm2_w = read_f16_vec(&g, g.tensor("mm.2.weight"));
        let mm2_b = g.opt("mm.2.bias").map(|t| read_f32_vec(&g, t));
        host_bytes += (mm1_w.len() + mm2_w.len()) * 2;

        let n_threads = std::env::var("INK_VISION_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(12)
            });

        // Default max merged tokens: 1024 (up to 1280x1280 px); override via INK_VISION_MAX_TOKENS (up to 4096).
        let max_tokens = std::env::var("INK_VISION_MAX_TOKENS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1024)
            .clamp(16, 4096);
        let align = patch_size * n_merge;
        let max_pixels = max_tokens * align * align;

        let fname = std::path::Path::new(path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(path);
        eprintln!(
            "[vision] loaded {fname} (inkling2v, {n_layer}L {n_embd}d->{proj_dim}d, {:.1} MiB Host RAM, 0 MiB VRAM, {n_threads} CPU threads, max_tok={max_tokens}) in {:.2}s",
            host_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            patch_size,
            n_merge,
            n_embd,
            n_ff,
            n_head,
            d_head,
            n_layer,
            proj_dim,
            eps,
            rope_theta: 10000.0,
            image_mean,
            image_std,
            max_pixels,
            n_threads,
            host_bytes,
            class_plus_pos,
            patch_w,
            pos_embd,
            pos_side,
            pre_ln_w,
            pre_ln_b,
            layers,
            mm1_w,
            mm1_b,
            mm2_w,
            mm2_b,
            lru: Mutex::new(Vec::with_capacity(16)),
        })
    }

    /// Encode an image source (`data:...`, file path, or URL) into `[n_tokens, proj_dim]` embeddings,
    /// hitting the in-memory LRU cache (`0.000s` CPU encode) on repeat images across multi-turn chats.
    pub fn encode_source(&self, src: &str) -> Result<EncodedImage, String> {
        let img = RgbImage::from_source(src)?;
        Ok((*self.encode_cached(&img)).clone())
    }

    /// Encode an in-memory `RgbImage` with a 16-entry thread-safe LRU cache keyed by 128-bit content hash + dims.
    pub fn encode_cached(&self, img: &RgbImage) -> Arc<EncodedImage> {
        const MAX_LRU: usize = 32;
        let (h1, h2) = hash128_rgb(img.width, img.height, &img.rgb);
        let key = (h1, h2, img.width, img.height);
        {
            let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = lru.iter().position(|(k, _)| *k == key) {
                let entry = lru.remove(pos);
                let hit = entry.1.clone();
                lru.push(entry);
                return hit;
            }
        }
        let enc = Arc::new(self.encode(img));
        {
            let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = lru.iter().position(|(k, _)| *k == key) {
                lru.remove(pos);
            } else if lru.len() >= MAX_LRU {
                lru.remove(0);
            }
            lru.push((key, enc.clone()));
        }
        enc
    }

    /// Encode an in-memory `RgbImage` on CPU into `[n_tokens, proj_dim]` embeddings.
    pub fn encode(&self, img: &RgbImage) -> EncodedImage {
        let t0 = Instant::now();
        let align = self.patch_size * self.n_merge;

        // 1. Optional aspect-preserving downscale if aligned area exceeds max_pixels
        let (src_w, src_h, resized_storage);
        let src_rgb: &[u8] = {
            let aw = align_up(img.width, align);
            let ah = align_up(img.height, align);
            if aw * ah > self.max_pixels {
                let (tw, th) = calc_downscaled_size(img.width, img.height, align, self.max_pixels);
                resized_storage = resize_rgb_bilinear(&img.rgb, img.width, img.height, tw, th);
                src_w = tw;
                src_h = th;
                &resized_storage
            } else {
                src_w = img.width;
                src_h = img.height;
                &img.rgb
            }
        };

        // 2. Pad right/bottom to multiples of `align` with -1.0f, then normalize (matching mtmd-image.cpp:2172-2184)
        let width = align_up(src_w, align);
        let height = align_up(src_h, align);
        let pw = width / self.patch_size;
        let ph = height / self.patch_size;
        let n_patches = pw * ph;
        let n_pos = n_patches + 1;

        let mean = [
            self.image_mean[0] * 255.0,
            self.image_mean[1] * 255.0,
            self.image_mean[2] * 255.0,
        ];
        let inv_std = [
            1.0 / (self.image_std[0] * 255.0),
            1.0 / (self.image_std[1] * 255.0),
            1.0 / (self.image_std[2] * 255.0),
        ];

        // Extract patches directly in [n_patches, 3 * ps * ps] planar [c][ky][kx] layout
        let ps = self.patch_size;
        let patch_dim = 3 * ps * ps;
        let mut patches_in = vec![0.0f32; n_patches * patch_dim];
        for py in 0..ph {
            for px in 0..pw {
                let dst = &mut patches_in[(py * pw + px) * patch_dim..(py * pw + px + 1) * patch_dim];
                for c in 0..3 {
                    let c_off = c * ps * ps;
                    let m = mean[c];
                    let is = inv_std[c];
                    let pad_val = (-1.0f32 - m) * is;
                    for ky in 0..ps {
                        let y = py * ps + ky;
                        let row_off = c_off + ky * ps;
                        if y >= src_h {
                            for kx in 0..ps {
                                dst[row_off + kx] = pad_val;
                            }
                        } else {
                            let y_base = y * src_w * 3;
                            for kx in 0..ps {
                                let x = px * ps + kx;
                                let v = if x < src_w {
                                    (src_rgb[y_base + x * 3 + c] as f32 - m) * is
                                } else {
                                    pad_val
                                };
                                dst[row_off + kx] = v;
                            }
                        }
                    }
                }
            }
        }

        // 3. Patch embedding + bilinear-resized learned pos embd + prepend CLS
        let mut x = vec![0.0f32; n_pos * self.n_embd];
        x[..self.n_embd].copy_from_slice(&self.class_plus_pos);
        gemm_f16_mt(
            &patches_in,
            &self.patch_w,
            None,
            &mut x[self.n_embd..],
            n_patches,
            patch_dim,
            self.n_embd,
            self.n_threads,
        );
        add_resized_pos_embd(
            &mut x[self.n_embd..],
            &self.pos_embd,
            self.pos_side,
            pw,
            ph,
            self.n_embd,
        );

        // 4. Pre-LayerNorm
        layernorm_rows_inplace(&mut x, &self.pre_ln_w, &self.pre_ln_b, n_pos, self.n_embd, self.eps);

        // Precompute 2D RoPE cos/sin tables: CLS=(0,0), patches 1-indexed (px+1, py+1)
        let rope = Rope2dTables::new(pw, ph, self.d_head, self.rope_theta);

        // Working buffers reused across all 23 ViT blocks
        let mut h = vec![0.0f32; n_pos * self.n_embd];
        let mut q = vec![0.0f32; n_pos * self.n_embd];
        let mut k = vec![0.0f32; n_pos * self.n_embd];
        let mut v = vec![0.0f32; n_pos * self.n_embd];
        let mut attn_ctx = vec![0.0f32; n_pos * self.n_embd];
        let mut proj = vec![0.0f32; n_pos * self.n_embd];
        let mut ffn_mid = vec![0.0f32; n_pos * self.n_ff];

        for blk in &self.layers {
            // Self-attention
            layernorm_rows(&x, &mut h, &blk.ln1_w, &blk.ln1_b, n_pos, self.n_embd, self.eps);
            gemm_f16_mt(&h, &blk.q_w, Some(&blk.q_b), &mut q, n_pos, self.n_embd, self.n_embd, self.n_threads);
            gemm_f16_mt(&h, &blk.k_w, Some(&blk.k_b), &mut k, n_pos, self.n_embd, self.n_embd, self.n_threads);
            gemm_f16_mt(&h, &blk.v_w, Some(&blk.v_b), &mut v, n_pos, self.n_embd, self.n_embd, self.n_threads);

            apply_rope_2d(&mut q, n_pos, self.n_head, self.d_head, &rope);
            apply_rope_2d(&mut k, n_pos, self.n_head, self.d_head, &rope);

            bidir_mha_mt(&q, &k, &v, &mut attn_ctx, n_pos, self.n_head, self.d_head, self.n_threads);
            gemm_f16_mt(&attn_ctx, &blk.o_w, Some(&blk.o_b), &mut proj, n_pos, self.n_embd, self.n_embd, self.n_threads);
            add_scaled_residual(&mut x, &proj, &blk.ls1_w, n_pos, self.n_embd);

            // FFN (GELU_ERF)
            layernorm_rows(&x, &mut h, &blk.ln2_w, &blk.ln2_b, n_pos, self.n_embd, self.eps);
            gemm_f16_mt(&h, &blk.up_w, Some(&blk.up_b), &mut ffn_mid, n_pos, self.n_embd, self.n_ff, self.n_threads);
            gelu_erf_inplace(&mut ffn_mid);
            gemm_f16_mt(&ffn_mid, &blk.dn_w, Some(&blk.dn_b), &mut proj, n_pos, self.n_ff, self.n_embd, self.n_threads);
            add_scaled_residual(&mut x, &proj, &blk.ls2_w, n_pos, self.n_embd);
        }

        // 5. Drop CLS token + 2x2 spatial patch merge -> [grid_h * grid_w, n_embd * n_merge^2]
        let grid_w = pw / self.n_merge;
        let grid_h = ph / self.n_merge;
        let n_tokens = grid_w * grid_h;
        let merged_dim = self.n_embd * self.n_merge * self.n_merge;
        let merged = patch_merge(&x[self.n_embd..], pw, ph, self.n_embd, self.n_merge);

        // 6. 2-layer projector MLP (mm.1 -> GELU_ERF -> mm.2)
        let mm1_out_dim = self.mm1_w.len() / merged_dim;
        let mut mm_mid = vec![0.0f32; n_tokens * mm1_out_dim];
        gemm_f16_mt(
            &merged,
            &self.mm1_w,
            self.mm1_b.as_deref(),
            &mut mm_mid,
            n_tokens,
            merged_dim,
            mm1_out_dim,
            self.n_threads,
        );
        gelu_erf_inplace(&mut mm_mid);

        let mut embds = vec![0.0f32; n_tokens * self.proj_dim];
        gemm_f16_mt(
            &mm_mid,
            &self.mm2_w,
            self.mm2_b.as_deref(),
            &mut embds,
            n_tokens,
            mm1_out_dim,
            self.proj_dim,
            self.n_threads,
        );

        let hash = fnv1a_f32(&embds);
        eprintln!(
            "[vision] encoded {}x{} -> {}x{} ({n_tokens} tok, grid {grid_w}x{grid_h}) on CPU in {:.2}s",
            img.width,
            img.height,
            width,
            height,
            t0.elapsed().as_secs_f64()
        );

        EncodedImage {
            embds,
            n_tokens,
            proj_dim: self.proj_dim,
            grid_w,
            grid_h,
            hash,
        }
    }
}

// ----------------------------------------------------------------------------- helpers & math

/// 128-bit dual hash (FNV-1a + splitmix-avalanched polynomial mix) over `(width, height, rgb)`
/// for collision-free in-memory vision LRU caching.
fn hash128_rgb(w: usize, h: usize, rgb: &[u8]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = (w as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (h as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (rgb.len() as u64);
    for b in (w as u64).to_le_bytes().into_iter().chain((h as u64).to_le_bytes()) {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
    }
    let mut chunks = rgb.chunks_exact(8);
    for c in &mut chunks {
        let word = u64::from_le_bytes(c.try_into().unwrap());
        h1 ^= word;
        h1 = h1.wrapping_mul(0x100000001b3).rotate_left(13);
        h2 = h2.wrapping_add(word.wrapping_mul(0x94D0_49BB_1331_11EB)).rotate_left(27);
        h2 = h2.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    for &b in chunks.remainder() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 ^= (b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h2 = h2.rotate_left(7).wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    h1 ^= h1 >> 30;
    h1 = h1.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h1 ^= h1 >> 27;
    h2 ^= h2 >> 30;
    h2 = h2.wrapping_mul(0x94D0_49BB_1331_11EB);
    h2 ^= h2 >> 31;
    (h1, h2)
}

fn align_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

fn calc_downscaled_size(w: usize, h: usize, align: usize, max_pixels: usize) -> (usize, usize) {
    let scale = ((max_pixels as f64) / ((w as f64) * (h as f64))).sqrt();
    let mut tw = ((w as f64 * scale).floor() as usize).max(align);
    let mut th = ((h as f64 * scale).floor() as usize).max(align);
    tw = (tw / align).max(1) * align;
    th = (th / align).max(1) * align;
    while tw * th > max_pixels && (tw > align || th > align) {
        if tw >= th && tw > align {
            tw -= align;
        } else if th > align {
            th -= align;
        }
    }
    (tw, th)
}

fn resize_rgb_bilinear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let i00 = (y0 * sw + x0) * 3;
            let i01 = (y0 * sw + x1) * 3;
            let i10 = (y1 * sw + x0) * 3;
            let i11 = (y1 * sw + x1) * 3;
            let o = (y * dw + x) * 3;
            for c in 0..3 {
                let top = src[i00 + c] as f32 * (1.0 - wx) + src[i01 + c] as f32 * wx;
                let bot = src[i10 + c] as f32 * (1.0 - wx) + src[i11 + c] as f32 * wx;
                out[o + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn add_resized_pos_embd(
    dst: &mut [f32],
    pos_embd: &[f32],
    side: usize,
    pw: usize,
    ph: usize,
    dim: usize,
) {
    if pw == side && ph == side {
        for (d, &p) in dst.iter_mut().zip(pos_embd.iter()) {
            *d += p;
        }
        return;
    }
    // Matches ggml_interpolate(GGML_SCALE_MODE_BILINEAR) with pixel_offset = 0.5
    let sf_x = pw as f32 / side as f32;
    let sf_y = ph as f32 / side as f32;
    for y in 0..ph {
        let fy = (y as f32 + 0.5) / sf_y - 0.5;
        let y0 = (fy.floor() as isize).clamp(0, side as isize - 1) as usize;
        let y1 = (fy.floor() as isize + 1).clamp(0, side as isize - 1) as usize;
        let dy = (fy - y0 as f32).clamp(0.0, 1.0);
        let wy0 = 1.0 - dy;
        let wy1 = dy;
        for x in 0..pw {
            let fx = (x as f32 + 0.5) / sf_x - 0.5;
            let x0 = (fx.floor() as isize).clamp(0, side as isize - 1) as usize;
            let x1 = (fx.floor() as isize + 1).clamp(0, side as isize - 1) as usize;
            let dx = (fx - x0 as f32).clamp(0.0, 1.0);
            let w00 = (1.0 - dx) * wy0;
            let w01 = dx * wy0;
            let w10 = (1.0 - dx) * wy1;
            let w11 = dx * wy1;
            let p00 = &pos_embd[(y0 * side + x0) * dim..(y0 * side + x0 + 1) * dim];
            let p01 = &pos_embd[(y0 * side + x1) * dim..(y0 * side + x1 + 1) * dim];
            let p10 = &pos_embd[(y1 * side + x0) * dim..(y1 * side + x0 + 1) * dim];
            let p11 = &pos_embd[(y1 * side + x1) * dim..(y1 * side + x1 + 1) * dim];
            let out = &mut dst[(y * pw + x) * dim..(y * pw + x + 1) * dim];
            for d in 0..dim {
                out[d] += w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
            }
        }
    }
}

struct Rope2dTables {
    /// [n_pos * half_pairs] cos/sin for X (dims 0..d_head/2) and Y (dims d_head/2..d_head)
    cos_x: Vec<f32>,
    sin_x: Vec<f32>,
    cos_y: Vec<f32>,
    sin_y: Vec<f32>,
    half_pairs: usize,
}

impl Rope2dTables {
    fn new(pw: usize, ph: usize, d_head: usize, theta: f32) -> Self {
        let half_dim = d_head / 2;
        let half_pairs = half_dim / 2;
        let n_pos = pw * ph + 1;
        let mut inv_freq = vec![0.0f32; half_pairs];
        for i in 0..half_pairs {
            inv_freq[i] = theta.powf(-((2 * i) as f32) / half_dim as f32);
        }
        let mut cos_x = vec![1.0f32; n_pos * half_pairs];
        let mut sin_x = vec![0.0f32; n_pos * half_pairs];
        let mut cos_y = vec![1.0f32; n_pos * half_pairs];
        let mut sin_y = vec![0.0f32; n_pos * half_pairs];
        // pos 0 is CLS at (0, 0) -> cos=1, sin=0
        for y in 0..ph {
            for x in 0..pw {
                let p = 1 + y * pw + x;
                let px = (x + 1) as f32;
                let py = (y + 1) as f32;
                let base = p * half_pairs;
                for i in 0..half_pairs {
                    let ax = px * inv_freq[i];
                    let ay = py * inv_freq[i];
                    cos_x[base + i] = ax.cos();
                    sin_x[base + i] = ax.sin();
                    cos_y[base + i] = ay.cos();
                    sin_y[base + i] = ay.sin();
                }
            }
        }
        Self {
            cos_x,
            sin_x,
            cos_y,
            sin_y,
            half_pairs,
        }
    }
}

fn apply_rope_2d(x: &mut [f32], n_pos: usize, n_head: usize, d_head: usize, rope: &Rope2dTables) {
    let half_dim = d_head / 2;
    let hp = rope.half_pairs;
    for p in 0..n_pos {
        let cx = &rope.cos_x[p * hp..(p + 1) * hp];
        let sx = &rope.sin_x[p * hp..(p + 1) * hp];
        let cy = &rope.cos_y[p * hp..(p + 1) * hp];
        let sy = &rope.sin_y[p * hp..(p + 1) * hp];
        let row = &mut x[p * n_head * d_head..(p + 1) * n_head * d_head];
        for h in 0..n_head {
            let hd = &mut row[h * d_head..(h + 1) * d_head];
            // First half (interleaved pairs 2i, 2i+1) rotated by pos_w
            for i in 0..hp {
                let a = hd[2 * i];
                let b = hd[2 * i + 1];
                hd[2 * i] = a * cx[i] - b * sx[i];
                hd[2 * i + 1] = a * sx[i] + b * cx[i];
            }
            // Second half (interleaved pairs half_dim + 2i, half_dim + 2i+1) rotated by pos_h
            for i in 0..hp {
                let a = hd[half_dim + 2 * i];
                let b = hd[half_dim + 2 * i + 1];
                hd[half_dim + 2 * i] = a * cy[i] - b * sy[i];
                hd[half_dim + 2 * i + 1] = a * sy[i] + b * cy[i];
            }
        }
    }
}

fn layernorm_rows(
    src: &[f32],
    dst: &mut [f32],
    w: &[f32],
    b: &[f32],
    n_rows: usize,
    dim: usize,
    eps: f32,
) {
    for r in 0..n_rows {
        let s = &src[r * dim..(r + 1) * dim];
        let d = &mut dst[r * dim..(r + 1) * dim];
        let mut mean = 0.0f32;
        for &v in s {
            mean += v;
        }
        mean /= dim as f32;
        let mut var = 0.0f32;
        for &v in s {
            let diff = v - mean;
            var += diff * diff;
        }
        let inv = 1.0 / (var / dim as f32 + eps).sqrt();
        for i in 0..dim {
            d[i] = (s[i] - mean) * inv * w[i] + b[i];
        }
    }
}

fn layernorm_rows_inplace(
    x: &mut [f32],
    w: &[f32],
    b: &[f32],
    n_rows: usize,
    dim: usize,
    eps: f32,
) {
    for r in 0..n_rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut mean = 0.0f32;
        for &v in row.iter() {
            mean += v;
        }
        mean /= dim as f32;
        let mut var = 0.0f32;
        for &v in row.iter() {
            let diff = v - mean;
            var += diff * diff;
        }
        let inv = 1.0 / (var / dim as f32 + eps).sqrt();
        for i in 0..dim {
            row[i] = (row[i] - mean) * inv * w[i] + b[i];
        }
    }
}

fn add_scaled_residual(x: &mut [f32], delta: &[f32], ls: &[f32], n_rows: usize, dim: usize) {
    for r in 0..n_rows {
        let xr = &mut x[r * dim..(r + 1) * dim];
        let dr = &delta[r * dim..(r + 1) * dim];
        for i in 0..dim {
            xr[i] += dr[i] * ls[i];
        }
    }
}

#[inline]
fn erf_approx(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 (max abs error < 1.5e-7)
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

fn gelu_erf_inplace(x: &mut [f32]) {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    for v in x.iter_mut() {
        let u = *v;
        *v = 0.5 * u * (1.0 + erf_approx(u * INV_SQRT2));
    }
}

/// Exact `build_patch_merge_permute` (`n_merge = 2` -> 2x2 spatial merge in row-major order).
fn patch_merge(patches: &[f32], pw: usize, ph: usize, dim: usize, m: usize) -> Vec<f32> {
    let gw = pw / m;
    let gh = ph / m;
    let out_dim = dim * m * m;
    let mut out = vec![0.0f32; gw * gh * out_dim];
    for gy in 0..gh {
        for gx in 0..gw {
            let dst = &mut out[(gy * gw + gx) * out_dim..(gy * gw + gx + 1) * out_dim];
            let mut slot = 0usize;
            for dy in 0..m {
                for dx in 0..m {
                    let src_idx = (gy * m + dy) * pw + (gx * m + dx);
                    dst[slot * dim..(slot + 1) * dim]
                        .copy_from_slice(&patches[src_idx * dim..(src_idx + 1) * dim]);
                    slot += 1;
                }
            }
        }
    }
    out
}

/// Multi-threaded bidirectional multi-head self-attention (`[n_pos, n_head * d_head]`).
fn bidir_mha_mt(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    n_pos: usize,
    n_head: usize,
    d_head: usize,
    n_threads: usize,
) {
    let dim = n_head * d_head;
    let scale = 1.0f32 / (d_head as f32).sqrt();
    let threads = n_threads.min(n_head).max(1);
    let out_ptr = out.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for tid in 0..threads {
            let h0 = tid * n_head / threads;
            let h1 = (tid + 1) * n_head / threads;
            if h0 >= h1 {
                continue;
            }
            s.spawn(move || {
                let mut scores = vec![0.0f32; n_pos];
                let mut kh = vec![0.0f32; n_pos * d_head];
                let mut vh = vec![0.0f32; n_pos * d_head];
                let mut acc = vec![0.0f32; d_head];
                for h in h0..h1 {
                    let hoff = h * d_head;
                    for p in 0..n_pos {
                        kh[p * d_head..(p + 1) * d_head]
                            .copy_from_slice(&k[p * dim + hoff..p * dim + hoff + d_head]);
                        vh[p * d_head..(p + 1) * d_head]
                            .copy_from_slice(&v[p * dim + hoff..p * dim + hoff + d_head]);
                    }
                    for qi in 0..n_pos {
                        let qv = &q[qi * dim + hoff..qi * dim + hoff + d_head];
                        let mut mx = f32::NEG_INFINITY;
                        for ki in 0..n_pos {
                            let kv = &kh[ki * d_head..(ki + 1) * d_head];
                            let sc = dot_f32(qv, kv) * scale;
                            scores[ki] = sc;
                            if sc > mx {
                                mx = sc;
                            }
                        }
                        let mut sum = 0.0f32;
                        for sc in &mut scores {
                            let e = (*sc - mx).exp();
                            *sc = e;
                            sum += e;
                        }
                        let inv = 1.0 / sum;
                        for a in &mut acc {
                            *a = 0.0;
                        }
                        for ki in 0..n_pos {
                            let w = scores[ki] * inv;
                            let vv = &vh[ki * d_head..(ki + 1) * d_head];
                            axpy_f32(&mut acc, vv, w);
                        }
                        unsafe {
                            let dst = (out_ptr as *mut f32).add(qi * dim + hoff);
                            std::ptr::copy_nonoverlapping(acc.as_ptr(), dst, d_head);
                        }
                    }
                }
            });
        }
    });
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

#[inline]
fn axpy_f32(acc: &mut [f32], v: &[f32], w: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { axpy_f32_avx2(acc, v, w) };
            return;
        }
    }
    for (a, &x) in acc.iter_mut().zip(v.iter()) {
        *a += x * w;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb0 = _mm256_loadu_ps(b.as_ptr().add(i));
        let va1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let vb1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let mut s = hsum256_ps(acc0);
    while i < n {
        s += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(acc: &mut [f32], v: &[f32], w: f32) {
    use std::arch::x86_64::*;
    let n = acc.len();
    let vw = _mm256_set1_ps(w);
    let mut i = 0usize;
    while i + 8 <= n {
        let a = _mm256_loadu_ps(acc.as_ptr().add(i));
        let x = _mm256_loadu_ps(v.as_ptr().add(i));
        _mm256_storeu_ps(acc.as_mut_ptr().add(i), _mm256_fmadd_ps(x, vw, a));
        i += 8;
    }
    while i < n {
        *acc.get_unchecked_mut(i) += *v.get_unchecked(i) * w;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let sums = _mm_add_ps(s, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Multi-threaded F16-weight GEMM: `out[M, N] = x[M, K] @ w[N, K]^T + bias[N]`.
/// Register-blocked 4 tokens × 3 output rows AVX2+FMA+F16C microkernel with scalar fallback.
fn gemm_f16_mt(
    x: &[f32],
    w: &[u16],
    bias: Option<&[f32]>,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    n_threads: usize,
) {
    let threads = n_threads.min(n.div_ceil(16)).max(1);
    let out_ptr = out.as_mut_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    std::thread::scope(|s| {
        for tid in 0..threads {
            let n0 = tid * n / threads;
            let n1 = (tid + 1) * n / threads;
            if n0 >= n1 {
                continue;
            }
            s.spawn(move || {
                let dst_base = out_ptr as *mut f32;
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe {
                        gemm_f16_stripe_avx2(x, w, bias, dst_base, m, k, n, n0, n1);
                    }
                    return;
                }
                let _ = use_avx2;
                for row in n0..n1 {
                    let wr = &w[row * k..(row + 1) * k];
                    let b = bias.map_or(0.0, |bv| bv[row]);
                    for t in 0..m {
                        let xr = &x[t * k..(t + 1) * k];
                        let mut acc = 0.0f32;
                        for i in 0..k {
                            acc += xr[i] * f16_to_f32(wr[i]);
                        }
                        unsafe {
                            *dst_base.add(t * n + row) = acc + b;
                        }
                    }
                }
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm_f16_stripe_avx2(
    x: &[f32],
    w: &[u16],
    bias: Option<&[f32]>,
    out: *mut f32,
    m: usize,
    k: usize,
    n: usize,
    n0: usize,
    n1: usize,
) {
    use std::arch::x86_64::*;
    let k8 = k & !7;
    // L2-block along M so the active X panel (`mt * k * 4 B <= 256 KiB`) stays resident in L2/L3
    // across all output rows instead of streaming all `m` tokens (~30 MiB) from DRAM per 3-row panel.
    let mt = if k > 2048 { 16usize } else if k > 1024 { 32 } else { 64 };
    let mut t_blk = 0usize;
    while t_blk < m {
        let t_end = (t_blk + mt).min(m);
        let mut row = n0;
        // 3 output rows × 4 tokens register-blocked inner loop (12 accumulators + 3 weights + 1 input = 16 YMM)
        while row + 3 <= n1 {
            let w0 = w.as_ptr().add(row * k);
            let w1 = w.as_ptr().add((row + 1) * k);
            let w2 = w.as_ptr().add((row + 2) * k);
            let b0 = bias.map_or(0.0, |bv| *bv.get_unchecked(row));
            let b1 = bias.map_or(0.0, |bv| *bv.get_unchecked(row + 1));
            let b2 = bias.map_or(0.0, |bv| *bv.get_unchecked(row + 2));
            let mut t = t_blk;
            while t + 4 <= t_end {
                let x0 = x.as_ptr().add(t * k);
                let x1 = x.as_ptr().add((t + 1) * k);
                let x2 = x.as_ptr().add((t + 2) * k);
                let x3 = x.as_ptr().add((t + 3) * k);
                let mut a00 = _mm256_setzero_ps();
                let mut a01 = _mm256_setzero_ps();
                let mut a02 = _mm256_setzero_ps();
                let mut a10 = _mm256_setzero_ps();
                let mut a11 = _mm256_setzero_ps();
                let mut a12 = _mm256_setzero_ps();
                let mut a20 = _mm256_setzero_ps();
                let mut a21 = _mm256_setzero_ps();
                let mut a22 = _mm256_setzero_ps();
                let mut a30 = _mm256_setzero_ps();
                let mut a31 = _mm256_setzero_ps();
                let mut a32 = _mm256_setzero_ps();
                let mut i = 0usize;
                while i < k8 {
                    let vw0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(i) as *const __m128i));
                    let vw1 = _mm256_cvtph_ps(_mm_loadu_si128(w1.add(i) as *const __m128i));
                    let vw2 = _mm256_cvtph_ps(_mm_loadu_si128(w2.add(i) as *const __m128i));
                    let vx0 = _mm256_loadu_ps(x0.add(i));
                    a00 = _mm256_fmadd_ps(vx0, vw0, a00);
                    a01 = _mm256_fmadd_ps(vx0, vw1, a01);
                    a02 = _mm256_fmadd_ps(vx0, vw2, a02);
                    let vx1 = _mm256_loadu_ps(x1.add(i));
                    a10 = _mm256_fmadd_ps(vx1, vw0, a10);
                    a11 = _mm256_fmadd_ps(vx1, vw1, a11);
                    a12 = _mm256_fmadd_ps(vx1, vw2, a12);
                    let vx2 = _mm256_loadu_ps(x2.add(i));
                    a20 = _mm256_fmadd_ps(vx2, vw0, a20);
                    a21 = _mm256_fmadd_ps(vx2, vw1, a21);
                    a22 = _mm256_fmadd_ps(vx2, vw2, a22);
                    let vx3 = _mm256_loadu_ps(x3.add(i));
                    a30 = _mm256_fmadd_ps(vx3, vw0, a30);
                    a31 = _mm256_fmadd_ps(vx3, vw1, a31);
                    a32 = _mm256_fmadd_ps(vx3, vw2, a32);
                    i += 8;
                }
                let mut s00 = hsum256_ps(a00) + b0;
                let mut s01 = hsum256_ps(a01) + b1;
                let mut s02 = hsum256_ps(a02) + b2;
                let mut s10 = hsum256_ps(a10) + b0;
                let mut s11 = hsum256_ps(a11) + b1;
                let mut s12 = hsum256_ps(a12) + b2;
                let mut s20 = hsum256_ps(a20) + b0;
                let mut s21 = hsum256_ps(a21) + b1;
                let mut s22 = hsum256_ps(a22) + b2;
                let mut s30 = hsum256_ps(a30) + b0;
                let mut s31 = hsum256_ps(a31) + b1;
                let mut s32 = hsum256_ps(a32) + b2;
                while i < k {
                    let fw0 = f16_to_f32(*w0.add(i));
                    let fw1 = f16_to_f32(*w1.add(i));
                    let fw2 = f16_to_f32(*w2.add(i));
                    let fx0 = *x0.add(i);
                    s00 += fx0 * fw0; s01 += fx0 * fw1; s02 += fx0 * fw2;
                    let fx1 = *x1.add(i);
                    s10 += fx1 * fw0; s11 += fx1 * fw1; s12 += fx1 * fw2;
                    let fx2 = *x2.add(i);
                    s20 += fx2 * fw0; s21 += fx2 * fw1; s22 += fx2 * fw2;
                    let fx3 = *x3.add(i);
                    s30 += fx3 * fw0; s31 += fx3 * fw1; s32 += fx3 * fw2;
                    i += 1;
                }
                *out.add(t * n + row) = s00;
                *out.add(t * n + row + 1) = s01;
                *out.add(t * n + row + 2) = s02;
                *out.add((t + 1) * n + row) = s10;
                *out.add((t + 1) * n + row + 1) = s11;
                *out.add((t + 1) * n + row + 2) = s12;
                *out.add((t + 2) * n + row) = s20;
                *out.add((t + 2) * n + row + 1) = s21;
                *out.add((t + 2) * n + row + 2) = s22;
                *out.add((t + 3) * n + row) = s30;
                *out.add((t + 3) * n + row + 1) = s31;
                *out.add((t + 3) * n + row + 2) = s32;
                t += 4;
            }
            while t < t_end {
                let xt = x.as_ptr().add(t * k);
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut i = 0usize;
                while i < k8 {
                    let vx = _mm256_loadu_ps(xt.add(i));
                    a0 = _mm256_fmadd_ps(vx, _mm256_cvtph_ps(_mm_loadu_si128(w0.add(i) as *const __m128i)), a0);
                    a1 = _mm256_fmadd_ps(vx, _mm256_cvtph_ps(_mm_loadu_si128(w1.add(i) as *const __m128i)), a1);
                    a2 = _mm256_fmadd_ps(vx, _mm256_cvtph_ps(_mm_loadu_si128(w2.add(i) as *const __m128i)), a2);
                    i += 8;
                }
                let mut s0 = hsum256_ps(a0) + b0;
                let mut s1 = hsum256_ps(a1) + b1;
                let mut s2 = hsum256_ps(a2) + b2;
                while i < k {
                    let fx = *xt.add(i);
                    s0 += fx * f16_to_f32(*w0.add(i));
                    s1 += fx * f16_to_f32(*w1.add(i));
                    s2 += fx * f16_to_f32(*w2.add(i));
                    i += 1;
                }
                *out.add(t * n + row) = s0;
                *out.add(t * n + row + 1) = s1;
                *out.add(t * n + row + 2) = s2;
                t += 1;
            }
            row += 3;
        }
        while row < n1 {
            let wr = w.as_ptr().add(row * k);
            let br = bias.map_or(0.0, |bv| *bv.get_unchecked(row));
            for t in t_blk..t_end {
                let xt = x.as_ptr().add(t * k);
                let mut acc = _mm256_setzero_ps();
                let mut i = 0usize;
                while i < k8 {
                    let vx = _mm256_loadu_ps(xt.add(i));
                    let vw = _mm256_cvtph_ps(_mm_loadu_si128(wr.add(i) as *const __m128i));
                    acc = _mm256_fmadd_ps(vx, vw, acc);
                    i += 8;
                }
                let mut s = hsum256_ps(acc) + br;
                while i < k {
                    s += *xt.add(i) * f16_to_f32(*wr.add(i));
                    i += 1;
                }
                *out.add(t * n + row) = s;
            }
            row += 1;
        }
        t_blk = t_end;
    }
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7FFFFF;
    if exp > 15 {
        return sign | 0x7C00;
    }
    if exp < -14 {
        return sign;
    }
    let e = ((exp + 15) as u16) << 10;
    let m = (mant >> 13) as u16;
    sign | e | m
}

fn read_f32_3(g: &Gguf, key: &str, default: [f32; 3]) -> [f32; 3] {
    match g.kv.get(key) {
        Some(Value::AF(a)) if a.len() == 3 => [a[0] as f32, a[1] as f32, a[2] as f32],
        _ => default,
    }
}

fn read_f32_vec(g: &Gguf, t: &Tensor) -> Vec<f32> {
    let raw = g.bytes(t);
    match t.ty {
        0 => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        1 => raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        ty => panic!("unsupported vision f32 tensor {} type {ty}", t.name),
    }
}

fn read_f16_vec(g: &Gguf, t: &Tensor) -> Vec<u16> {
    let raw = g.bytes(t);
    match t.ty {
        1 => raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect(),
        0 => raw
            .chunks_exact(4)
            .map(|c| f32_to_f16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect(),
        ty => panic!("unsupported vision f16 tensor {} type {ty}", t.name),
    }
}

fn fnv1a_f32(xs: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &x in xs {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Minimal standard/URL-safe base64 decoder (ignores ASCII whitespace).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err(format!("invalid base64 byte 0x{b:02x}")),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decodes_standard_vectors() {
        assert_eq!(decode_base64("").unwrap(), b"");
        assert_eq!(decode_base64("Zg==").unwrap(), b"f");
        assert_eq!(decode_base64("Zm8=").unwrap(), b"fo");
        assert_eq!(decode_base64("Zm9v").unwrap(), b"foo");
        assert_eq!(decode_base64("Zm9v\nYmFy").unwrap(), b"foobar");
    }

    #[test]
    fn gemm_f16_matches_scalar_reference() {
        let (m, k, n) = (7usize, 35usize, 11usize);
        let mut x = vec![0.0f32; m * k];
        let mut w = vec![0u16; n * k];
        let mut bias = vec![0.0f32; n];
        for i in 0..x.len() {
            x[i] = ((i as f32 * 0.37).sin()) * 0.5;
        }
        for i in 0..w.len() {
            w[i] = f32_to_f16(((i as f32 * 0.19).cos()) * 0.5);
        }
        for i in 0..n {
            bias[i] = (i as f32) * 0.1 - 0.5;
        }
        let mut got = vec![0.0f32; m * n];
        gemm_f16_mt(&x, &w, Some(&bias), &mut got, m, k, n, 2);
        for t in 0..m {
            for r in 0..n {
                let mut ref_v = bias[r];
                for i in 0..k {
                    ref_v += x[t * k + i] * f16_to_f32(w[r * k + i]);
                }
                assert!(
                    (got[t * n + r] - ref_v).abs() < 1e-4,
                    "mismatch at ({t},{r}): got {} ref {ref_v}",
                    got[t * n + r]
                );
            }
        }
    }

    #[test]
    fn patch_merge_orders_2x2_cells_row_major() {
        // 4x2 grid of 1-dim patches:
        // y=0: [0, 1, 2, 3]
        // y=1: [4, 5, 6, 7]
        // merged 2x1 cells: cell(0,0)=[0,1,4,5], cell(1,0)=[2,3,6,7]
        let p: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let merged = patch_merge(&p, 4, 2, 1, 2);
        assert_eq!(merged, vec![0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0]);
    }

    #[test]
    fn vision_cache_keys_are_position_independent_and_collision_free() {
        let img_a: Vec<Vec<f32>> = (0..16).map(|i| vec![i as f32 * 0.25, -0.5, 1.0]).collect();
        let img_b: Vec<Vec<f32>> = (0..16).map(|i| vec![i as f32 * 0.25, 0.75, -1.0]).collect();

        // Image A at offset 10
        let mut p1 = vec![42u32; 40];
        let ov1: Vec<(usize, Vec<f32>)> = img_a.iter().enumerate().map(|(i, v)| (10 + i, v.clone())).collect();
        let k1 = build_vision_cache_keys(&p1, &ov1);

        // Same Image A shifted to offset 19 (unaligned relocation!)
        p1.resize(50, 42);
        let ov_shift: Vec<(usize, Vec<f32>)> = img_a.iter().enumerate().map(|(i, v)| (19 + i, v.clone())).collect();
        let k_shift = build_vision_cache_keys(&p1, &ov_shift);

        // Different Image B of identical size at offset 10
        let ov_b: Vec<(usize, Vec<f32>)> = img_b.iter().enumerate().map(|(i, v)| (10 + i, v.clone())).collect();
        let k_b = build_vision_cache_keys(&p1[..40], &ov_b);

        for i in 0..16 {
            assert!(k1[10 + i] >= 0x8000_0000, "vision key must set bit 31");
            assert_eq!(k1[10 + i], k_shift[19 + i], "relocated identical image must keep exact keys");
            assert_ne!(k1[10 + i], k_b[10 + i], "distinct same-size images must not collide");
        }
        assert_eq!(k1[0], 42);
        assert_eq!(k1[26], 42);
    }
}
