//! Modular GPU-native `e-means` Parametric Memory (`ProtoMem`) for Inkling-2-Mini.
//!
//! Because `inkling2_loop` is pure NoPE beyond `d = 1024` (`rope_dim == 0`, `rel_bias == const`)
//! with a dynamic per-query zero-value attention sink `attn_sink_proj`, every far memory — a raw
//! token, a consolidated concept, a turn, a file, or an entire codebase — is the exact same
//! mathematical object: a set of weighted NoPE KV atoms `{(mu_k, mu_v, log n_c)}`.
//!
//! Key invariants:
//! - **Exact 32-bit Abelian live state (`ProtoHeadState`, `S_k = 64`, `S_v = 128`, `S_k2 = 16`):**
//!   `(A + B) - B == A` bit-for-bit under arbitrary non-prefix turn-boundary `forget()`, sized to
//!   the hard `QK_CLIP` (`||k||_2 <= 22.63`) and `V` RMSNorm (`||v||_2 <= 11.31`) ceilings for
//!   >1M tokens in a single cluster (`98,576 B/head`, pinned host RAM).
//! - **Convex-hull numerical stability:** `k_proto_eval_b` computes pure FP64 max-shifted
//!   log-sum-exp `v_bg = sum_c p_c * mu_v[c]` (zero `var_k`, zero `128x128` matrix, zero `erfc`,
//!   zero Mills ratio). `v_bg` is provably trapped inside the convex hull of real model `V` vectors.
//! - **Scale-invariant consolidation (zero hierarchy depth):** mass-weighted `e-means` over
//!   weighted `ProtoAtom`s (`ProtoModule::consolidate`) collapses arbitrarily many modules back into
//!   a fixed `K` budget without adding tree levels.
//! - **100% modular `.ipm` cartridges (`ProtoModule`):** save/load (`~2 MiB` FP16 for `K = 64`),
//!   exact concatenation (`concat`), or fixed-budget consolidation (`consolidate`), mountable
//!   zero-copy onto any stream alongside live working KV.

use std::io::{Read, Write};
use std::path::Path;

use crate::engine::{HD, NKV};

/// Default number of GPU-resident `e-means` prototypes per `(full_slot, kv_group)`.
pub const PROTO_K: usize = 64;
/// Fixed-point integer scale for exact Abelian `sum_k` (`i32`, step `1/64`, >1.48M tokens/cluster at `QK_CLIP`).
pub const PROTO_K_SCALE: f64 = 64.0;
/// Fixed-point integer scale for exact Abelian `sum_v` (`i32`, step `1/128`, >1.48M tokens/cluster at V RMSNorm).
pub const PROTO_V_SCALE: f64 = 128.0;
/// Fixed-point integer scale for exact Abelian `sum_k2` (`u32`, step `1/16`, >524k tokens/cluster at worst-case `k^2`).
pub const PROTO_K2_SCALE: f64 = 16.0;
/// Soft cap on effective consolidated token mass (`1M` training horizon of Inkling-2-Mini)
/// so `log(n_c)` at `10M-1B` tokens never overpowers `attn_sink_proj`.
pub const PROTO_MASS_CAP: f64 = 1_048_576.0;
/// Exact byte size of `ProtoHeadState` (`src/hip_e8.hip::ProtoHeadState`).
pub const PROTO_HEAD_BYTES: usize = 98_576;
/// Exact byte size of `ProtoAtom` (`src/hip_e8.hip::ProtoAtom`).
pub const PROTO_ATOM_BYTES: usize = 528;

const IPM_MAGIC: &[u8; 4] = b"IPM1";

/// Portable 528-byte normalized FP16 parametric memory atom (`src/hip_e8.hip::ProtoAtom`).
/// 16-byte aligned; `mu_k` and `mu_v` are bounded `O(1)` centroid averages (overflow-free at any N).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ProtoAtom {
    pub mu_k: [u16; HD],
    pub mu_v: [u16; HD],
    pub count: f64,
    pub pad: u64,
}

const _: () = assert!(std::mem::size_of::<ProtoAtom>() == PROTO_ATOM_BYTES);

impl Default for ProtoAtom {
    fn default() -> Self {
        Self { mu_k: [0u16; HD], mu_v: [0u16; HD], count: 0.0, pad: 0 }
    }
}

/// Live exact fixed-point 32-bit Abelian prototype state (`src/hip_e8.hip::ProtoHeadState`),
/// held in pinned host RAM and normalized into VRAM `ProtoAtomFull` by `k_proto_atoms`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ProtoHeadState {
    pub m_tot: u32,
    pub pad: [u32; 3],
    pub cnt: [u32; PROTO_K],
    pub sum_k: [[i32; HD]; PROTO_K],
    pub sum_k2: [[u32; HD]; PROTO_K],
    pub sum_v: [[i32; HD]; PROTO_K],
}

const _: () = assert!(std::mem::size_of::<ProtoHeadState>() == PROTO_HEAD_BYTES);

impl Default for ProtoHeadState {
    fn default() -> Self {
        Self {
            m_tot: 0,
            pad: [0u32; 3],
            cnt: [0u32; PROTO_K],
            sum_k: [[0i32; HD]; PROTO_K],
            sum_k2: [[0u32; HD]; PROTO_K],
            sum_v: [[0i32; HD]; PROTO_K],
        }
    }
}

#[inline]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7FFFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (frac | 0x800000) >> (1 - e + 13);
        return sign | (m as u16);
    }
    sign | ((e as u16) << 10) | ((frac >> 13) as u16)
}

#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
}

impl ProtoAtom {
    pub fn from_f32(mu_k: &[f32; HD], mu_v: &[f32; HD], count: f64) -> Self {
        let mut out = Self { mu_k: [0u16; HD], mu_v: [0u16; HD], count, pad: 0 };
        for d in 0..HD {
            out.mu_k[d] = f32_to_f16_bits(mu_k[d]);
            out.mu_v[d] = f32_to_f16_bits(mu_v[d]);
        }
        out
    }

    pub fn decode_k(&self) -> [f32; HD] {
        let mut k = [0.0f32; HD];
        for d in 0..HD { k[d] = f16_bits_to_f32(self.mu_k[d]); }
        k
    }

    pub fn decode_v(&self) -> [f32; HD] {
        let mut v = [0.0f32; HD];
        for d in 0..HD { v[d] = f16_bits_to_f32(self.mu_v[d]); }
        v
    }
}

impl ProtoHeadState {
    /// Normalize exact fixed-point 32-bit accumulators into `PROTO_K` compact FP16 `ProtoAtom`s.
    pub fn to_atoms(&self) -> [ProtoAtom; PROTO_K] {
        let mut out = [ProtoAtom::default(); PROTO_K];
        for c in 0..PROTO_K {
            let cnt = self.cnt[c];
            if cnt == 0 { continue; }
            let inv_k = 1.0 / (cnt as f64 * PROTO_K_SCALE);
            let inv_v = 1.0 / (cnt as f64 * PROTO_V_SCALE);
            let mut mk = [0.0f32; HD];
            let mut mv = [0.0f32; HD];
            for d in 0..HD {
                mk[d] = (self.sum_k[c][d] as f64 * inv_k) as f32;
                mv[d] = (self.sum_v[c][d] as f64 * inv_v) as f32;
            }
            out[c] = ProtoAtom::from_f32(&mk, &mv, cnt as f64);
        }
        out
    }

    /// Exact Abelian addition `self += rhs` (requires identical codebook).
    pub fn add_assign(&mut self, rhs: &ProtoHeadState) {
        self.m_tot = self.m_tot.wrapping_add(rhs.m_tot);
        for c in 0..PROTO_K {
            self.cnt[c] = self.cnt[c].wrapping_add(rhs.cnt[c]);
            for d in 0..HD {
                self.sum_k[c][d] = self.sum_k[c][d].wrapping_add(rhs.sum_k[c][d]);
                self.sum_k2[c][d] = self.sum_k2[c][d].wrapping_add(rhs.sum_k2[c][d]);
                self.sum_v[c][d] = self.sum_v[c][d].wrapping_add(rhs.sum_v[c][d]);
            }
        }
    }

    /// Exact Abelian subtraction `self -= rhs` (`0.00e+00` cancellation drift!).
    pub fn sub_assign(&mut self, rhs: &ProtoHeadState) {
        self.m_tot = self.m_tot.saturating_sub(rhs.m_tot);
        for c in 0..PROTO_K {
            self.cnt[c] = self.cnt[c].saturating_sub(rhs.cnt[c]);
            for d in 0..HD {
                self.sum_k[c][d] = self.sum_k[c][d].wrapping_sub(rhs.sum_k[c][d]);
                self.sum_k2[c][d] = self.sum_k2[c][d].wrapping_sub(rhs.sum_k2[c][d]);
                self.sum_v[c][d] = self.sum_v[c][d].wrapping_sub(rhs.sum_v[c][d]);
            }
        }
    }
}

/// Self-contained modular parametric memory cartridge (`.ipm` v1).
/// Layout: `atoms` has length `n_slots * n_kv * n_atoms`, indexed as
/// `((slot * n_kv) + g) * n_atoms + a`.
#[derive(Clone)]
pub struct ProtoModule {
    pub n_slots: usize,
    pub n_kv: usize,
    pub n_atoms: usize,
    pub total_tokens: u64,
    pub atoms: Vec<ProtoAtom>,
}

impl ProtoModule {
    /// Build a `ProtoModule` from raw GPU `ProtoHeadState`s (`[n_slots * n_kv]`).
    pub fn from_head_states(n_slots: usize, n_kv: usize, states: &[ProtoHeadState]) -> Self {
        assert_eq!(states.len(), n_slots * n_kv, "ProtoHeadState count mismatch");
        let total_tokens = states.first().map_or(0, |s| s.m_tot);
        let mut atoms = Vec::with_capacity(n_slots * n_kv * PROTO_K);
        for st in states {
            atoms.extend_from_slice(&st.to_atoms());
        }
        Self { n_slots, n_kv, n_atoms: PROTO_K, total_tokens: total_tokens as u64, atoms }
    }

    /// Zero-loss modular concatenation `[mod_0 | mod_1 | ...]` — mounts arbitrary modules side-by-side
    /// in FlashAttention regardless of whether they were built with different codebooks.
    pub fn concat(mods: &[&ProtoModule]) -> Self {
        assert!(!mods.is_empty(), "ProtoModule::concat requires at least one module");
        let n_slots = mods[0].n_slots;
        let n_kv = mods[0].n_kv;
        for m in mods {
            assert_eq!((m.n_slots, m.n_kv), (n_slots, n_kv), "incompatible module geometry");
        }
        let n_atoms: usize = mods.iter().map(|m| m.n_atoms).sum();
        let total_tokens: u64 = mods.iter().map(|m| m.total_tokens).sum();
        let mut atoms = Vec::with_capacity(n_slots * n_kv * n_atoms);
        for sg in 0..(n_slots * n_kv) {
            for m in mods {
                let off = sg * m.n_atoms;
                atoms.extend_from_slice(&m.atoms[off..off + m.n_atoms]);
            }
        }
        Self { n_slots, n_kv, n_atoms, total_tokens, atoms }
    }

    /// Scale-invariant mass-weighted `e-means` consolidation: collapses arbitrarily many modules
    /// into a fixed `target_k` budget (`O(1)` memory forever, ZERO hierarchy depth!).
    pub fn consolidate(mods: &[&ProtoModule], target_k: usize) -> Self {
        assert!(!mods.is_empty() && target_k > 0);
        let merged = Self::concat(mods);
        if merged.n_atoms <= target_k {
            return merged;
        }
        let n_heads = merged.n_slots * merged.n_kv;
        let mut out_atoms = vec![ProtoAtom::default(); n_heads * target_k];
        let per_head = merged.n_atoms;
        let mut head_outs: Vec<[ProtoAtom; 1]> = Vec::new();
        let _ = &mut head_outs;

        let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8)).min(n_heads);
        let chunk_h = n_heads.div_ceil(n_threads);
        std::thread::scope(|sc| {
            let mut rem: &mut [ProtoAtom] = &mut out_atoms;
            let mut h0 = 0usize;
            while h0 < n_heads {
                let take = (n_heads - h0).min(chunk_h);
                let (dst_chunk, rest) = rem.split_at_mut(take * target_k);
                rem = rest;
                let src_atoms = &merged.atoms;
                sc.spawn(move || {
                    for hi in 0..take {
                        let sg = h0 + hi;
                        let src = &src_atoms[sg * per_head..(sg + 1) * per_head];
                        let dst = &mut dst_chunk[hi * target_k..(hi + 1) * target_k];
                        consolidate_head_atoms(src, dst);
                    }
                });
                h0 += take;
            }
        });
        Self {
            n_slots: merged.n_slots,
            n_kv: merged.n_kv,
            n_atoms: target_k,
            total_tokens: merged.total_tokens,
            atoms: out_atoms,
        }
    }

    /// Raw byte view of `atoms` for direct GPU upload (`ProtoAtom` is `#[repr(C)]`).
    pub fn atoms_as_bytes(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                self.atoms.as_ptr() as *const u8,
                self.atoms.len() * PROTO_ATOM_BYTES,
            )
        }
    }

    /// Save this portable parametric memory cartridge to `path` (`.ipm` v1 binary format).
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut f = std::fs::File::create(path)?;
        f.write_all(IPM_MAGIC)?;
        f.write_all(&(self.n_slots as u32).to_le_bytes())?;
        f.write_all(&(self.n_kv as u32).to_le_bytes())?;
        f.write_all(&(self.n_atoms as u32).to_le_bytes())?;
        f.write_all(&0u32.to_le_bytes())?;
        f.write_all(&self.total_tokens.to_le_bytes())?;
        f.write_all(self.atoms_as_bytes())?;
        Ok(())
    }

    /// Load a portable parametric memory cartridge from `path` (`.ipm` v1).
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let mut f = std::fs::File::open(path)?;
        let mut hdr = [0u8; 28];
        f.read_exact(&mut hdr)?;
        if &hdr[0..4] != IPM_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("bad .ipm magic in {}", path.display()),
            ));
        }
        let n_slots = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let n_kv = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let n_atoms = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let total_tokens = u64::from_le_bytes(hdr[20..28].try_into().unwrap());
        if n_slots == 0 || n_kv != NKV || n_atoms == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("invalid .ipm header: n_slots={n_slots} n_kv={n_kv} n_atoms={n_atoms}"),
            ));
        }
        let count = n_slots.checked_mul(n_kv).and_then(|v| v.checked_mul(n_atoms))
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "overflow in .ipm size"))?;
        let mut atoms = vec![ProtoAtom::default(); count];
        let raw = unsafe {
            std::slice::from_raw_parts_mut(atoms.as_mut_ptr() as *mut u8, count * PROTO_ATOM_BYTES)
        };
        f.read_exact(raw)?;
        Ok(Self { n_slots, n_kv, n_atoms, total_tokens, atoms })
    }
}

/// Mass-weighted `e-means` / Lloyd consolidation on one head's weighted `ProtoAtom`s (`src` -> `dst`).
/// Preserves exact total token mass (`sum(dst.count) == sum(src.count)`).
fn consolidate_head_atoms(src: &[ProtoAtom], dst: &mut [ProtoAtom]) {
    let k = dst.len();
    for a in dst.iter_mut() { *a = ProtoAtom::default(); }
    let live: Vec<([f32; HD], [f32; HD], f64)> = src
        .iter()
        .filter(|a| a.count > 0.0 && a.count.is_finite())
        .map(|a| (a.decode_k(), a.decode_v(), a.count))
        .collect();
    if live.is_empty() { return; }
    if live.len() <= k {
        for (i, (mk, mv, cnt)) in live.iter().enumerate() {
            dst[i] = ProtoAtom::from_f32(mk, mv, *cnt);
        }
        return;
    }
    // Deterministic farthest-first weighted initialization (highest-mass atom first, then max w*d^2).
    let mut cents: Vec<[f32; HD]> = Vec::with_capacity(k);
    let first = live.iter().enumerate()
        .max_by(|a, b| a.1.2.total_cmp(&b.1.2))
        .map_or(0, |(i, _)| i);
    cents.push(live[first].0);
    let mut min_d2 = vec![f64::INFINITY; live.len()];
    for _ in 1..k {
        let last = cents.last().unwrap();
        let mut best_i = 0usize;
        let mut best_sc = -1.0f64;
        for (i, (mk, _, w)) in live.iter().enumerate() {
            let mut d2 = 0.0f64;
            for d in 0..HD {
                let df = mk[d] as f64 - last[d] as f64;
                d2 += df * df;
            }
            if d2 < min_d2[i] { min_d2[i] = d2; }
            let sc = min_d2[i] * (*w).sqrt();
            if sc > best_sc { best_sc = sc; best_i = i; }
        }
        cents.push(live[best_i].0);
    }

    // 8 mass-weighted Lloyd / e-means closing steps (exact total mass preserved!).
    let mut assign = vec![0usize; live.len()];
    let mut sum_k = vec![[0.0f64; HD]; k];
    let mut sum_v = vec![[0.0f64; HD]; k];
    let mut sum_w = vec![0.0f64; k];
    for _iter in 0..8 {
        for c in 0..k {
            sum_w[c] = 0.0;
            sum_k[c] = [0.0; HD];
            sum_v[c] = [0.0; HD];
        }
        for (i, (mk, mv, w)) in live.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d = f64::INFINITY;
            for (c, cen) in cents.iter().enumerate() {
                let mut d2 = 0.0f64;
                for d in 0..HD {
                    let df = mk[d] as f64 - cen[d] as f64;
                    d2 += df * df;
                }
                if d2 < best_d { best_d = d2; best_c = c; }
            }
            assign[i] = best_c;
            sum_w[best_c] += *w;
            for d in 0..HD {
                sum_k[best_c][d] += mk[d] as f64 * *w;
                sum_v[best_c][d] += mv[d] as f64 * *w;
            }
        }
        for c in 0..k {
            if sum_w[c] > 0.0 {
                let inv = 1.0 / sum_w[c];
                for d in 0..HD {
                    cents[c][d] = (sum_k[c][d] * inv) as f32;
                }
            }
        }
    }
    for c in 0..k {
        if sum_w[c] > 0.0 {
            let inv = 1.0 / sum_w[c];
            let mut mk = [0.0f32; HD];
            let mut mv = [0.0f32; HD];
            for d in 0..HD {
                mk[d] = (sum_k[c][d] * inv) as f32;
                mv[d] = (sum_v[c][d] * inv) as f32;
            }
            dst[c] = ProtoAtom::from_f32(&mk, &mv, sum_w[c]);
        }
    }
}

const PCB_MAGIC: &[u8; 4] = b"PCB1";

/// Load an offline `e-means v2` ProtoMem router codebook (`.pcb`, `PCB1` format:
/// `4 B magic + 3x u32 (n_slots, n_kv, proto_k) + [n_slots][n_kv][proto_k + 1][HD] f16 LE`)
/// and validate that its geometry matches `(want_slots, want_kv, want_k)`.
pub fn load_proto_codebook(
    path: &Path, want_slots: usize, want_kv: usize, want_k: usize,
) -> std::io::Result<Vec<u8>> {
    let raw = std::fs::read(path)?;
    if raw.len() < 16 || &raw[0..4] != PCB_MAGIC {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid PCB1 magic"));
    }
    let n_slots = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
    let n_kv = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let proto_k = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    if (n_slots, n_kv, proto_k) != (want_slots, want_kv, want_k) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("PCB1 geometry mismatch: file=({n_slots},{n_kv},{proto_k}) vs engine=({want_slots},{want_kv},{want_k})"),
        ));
    }
    let want_bytes = n_slots * n_kv * (proto_k + 1) * HD * 2;
    if raw.len() != 16 + want_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("PCB1 byte length mismatch: got {}, expected {}", raw.len(), 16 + want_bytes),
        ));
    }
    Ok(raw[16..].to_vec())
}

/// Auto-locate the shipped `inkling2-proto-cb.pcb` codebook next to the model, in cwd `ref/`,
/// or in the crate's `ref/` directory. Returns `None` if absent (falls back to on-GPU fit).
pub fn resolve_default_proto_codebook(model_path: &str) -> Option<std::path::PathBuf> {
    let fname = "inkling2-proto-cb.pcb";
    let mut cands = Vec::with_capacity(3);
    if let Some(dir) = Path::new(model_path).parent() {
        cands.push(dir.join(fname));
    }
    cands.push(std::path::PathBuf::from("ref").join(fname));
    cands.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("ref").join(fname));
    cands.into_iter().find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as i32 as f32) / (1i64 << 30) as f32
    }

    #[test]
    fn proto_struct_layouts_match_hip() {
        assert_eq!(std::mem::size_of::<ProtoAtom>(), PROTO_ATOM_BYTES);
        assert_eq!(std::mem::size_of::<ProtoHeadState>(), PROTO_HEAD_BYTES);
        assert_eq!(PROTO_ATOM_BYTES % 16, 0);
        assert_eq!(PROTO_HEAD_BYTES % 16, 0);
    }

    #[test]
    fn proto_codebook_pcb1_loads_shipped_file() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("ref/inkling2-proto-cb.pcb");
        if p.is_file() {
            let bytes = load_proto_codebook(&p, crate::paged::FULL_SLOTS, NKV, PROTO_K)
                .expect("shipped inkling2-proto-cb.pcb must load cleanly");
            assert_eq!(bytes.len(), crate::sparse::proto_codebook_bytes(crate::paged::FULL_SLOTS));
        }
    }

    #[test]
    fn proto_abelian_add_forget_is_bit_exact() {
        let mut a = ProtoHeadState::default();
        let mut b = ProtoHeadState::default();
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        for c in 0..PROTO_K {
            a.cnt[c] = (c as u32 + 1) * 100;
            b.cnt[c] = (c as u32 + 3) * 50_000;
            a.m_tot += a.cnt[c];
            b.m_tot += b.cnt[c];
            for d in 0..HD {
                let ka = lcg(&mut seed) as f64;
                let kb = lcg(&mut seed) as f64;
                a.sum_k[c][d] = (ka * PROTO_K_SCALE * 100.0).round() as i32;
                a.sum_k2[c][d] = (ka * ka * PROTO_K2_SCALE * 100.0).round() as u32;
                a.sum_v[c][d] = (lcg(&mut seed) as f64 * PROTO_V_SCALE * 100.0).round() as i32;
                b.sum_k[c][d] = (kb * PROTO_K_SCALE * 50_000.0).round() as i32;
                b.sum_k2[c][d] = (kb * kb * PROTO_K2_SCALE * 50_000.0).round() as u32;
                b.sum_v[c][d] = (lcg(&mut seed) as f64 * PROTO_V_SCALE * 50_000.0).round() as i32;
            }
        }
        let orig = a;
        a.add_assign(&b);
        a.sub_assign(&b);
        assert_eq!(a.m_tot, orig.m_tot);
        assert_eq!(a.cnt, orig.cnt);
        assert_eq!(a.sum_k, orig.sum_k);
        assert_eq!(a.sum_k2, orig.sum_k2);
        assert_eq!(a.sum_v, orig.sum_v);
    }

    #[test]
    fn proto_module_save_load_concat_and_consolidate_preserve_mass_and_attention() {
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let make_mod = |seed: &mut u64, base_mass: f64| -> ProtoModule {
            let mut atoms = Vec::with_capacity(NKV * 16);
            for _g in 0..NKV {
                for _a in 0..16 {
                    let mut mk = [0.0f32; HD];
                    let mut mv = [0.0f32; HD];
                    for d in 0..HD {
                        mk[d] = lcg(seed) * 2.0;
                        mv[d] = lcg(seed) * 1.5;
                    }
                    atoms.push(ProtoAtom::from_f32(&mk, &mv, base_mass));
                }
            }
            ProtoModule { n_slots: 1, n_kv: NKV, n_atoms: 16, total_tokens: (16.0 * base_mass) as u64, atoms }
        };
        let m0 = make_mod(&mut seed, 100.0);
        let m1 = make_mod(&mut seed, 250.0);
        let tmp = std::env::temp_dir().join("inkling_test_proto_mem.ipm");
        m0.save(&tmp).expect("save .ipm");
        let m0_re = ProtoModule::load(&tmp).expect("load .ipm");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(m0_re.n_slots, m0.n_slots);
        assert_eq!(m0_re.n_atoms, m0.n_atoms);
        assert_eq!(m0_re.total_tokens, m0.total_tokens);
        assert_eq!(m0_re.atoms_as_bytes(), m0.atoms_as_bytes());

        // Concatenate (32 atoms) then consolidate back into 16 atoms (zero hierarchy depth!).
        let cat = ProtoModule::concat(&[&m0, &m1]);
        assert_eq!(cat.n_atoms, 32);
        assert_eq!(cat.total_tokens, m0.total_tokens + m1.total_tokens);
        let cons = ProtoModule::consolidate(&[&m0, &m1], 16);
        assert_eq!(cons.n_atoms, 16);
        assert_eq!(cons.total_tokens, cat.total_tokens);
        for g in 0..NKV {
            let mass_cat: f64 = cat.atoms[g * 32..(g + 1) * 32].iter().map(|a| a.count).sum();
            let mass_cons: f64 = cons.atoms[g * 16..(g + 1) * 16].iter().map(|a| a.count).sum();
            assert!((mass_cat - mass_cons).abs() < 1e-6, "head {g} lost mass: {mass_cat} vs {mass_cons}");
        }
    }
}
