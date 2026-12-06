//! Persistent on-disk paged KV cache with SWA bounded replay (docs/paged-kv.md, docs/parallelism.md).
//!
//! Because Inkling 2 Mini's 8 global full-attention slots are NoPE (`rope.dimension_count == 0`),
//! their stored K/V page blocks carry no positional encoding and can be saved and pasted raw
//! (fp16 or `--kv8`, never re-quantised). The 40 sliding-window slots (window `EXT = 1024`) and
//! the 3-tap conv seam (`N_SLOT * NCH * 3` floats = 3.66 MiB) are bounded and order-sensitive:
//!
//! - **SWA bounded replay (default on disk tier)**: persist only the full-attention pages, token
//!   IDs, metadata, and (optionally) the 3.66 MiB conv seam. On restore in a fresh `Engine`, paste
//!   the full-attention pages raw and replay only the bounded tail `[r0, n_tokens)` (`<= EXT`
//!   tokens, configurable) with `skip_full_kv_write = true` and `swa_min_kpos = r0`. The exact
//!   full-attention K/V rows are never overwritten; the replayed tail attends to the full exact
//!   global history `[0..qp]` and strictly valid SWA keys `[max(r0, qp+1-EXT)..qp]`, rebuilding
//!   the SWA window and conv seam in O(EXT) compute independent of total context length.
//! - **Exact paste (`save_swa = true`, `swa_replay = 0`)**: additionally persist the live SWA
//!   pages (up to 33 pages) and conv seam for zero-replay bit-exact restoration.
//!
//! File layout (`INKD` v1): every section is `DISK_ALIGN` (4096 B)-aligned so Linux `O_DIRECT`
//! (with graceful fallback to buffered + `posix_fadvise`) works cleanly on block filesystems as
//! well as tmpfs/overlayfs.

use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::engine::{Engine, PrefillOpts, EXT, NCH, N_SLOT};
use crate::paged::KV_BLK;
use crate::pgdisk::{
    advise_dontneed, align_up, align_up_u64, open_persistent_read, open_persistent_write,
    AlignedBuf, DISK_ALIGN,
};

pub const MAGIC: [u8; 4] = *b"INKD";
pub const VERSION: u32 = 1;

pub const FLAG_HAS_CS: u32 = 1 << 0;
pub const FLAG_HAS_SWA: u32 = 1 << 1;
pub const FLAG_KV8: u32 = 1 << 2;
pub const FLAG_HAS_LOGITS: u32 = 1 << 3;
pub const FLAG_KV4: u32 = 1 << 4;
pub const FLAG_KV4_SWA: u32 = 1 << 5;
pub const FLAG_KIVI64: u32 = 1 << 6;
pub const FLAG_KIVI72: u32 = 1 << 7;
pub const FLAG_KIVI64_SWA: u32 = 1 << 8;
pub const FLAG_KIVI72_SWA: u32 = 1 << 9;

/// FNV-1a 64-bit hash for token sequence and model-geometry fingerprinting.
pub fn fnv64_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub fn hash_tokens(toks: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in toks {
        h = fnv64_bytes(h, &t.to_le_bytes());
    }
    h
}

pub fn model_fingerprint(
    n_vocab: usize,
    n_full_slots: usize,
    n_swa_slots: usize,
    rope_dim: u32,
    log_alpha: f32,
    log_floor: f32,
    emb_rows: u32,
    emb_k: u32,
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in [
        n_vocab as u64,
        n_full_slots as u64,
        n_swa_slots as u64,
        rope_dim as u64,
        log_alpha.to_bits() as u64,
        log_floor.to_bits() as u64,
        emb_rows as u64,
        emb_k as u64,
    ] {
        h = fnv64_bytes(h, &v.to_le_bytes());
    }
    h
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskCacheHeader {
    pub version: u32,
    pub flags: u32,
    pub kvb: u32,
    pub n_tokens: u32,
    pub n_full_pages: u32,
    pub n_full_slots: u32,
    pub n_swa_pages: u32,
    pub n_swa_slots: u32,
    pub page_bytes: u32,
    pub n_vocab: u32,
    pub rope_dim: u32,
    pub next_token: u32,
    pub model_fp: u64,
    pub toks_hash: u64,
    pub toks_off: u64,
    pub toks_len: u64,
    pub full_off: u64,
    pub full_len: u64,
    pub cs_off: u64,
    pub cs_len: u64,
    pub swa_meta_off: u64,
    pub swa_meta_len: u64,
    pub swa_off: u64,
    pub swa_len: u64,
    pub logits_off: u64,
    pub logits_len: u64,
    pub total_bytes: u64,
}

/// The blob's format as far as its header records it; one predicate ([`crate::engine::KvFormat::check`])
/// decides compatibility for the whole cache and for each chunk.
fn disk_blob_format(hdr: &DiskCacheHeader) -> crate::engine::KvFormat {
    let full_fmt = hdr.full_fmt();
    let swa_fmt = hdr.swa_fmt();
    crate::engine::KvFormat {
        kvb: hdr.kvb as usize,
        kv4: hdr.is_kv4(),
        full_fmt,
        swa_fmt,
        n_full_slots: hdr.n_full_slots as usize,
        n_swa_slots: if hdr.has_swa() { hdr.n_swa_slots as usize } else { 0 },
        full_page_bytes: hdr.page_bytes as usize,
        swa_page_bytes: if hdr.has_swa() { swa_fmt.page_bytes() } else { 0 },
        cs_bytes: if hdr.has_cs() { crate::engine::CS_SEQ * 4 } else { 0 },
        fingerprint: hdr.model_fp,
    }
}

impl DiskCacheHeader {
    pub fn has_cs(&self) -> bool { (self.flags & FLAG_HAS_CS) != 0 }
    pub fn has_swa(&self) -> bool { (self.flags & FLAG_HAS_SWA) != 0 }
    pub fn is_kv8(&self) -> bool { (self.flags & FLAG_KV8) != 0 }
    pub fn is_kv4(&self) -> bool { (self.flags & FLAG_KV4) != 0 }
    pub fn is_kv4_swa(&self) -> bool { (self.flags & FLAG_KV4_SWA) != 0 }
    pub fn has_logits(&self) -> bool { (self.flags & FLAG_HAS_LOGITS) != 0 }
    pub fn full_fmt(&self) -> crate::kivi::KvFmt {
        if (self.flags & FLAG_KIVI64) != 0 { crate::kivi::KvFmt::Kivi64 }
        else if (self.flags & FLAG_KIVI72) != 0 { crate::kivi::KvFmt::Kivi72 }
        else if self.is_kv4() { crate::kivi::KvFmt::Kv4 }
        else if self.kvb == 1 { crate::kivi::KvFmt::Kv8 }
        else { crate::kivi::KvFmt::Fp16 }
    }
    pub fn swa_fmt(&self) -> crate::kivi::KvFmt {
        if (self.flags & FLAG_KIVI64_SWA) != 0 { crate::kivi::KvFmt::Kivi64 }
        else if (self.flags & FLAG_KIVI72_SWA) != 0 { crate::kivi::KvFmt::Kivi72 }
        else if self.is_kv4_swa() { crate::kivi::KvFmt::Kv4 }
        else if self.kvb == 1 { crate::kivi::KvFmt::Kv8 }
        else { crate::kivi::KvFmt::Fp16 }
    }

    /// Compute 4096-byte aligned section offsets for a given cache geometry.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        n_tokens: usize,
        kvb: usize,
        kv4: bool,
        n_full_slots: usize,
        n_swa_slots: usize,
        n_swa_pages: usize,
        save_cs: bool,
        n_vocab: usize,
        rope_dim: u32,
        next_token: u32,
        model_fp: u64,
        toks_hash: u64,
    ) -> DiskCacheHeader {
        Self::build_with_swa_kv4(
            n_tokens, kvb, kv4, false, n_full_slots, n_swa_slots, n_swa_pages,
            save_cs, n_vocab, rope_dim, next_token, model_fp, toks_hash,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with_swa_kv4(
        n_tokens: usize,
        kvb: usize,
        kv4: bool,
        kv4_swa: bool,
        n_full_slots: usize,
        n_swa_slots: usize,
        n_swa_pages: usize,
        save_cs: bool,
        n_vocab: usize,
        rope_dim: u32,
        next_token: u32,
        model_fp: u64,
        toks_hash: u64,
    ) -> DiskCacheHeader {
        let base = if kvb == 1 { crate::kivi::KvFmt::Kv8 } else { crate::kivi::KvFmt::Fp16 };
        let full_fmt = if kv4 { crate::kivi::KvFmt::Kv4 } else { base };
        let swa_fmt = if kv4_swa { crate::kivi::KvFmt::Kv4 } else { base };
        Self::build_with_fmts(
            n_tokens, kvb, full_fmt, swa_fmt, n_full_slots, n_swa_slots, n_swa_pages,
            save_cs, n_vocab, rope_dim, next_token, model_fp, toks_hash,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with_fmts(
        n_tokens: usize,
        kvb: usize,
        full_fmt: crate::kivi::KvFmt,
        swa_fmt: crate::kivi::KvFmt,
        n_full_slots: usize,
        n_swa_slots: usize,
        n_swa_pages: usize,
        save_cs: bool,
        n_vocab: usize,
        rope_dim: u32,
        next_token: u32,
        model_fp: u64,
        toks_hash: u64,
    ) -> DiskCacheHeader {
        let full_pb = full_fmt.page_bytes();
        let swa_pb = swa_fmt.page_bytes();
        let n_full_pages = n_tokens.div_ceil(KV_BLK);
        let mut flags = 0u32;
        if save_cs { flags |= FLAG_HAS_CS; }
        if n_swa_pages > 0 { flags |= FLAG_HAS_SWA; }
        if kvb == 1 { flags |= FLAG_KV8; }
        match full_fmt {
            crate::kivi::KvFmt::Kv4 => flags |= FLAG_KV4,
            crate::kivi::KvFmt::Kivi64 => flags |= FLAG_KIVI64,
            crate::kivi::KvFmt::Kivi72 => flags |= FLAG_KIVI72,
            _ => {}
        }
        match swa_fmt {
            crate::kivi::KvFmt::Kv4 => flags |= FLAG_KV4_SWA,
            crate::kivi::KvFmt::Kivi64 => flags |= FLAG_KIVI64_SWA,
            crate::kivi::KvFmt::Kivi72 => flags |= FLAG_KIVI72_SWA,
            _ => {}
        }

        let a = DISK_ALIGN as u64;
        let mut cur = a; // 4096-byte header block

        let toks_off = cur;
        let toks_len = (n_tokens * 4) as u64;
        cur = align_up_u64(toks_off + toks_len, a);

        let full_off = cur;
        let full_len = (n_full_slots * n_full_pages * full_pb) as u64;
        cur = align_up_u64(full_off + full_len, a);

        let (cs_off, cs_len) = if save_cs {
            let len = (N_SLOT * NCH * 3 * 4) as u64;
            let off = cur;
            cur = align_up_u64(off + len, a);
            (off, len)
        } else {
            (0, 0)
        };

        let (swa_meta_off, swa_meta_len, swa_off, swa_len, logits_off, logits_len) = if n_swa_pages > 0 {
            flags |= FLAG_HAS_LOGITS;
            let moff = cur;
            let mlen = (n_swa_pages * 8) as u64; // i64 logical page per saved SWA page
            cur = align_up_u64(moff + mlen, a);
            let soff = cur;
            let slen = (n_swa_slots * n_swa_pages * swa_pb) as u64;
            cur = align_up_u64(soff + slen, a);
            let loff = cur;
            let llen = (n_vocab * 4) as u64;
            cur = align_up_u64(loff + llen, a);
            (moff, mlen, soff, slen, loff, llen)
        } else {
            (0, 0, 0, 0, 0, 0)
        };

        DiskCacheHeader {
            version: VERSION,
            flags,
            kvb: kvb as u32,
            n_tokens: n_tokens as u32,
            n_full_pages: n_full_pages as u32,
            n_full_slots: n_full_slots as u32,
            n_swa_pages: n_swa_pages as u32,
            n_swa_slots: n_swa_slots as u32,
            page_bytes: full_pb as u32,
            n_vocab: n_vocab as u32,
            rope_dim,
            next_token,
            model_fp,
            toks_hash,
            toks_off,
            toks_len,
            full_off,
            full_len,
            cs_off,
            cs_len,
            swa_meta_off,
            swa_meta_len,
            swa_off,
            swa_len,
            logits_off,
            logits_len,
            total_bytes: cur,
        }
    }

    /// Encode header into a zero-padded `DISK_ALIGN` (4096-byte) block.
    pub fn encode(&self) -> [u8; DISK_ALIGN] {
        let mut buf = [0u8; DISK_ALIGN];
        let mut at = 0usize;
        {
            let mut put = |s: &[u8]| {
                buf[at..at + s.len()].copy_from_slice(s);
                at += s.len();
            };
            put(&MAGIC);
            for v in [
                self.version,
                self.flags,
                self.kvb,
                self.n_tokens,
                self.n_full_pages,
                self.n_full_slots,
                self.n_swa_pages,
                self.n_swa_slots,
                self.page_bytes,
                self.n_vocab,
                self.rope_dim,
                self.next_token,
            ] {
                put(&v.to_le_bytes());
            }
            for v in [
                self.model_fp,
                self.toks_hash,
                self.toks_off,
                self.toks_len,
                self.full_off,
                self.full_len,
                self.cs_off,
                self.cs_len,
                self.swa_meta_off,
                self.swa_meta_len,
                self.swa_off,
                self.swa_len,
                self.logits_off,
                self.logits_len,
                self.total_bytes,
            ] {
                put(&v.to_le_bytes());
            }
        }
        // Header checksum over bytes [0..at] stored right after
        let csum = fnv64_bytes(0xcbf2_9ce4_8422_2325u64, &buf[..at]);
        buf[at..at + 8].copy_from_slice(&csum.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> io::Result<DiskCacheHeader> {
        if buf.len() < DISK_ALIGN {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated disk cache header"));
        }
        if buf[..4] != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not an INKD paged KV disk cache file"));
        }
        let mut at = 4usize;
        let read_u32 = |at: &mut usize| -> u32 {
            let v = u32::from_le_bytes(buf[*at..*at + 4].try_into().unwrap());
            *at += 4;
            v
        };
        let read_u64 = |at: &mut usize| -> u64 {
            let v = u64::from_le_bytes(buf[*at..*at + 8].try_into().unwrap());
            *at += 8;
            v
        };
        let version = read_u32(&mut at);
        if version != VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported INKD version {version} (expected {VERSION})"),
            ));
        }
        let flags = read_u32(&mut at);
        let kvb = read_u32(&mut at);
        let n_tokens = read_u32(&mut at);
        let n_full_pages = read_u32(&mut at);
        let n_full_slots = read_u32(&mut at);
        let n_swa_pages = read_u32(&mut at);
        let n_swa_slots = read_u32(&mut at);
        let page_bytes = read_u32(&mut at);
        let n_vocab = read_u32(&mut at);
        let rope_dim = read_u32(&mut at);
        let next_token = read_u32(&mut at);
        let model_fp = read_u64(&mut at);
        let toks_hash = read_u64(&mut at);
        let toks_off = read_u64(&mut at);
        let toks_len = read_u64(&mut at);
        let full_off = read_u64(&mut at);
        let full_len = read_u64(&mut at);
        let cs_off = read_u64(&mut at);
        let cs_len = read_u64(&mut at);
        let swa_meta_off = read_u64(&mut at);
        let swa_meta_len = read_u64(&mut at);
        let swa_off = read_u64(&mut at);
        let swa_len = read_u64(&mut at);
        let logits_off = read_u64(&mut at);
        let logits_len = read_u64(&mut at);
        let total_bytes = read_u64(&mut at);
        let expected_csum = fnv64_bytes(0xcbf2_9ce4_8422_2325u64, &buf[..at]);
        let stored_csum = read_u64(&mut at);
        if stored_csum != expected_csum {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "INKD header checksum mismatch"));
        }
        if kvb != 1 && kvb != 2 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("invalid kvb {kvb}")));
        }
        if n_tokens as usize == 0 || n_full_pages as usize != (n_tokens as usize).div_ceil(KV_BLK) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "inconsistent token/page count in header"));
        }
        Ok(DiskCacheHeader {
            version,
            flags,
            kvb,
            n_tokens,
            n_full_pages,
            n_full_slots,
            n_swa_pages,
            n_swa_slots,
            page_bytes,
            n_vocab,
            rope_dim,
            next_token,
            model_fp,
            toks_hash,
            toks_off,
            toks_len,
            full_off,
            full_len,
            cs_off,
            cs_len,
            swa_meta_off,
            swa_meta_len,
            swa_off,
            swa_len,
            logits_off,
            logits_len,
            total_bytes,
        })
    }
}

/// Pure policy: compute the bounded SWA replay range `[r0, n_tokens)` for restoring a cache.
/// - Returns `None` when `n_tokens == 0`, or when exact-paste SWA pages are present and
///   `replay_window == 0`.
/// - Otherwise replays `[n_tokens.saturating_sub(w), n_tokens)` where `w = EXT` if `replay_window == 0`
///   and SWA pages were not saved (bounded by `n_tokens`).
pub fn bounded_replay_range(n_tokens: usize, replay_window: usize, has_swa: bool) -> Option<(usize, usize)> {
    if n_tokens == 0 {
        return None;
    }
    if has_swa && replay_window == 0 {
        return None;
    }
    let w = if replay_window == 0 { EXT } else { replay_window };
    let r0 = n_tokens.saturating_sub(w);
    Some((r0, n_tokens))
}

#[derive(Clone, Copy, Debug)]
pub struct SaveOpts {
    /// Save the 3-tap conv seam (`N_SLOT * NCH * 3 * 4` = 3.66 MiB) for exact seam restore.
    pub save_cs: bool,
    /// Also persist live sliding-window pages (enables zero-replay exact paste at the cost of
    /// up to 40 * 33 * page_bytes on disk). Default false: SWA bounded replay mode.
    pub save_swa: bool,
    /// Prefer `O_DIRECT` on Linux (automatically falls back to buffered + `posix_fadvise`).
    pub use_direct: bool,
    /// Optional greedy next token to store in the header (useful for exact-paste resume).
    pub next_token: u32,
}

impl Default for SaveOpts {
    fn default() -> SaveOpts {
        SaveOpts { save_cs: true, save_swa: false, use_direct: true, next_token: 0 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SaveStats {
    pub n_tokens: usize,
    pub n_full_pages: usize,
    pub n_swa_pages: usize,
    pub file_bytes: u64,
    pub direct_io: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct LoadCacheOpts {
    /// Bounded SWA replay window in tokens (default `EXT = 1024`). Set to `0` to exact-paste SWA
    /// pages when the file was saved with `save_swa = true` (falls back to `EXT` otherwise).
    pub swa_replay: usize,
    /// Restore the saved 3-tap conv seam snapshot (if present in file) after bounded replay so
    /// the conv seam entering step `n_tokens` is bit-exact. Set to `false` to keep the conv seam
    /// produced purely by bounded replay (e.g. for verifying `W=3` / window replay convergence).
    pub restore_cs: bool,
    /// Prefer `O_DIRECT` on Linux (with automatic fallback to buffered + `posix_fadvise`).
    pub use_direct: bool,
    /// Compute logits & argmax for position `n_tokens - 1` during the final replay chunk.
    pub compute_logits: bool,
    /// Paste full-attention pages only and skip SWA replay (used when immediately feeding into SCR).
    pub skip_replay: bool,
}

impl Default for LoadCacheOpts {
    fn default() -> LoadCacheOpts {
        LoadCacheOpts { swa_replay: EXT, restore_cs: true, use_direct: true, compute_logits: true, skip_replay: false }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LoadStats {
    pub n_tokens: usize,
    pub n_full_pages: usize,
    pub pasted_swa_pages: usize,
    pub replay_start: usize,
    pub replay_tokens: usize,
    pub restored_cs: bool,
    pub restored_logits: bool,
    pub direct_io: bool,
    pub first_token: u32,
}

/// Write an arbitrary byte slice at a `DISK_ALIGN`-aligned offset using a `DISK_ALIGN`-aligned buffer
/// (required for `O_DIRECT`, and clean for buffered I/O).
fn write_aligned_section(file: &std::fs::File, off: u64, data: &[u8]) -> io::Result<()> {
    debug_assert_eq!(off % DISK_ALIGN as u64, 0);
    if data.is_empty() {
        return Ok(());
    }
    let aligned_len = align_up(data.len(), DISK_ALIGN);
    let mut ab = AlignedBuf::zeroed(aligned_len);
    ab.as_mut_slice()[..data.len()].copy_from_slice(data);
    file.write_all_at(&ab.as_slice()[..aligned_len], off)
}

/// Read `len` bytes from a `DISK_ALIGN`-aligned offset using a `DISK_ALIGN`-aligned buffer.
fn read_aligned_section(file: &std::fs::File, off: u64, len: usize) -> io::Result<Vec<u8>> {
    debug_assert_eq!(off % DISK_ALIGN as u64, 0);
    if len == 0 {
        return Ok(Vec::new());
    }
    let aligned_len = align_up(len, DISK_ALIGN);
    let mut ab = AlignedBuf::zeroed(aligned_len);
    file.read_exact_at(&mut ab.as_mut_slice()[..aligned_len], off)?;
    Ok(ab.as_slice()[..len].to_vec())
}

/// Persist stream `seq`'s paged K/V cache to `path` (cross-process).
///
/// Works seamlessly with both fp16 and `--kv8` (all page copies are raw bytes; never re-quantizes),
/// and with an active `--kv-disk` streaming tier (spilled pages are copied directly from the tier file).
pub fn save_stream(
    eng: &Engine,
    seq: usize,
    path: &Path,
    toks: &[u32],
    opts: SaveOpts,
) -> io::Result<SaveStats> {
    assert!(eng.paged_decode(), "persistent disk KV cache requires INK_PAGED_KV=1");
    assert_eq!(eng.rope_dim(), 0, "persistent NoPE page paste requires rope.dimension_count == 0");
    assert!(seq < eng.streams, "stream {seq} of {}", eng.streams);
    assert!(!toks.is_empty(), "cannot persist an empty token sequence");

    eng.gpu.sync();
    let n_tokens = toks.len();
    let n_full_pages = n_tokens.div_ceil(KV_BLK);
    let full_pb = eng.kind_page_bytes(1);
    let swa_pb = eng.kind_page_bytes(0);
    let (n_swa_slots, n_full_slots) = eng.paged_slot_counts();

    // Collect live SWA pages if exact-paste persistence is requested.
    let swa_live: Vec<(i64, u32)> = if opts.save_swa {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().expect("paged pool");
        assert!(p.seqs[seq].n_pos >= n_tokens, "cached n_pos {} < toks.len() {}", p.seqs[seq].n_pos, n_tokens);
        let mut v: Vec<(i64, u32)> = p.seqs[seq]
            .swa
            .entries
            .iter()
            .zip(&p.seqs[seq].swa.page_of)
            .filter_map(|(&pid, &lpg)| (pid != crate::paged::INVALID && lpg >= 0).then_some((lpg, pid)))
            .collect();
        v.sort_by_key(|&(lpg, _)| lpg);
        v
    } else {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().expect("paged pool");
        assert!(p.seqs[seq].n_pos >= n_tokens, "cached n_pos {} < toks.len() {}", p.seqs[seq].n_pos, n_tokens);
        Vec::new()
    };

    let hdr = DiskCacheHeader::build_with_fmts(
        n_tokens,
        eng.kvb,
        eng.full_fmt,
        eng.swa_fmt,
        n_full_slots,
        n_swa_slots,
        swa_live.len(),
        opts.save_cs,
        eng.n_vocab,
        eng.rope_dim(),
        opts.next_token,
        eng.model_fingerprint(),
        hash_tokens(toks),
    );

    let (file, direct_io) = open_persistent_write(path, opts.use_direct)?;

    // 1. Header
    let hdr_bytes = hdr.encode();
    write_aligned_section(&file, 0, &hdr_bytes)?;

    // 2. Token IDs
    let mut tok_bytes = Vec::with_capacity(n_tokens * 4);
    for &t in toks {
        tok_bytes.extend_from_slice(&t.to_le_bytes());
    }
    write_aligned_section(&file, hdr.toks_off, &tok_bytes)?;

    // 3. Full-attention pages: [slot][page][full_pb] — raw fp16, kv8, WHT-KV4, or KIVI bytes.
    //    For KIVI with an unaligned partial final page, pack the active kv8 tail into the final page block.
    let kivi_full_tail = (eng.full_fmt.is_kivi() && n_tokens % KV_BLK != 0)
        .then(|| pack_kivi_tail_to_pages(eng.full_fmt, false, n_full_slots, n_tokens % KV_BLK, &eng.read_tail_stream_raw(1, seq)));
    if full_pb % DISK_ALIGN == 0 {
        let mut page_ab = AlignedBuf::zeroed(full_pb);
        for s in 0..n_full_slots {
            for page in 0..n_full_pages {
                if let Some(ref packed) = kivi_full_tail.as_ref().filter(|_| page + 1 == n_full_pages) {
                    page_ab.as_mut_slice()[..full_pb].copy_from_slice(&packed[s * full_pb..(s + 1) * full_pb]);
                } else {
                    eng.read_full_page_raw(seq, s, page, &mut page_ab.as_mut_slice()[..full_pb]);
                }
                let off = hdr.full_off + ((s * n_full_pages + page) * full_pb) as u64;
                file.write_all_at(&page_ab.as_slice()[..full_pb], off)?;
            }
        }
    } else {
        let mut full_raw = vec![0u8; n_full_slots * n_full_pages * full_pb];
        for s in 0..n_full_slots {
            for page in 0..n_full_pages {
                let dst = (s * n_full_pages + page) * full_pb;
                if let Some(ref packed) = kivi_full_tail.as_ref().filter(|_| page + 1 == n_full_pages) {
                    full_raw[dst..dst + full_pb].copy_from_slice(&packed[s * full_pb..(s + 1) * full_pb]);
                } else {
                    eng.read_full_page_raw(seq, s, page, &mut full_raw[dst..dst + full_pb]);
                }
            }
        }
        write_aligned_section(&file, hdr.full_off, &full_raw)?;
    }

    // 4. Optional 3-tap conv seam (3.66 MiB)
    if opts.save_cs {
        let cs = eng.cs_stream_bytes(seq);
        assert_eq!(cs.len() as u64, hdr.cs_len);
        write_aligned_section(&file, hdr.cs_off, &cs)?;
    }

    // 5. Optional exact-paste SWA pages (+ final logits for zero-replay sampling)
    if !swa_live.is_empty() {
        let mut meta = Vec::with_capacity(swa_live.len() * 8);
        for &(lpg, _) in &swa_live {
            meta.extend_from_slice(&lpg.to_le_bytes());
        }
        write_aligned_section(&file, hdr.swa_meta_off, &meta)?;
        let kivi_swa_tail = (eng.swa_fmt.is_kivi() && n_tokens % KV_BLK != 0)
            .then(|| pack_kivi_tail_to_pages(eng.swa_fmt, true, n_swa_slots, n_tokens % KV_BLK, &eng.read_tail_stream_raw(0, seq)));
        let tail_lpg = ((n_tokens - 1) / KV_BLK) as i64;
        let mut page_ab = AlignedBuf::zeroed(swa_pb);
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        let n_swa_pool = p.swa.n_pages;
        for s in 0..n_swa_slots {
            for (idx, &(lpg, pid)) in swa_live.iter().enumerate() {
                if let Some(ref packed) = kivi_swa_tail.as_ref().filter(|_| lpg == tail_lpg) {
                    page_ab.as_mut_slice()[..swa_pb].copy_from_slice(&packed[s * swa_pb..(s + 1) * swa_pb]);
                } else {
                    let raw = p.swa.buf.read_range::<u8>((s * n_swa_pool + pid as usize) * swa_pb, swa_pb);
                    page_ab.as_mut_slice()[..swa_pb].copy_from_slice(&raw);
                }
                let off = hdr.swa_off + ((s * swa_live.len() + idx) * swa_pb) as u64;
                file.write_all_at(&page_ab.as_slice()[..swa_pb], off)?;
            }
        }
        drop(pg);
        if hdr.has_logits() {
            let lg = eng.logits();
            let mut lb = Vec::with_capacity(lg.len() * 4);
            for &x in lg { lb.extend_from_slice(&x.to_le_bytes()); }
            assert_eq!(lb.len() as u64, hdr.logits_len);
            write_aligned_section(&file, hdr.logits_off, &lb)?;
        }
    }

    // Ensure total file length matches header (important for aligned reads)
    file.set_len(hdr.total_bytes)?;
    file.sync_data()?;
    advise_dontneed(&file, 0, 0);

    Ok(SaveStats {
        n_tokens,
        n_full_pages,
        n_swa_pages: swa_live.len(),
        file_bytes: hdr.total_bytes,
        direct_io,
    })
}

/// Inspect a persistent disk KV cache header without loading tensors onto the GPU.
pub fn read_header(path: &Path) -> io::Result<DiskCacheHeader> {
    let (file, _) = open_persistent_read(path, false)?;
    let hdr_bytes = read_aligned_section(&file, 0, DISK_ALIGN)?;
    DiskCacheHeader::decode(&hdr_bytes)
}

/// Load a persisted paged KV cache from `path` into stream `seq` of a fresh (or reused) `Engine`.
///
/// Pastes all full-attention pages raw (fp16 or `--kv8`), then either exact-pastes saved SWA pages
/// (`has_swa && opts.swa_replay == 0`) or runs SWA bounded replay over `[r0, n_tokens)` with
/// `skip_full_kv_write = true` and `swa_min_kpos = r0` so exact global full-attention K/V is
/// preserved bit-for-bit while the SWA window and conv seam are reconstructed in bounded compute.
pub fn load_stream(
    eng: &Engine,
    seq: usize,
    path: &Path,
    opts: LoadCacheOpts,
) -> io::Result<(Vec<u32>, LoadStats)> {
    assert!(eng.paged_decode(), "persistent disk KV cache requires INK_PAGED_KV=1");
    assert_eq!(eng.rope_dim(), 0, "persistent NoPE page paste requires rope.dimension_count == 0");
    assert!(seq < eng.streams, "stream {seq} of {}", eng.streams);

    let (file, direct_io) = open_persistent_read(path, opts.use_direct)?;
    let hdr_bytes = read_aligned_section(&file, 0, DISK_ALIGN)?;
    let hdr = DiskCacheHeader::decode(&hdr_bytes)?;

    if hdr.rope_dim != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "cached model is not NoPE (rope_dim != 0)"));
    }
    disk_blob_format(&hdr)
        .check(&eng.kv_format())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let n_tokens = hdr.n_tokens as usize;
    if n_tokens >= eng.max_ctx {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("cached context ({n_tokens} tokens) exceeds engine max_ctx ({})", eng.max_ctx),
        ));
    }
    let (n_swa_slots, n_full_slots) = eng.paged_slot_counts();
    if hdr.n_full_slots as usize != n_full_slots || hdr.n_swa_slots as usize != n_swa_slots {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "slot count mismatch"));
    }

    // Read & verify token IDs
    let tok_bytes = read_aligned_section(&file, hdr.toks_off, hdr.toks_len as usize)?;
    let toks: Vec<u32> = tok_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if toks.len() != n_tokens || hash_tokens(&toks) != hdr.toks_hash {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "token sequence checksum mismatch"));
    }

    // Prepare stream cleanly (leave streaming disk tier if active so full pool has room for paste + replay)
    eng.tier_leave(0);
    eng.reset_stream(seq);
    eng.set_tokens_on(seq, 0, &toks);

    let full_pb = hdr.page_bytes as usize;
    let swa_pb = eng.kind_page_bytes(0);
    let n_full_pages = hdr.n_full_pages as usize;

    // Paste all full-attention pages raw into `paged.full`
    let full_pids: Vec<u32> = {
        let mut pg = eng.paged.borrow_mut();
        let p = pg.as_mut().expect("paged pool");
        let mut pids = Vec::with_capacity(n_full_pages);
        for page in 0..n_full_pages {
            let pid = p.full.alloc();
            p.seqs[seq].full.set(page, pid);
            pids.push(pid);
        }
        p.seqs[seq].last_page[1] = n_full_pages as i64 - 1;
        p.seqs[seq].n_pos = n_tokens;
        pids
    };

    if full_pb % DISK_ALIGN == 0 {
        let mut page_ab = AlignedBuf::zeroed(full_pb);
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        let stride = p.full.n_pages;
        for s in 0..n_full_slots {
            for (page, &pid) in full_pids.iter().enumerate() {
                let off = hdr.full_off + ((s * n_full_pages + page) * full_pb) as u64;
                file.read_exact_at(&mut page_ab.as_mut_slice()[..full_pb], off)?;
                p.full.buf.write_range((s * stride + pid as usize) * full_pb, &page_ab.as_slice()[..full_pb]);
            }
        }
    } else {
        let full_raw = read_aligned_section(&file, hdr.full_off, hdr.full_len as usize)?;
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        let stride = p.full.n_pages;
        for s in 0..n_full_slots {
            for (page, &pid) in full_pids.iter().enumerate() {
                let src = (s * n_full_pages + page) * full_pb;
                p.full.buf.write_range((s * stride + pid as usize) * full_pb, &full_raw[src..src + full_pb]);
            }
        }
    }
    // Publish full-attention page table entries to both device parities
    if eng.full_fmt.is_kivi() && n_tokens % KV_BLK != 0 {
        let last_pid = *full_pids.last().unwrap();
        let last_raw = eng.read_page_all_slots_raw(1, last_pid);
        let tail = unpack_kivi_pages_to_tail(eng.full_fmt, false, n_full_slots, n_tokens % KV_BLK, &last_raw);
        eng.write_tail_stream_raw(1, seq, &tail);
    }
    eng.sync_paged_tables(seq);

    let replay = if opts.skip_replay { None } else { bounded_replay_range(n_tokens, opts.swa_replay, hdr.has_swa()) };
    let mut pasted_swa_pages = 0usize;
    let mut replay_start = n_tokens;
    let mut replay_tokens = 0usize;
    let mut restored_cs = false;
    let mut restored_logits = false;
    let mut first_token = hdr.next_token;

    if !opts.skip_replay && replay.is_none() && hdr.has_swa() {
        // Exact-paste mode: paste saved SWA pages + saved conv seam (+ saved logits), zero replay!
        let n_swa_saved = hdr.n_swa_pages as usize;
        let meta_bytes = read_aligned_section(&file, hdr.swa_meta_off, hdr.swa_meta_len as usize)?;
        let logical_pages: Vec<i64> = meta_bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(logical_pages.len(), n_swa_saved);
        let swa_pids: Vec<u32> = {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            let mut pids = Vec::with_capacity(n_swa_saved);
            let mut max_pg = -1i64;
            for &lpg in &logical_pages {
                let pid = p.swa.alloc();
                p.seqs[seq].swa.set(lpg as usize, pid);
                max_pg = max_pg.max(lpg);
                pids.push(pid);
            }
            p.seqs[seq].last_page[0] = max_pg;
            p.seqs[seq].swa_min_kpos = 0;
            pids
        };
        {
            let mut page_ab = AlignedBuf::zeroed(swa_pb);
            let pg = eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            let stride = p.swa.n_pages;
            for s in 0..n_swa_slots {
                for (idx, &pid) in swa_pids.iter().enumerate() {
                    let off = hdr.swa_off + ((s * n_swa_saved + idx) * swa_pb) as u64;
                    file.read_exact_at(&mut page_ab.as_mut_slice()[..swa_pb], off)?;
                    p.swa.buf.write_range((s * stride + pid as usize) * swa_pb, &page_ab.as_slice()[..swa_pb]);
                }
            }
        }
        if eng.swa_fmt.is_kivi() && n_tokens % KV_BLK != 0 {
            let tail_lpg = ((n_tokens - 1) / KV_BLK) as i64;
            if let Some(pos_i) = logical_pages.iter().position(|&l| l == tail_lpg) {
                let last_raw = eng.read_page_all_slots_raw(0, swa_pids[pos_i]);
                let tail = unpack_kivi_pages_to_tail(eng.swa_fmt, true, n_swa_slots, n_tokens % KV_BLK, &last_raw);
                eng.write_tail_stream_raw(0, seq, &tail);
            }
        }
        pasted_swa_pages = n_swa_saved;
        if hdr.has_cs() {
            let cs = read_aligned_section(&file, hdr.cs_off, hdr.cs_len as usize)?;
            eng.set_cs_stream_bytes(seq, &cs);
            restored_cs = true;
        }
        if hdr.has_logits() {
            let lb = read_aligned_section(&file, hdr.logits_off, hdr.logits_len as usize)?;
            eng.set_logits_bytes(&lb);
            restored_logits = true;
        }
        eng.sync_paged_tables(seq);
    } else if let Some((r0, end)) = replay {
        // SWA Bounded Replay mode: reconstruct SWA window [r0..end) and conv seam while
        // keeping every pasted full-attention K/V row bit-identical (`skip_full_kv_write = true`).
        replay_start = r0;
        replay_tokens = end - r0;
        eng.zero_cs_stream(seq);
        eng.ensure_batch(replay_tokens.min(eng.chunk));
        let mut p0 = r0;
        let mut last = None;
        while p0 < end {
            let t = (end - p0).min(eng.chunk);
            let is_last = p0 + t == end;
            let cb = eng.gpu.cmd();
            eng.encode_prefill_ex(
                seq,
                &cb,
                p0,
                t,
                opts.compute_logits && is_last,
                opts.compute_logits && is_last,
                PrefillOpts { skip_full_kv_write: true, skip_swa_kv_write: false, swa_min_kpos: r0 },
            );
            cb.commit();
            last = Some(cb);
            p0 += t;
        }
        if let Some(cb) = last {
            cb.waitUntilCompleted();
        }
        eng.paged_finish_prefill_on(seq);
        if opts.compute_logits {
            first_token = eng.token_at_on(seq, end);
            restored_logits = true;
        }
        if opts.restore_cs && hdr.has_cs() {
            let cs = read_aligned_section(&file, hdr.cs_off, hdr.cs_len as usize)?;
            eng.set_cs_stream_bytes(seq, &cs);
            restored_cs = true;
        }
    }

    advise_dontneed(&file, 0, 0);

    Ok((
        toks,
        LoadStats {
            n_tokens,
            n_full_pages,
            pasted_swa_pages,
            replay_start,
            replay_tokens,
            restored_cs,
            restored_logits,
            direct_io,
            first_token,
        },
    ))
}

/// Reference to a chunk to assemble via `DiskChunkStore::assemble_chunks`.
#[derive(Clone, Debug)]
pub enum DiskChunkSpec<'a> {
    /// Paste a persisted full-attention chunk (keyed by name in the store) at the current logical position.
    Cached(&'a str),
    /// Fresh tokens (e.g. a new user query appended after cached document chunks) to prefill.
    New(&'a [u32]),
}

/// Result of assembling a sequence from persisted disk chunks + bounded SWA replay.
#[derive(Clone, Copy, Debug)]
pub struct AssembleStats {
    pub n_tokens: usize,
    pub pasted_full_pages: usize,
    pub prefilled_new_tokens: usize,
    pub swa_replay_tokens: usize,
    pub first_token: u32,
}

/// Directory-backed NoPE full-attention chunk store aligned with the `ChunkCache` model:
/// each named chunk persists only its 8 full-attention slots' pages (fp16 or `--kv8`, 4096-byte
/// aligned, no SWA pages) and can be assembled at any logical position in any order via raw page
/// paste + bounded SWA replay over the trailing `<= EXT` boundary.
pub struct DiskChunkStore {
    pub dir: std::path::PathBuf,
    pub use_direct: bool,
}

impl DiskChunkStore {
    pub fn open(dir: impl Into<std::path::PathBuf>, use_direct: bool) -> io::Result<DiskChunkStore> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)?;
        Ok(DiskChunkStore { dir, use_direct })
    }

    pub fn chunk_path(&self, name: &str) -> std::path::PathBuf {
        assert!(!name.is_empty() && !name.contains('/') && !name.contains(".."), "invalid chunk name {name:?}");
        self.dir.join(format!("{name}.inkd"))
    }

    /// Persist a page-aligned cached slice `[start_pos .. start_pos + toks.len())` of stream `seq`
    /// as an independent full-attention chunk (`start_pos % KV_BLK == 0`, `toks.len() % KV_BLK == 0`).
    pub fn save_chunk(
        &self,
        eng: &Engine,
        seq: usize,
        name: &str,
        start_pos: usize,
        toks: &[u32],
    ) -> io::Result<SaveStats> {
        assert!(eng.paged_decode(), "DiskChunkStore requires INK_PAGED_KV=1");
        assert_eq!(eng.rope_dim(), 0, "DiskChunkStore requires a NoPE model (rope.dimension_count == 0)");
        assert_eq!(start_pos % KV_BLK, 0, "chunk start_pos must be 32-token page aligned");
        assert!(!toks.is_empty() && toks.len() % KV_BLK == 0, "chunk length must be a positive multiple of 32 tokens");
        eng.gpu.sync();

        let n_tokens = toks.len();
        let n_full_pages = n_tokens / KV_BLK;
        let start_page = start_pos / KV_BLK;
        let pb = eng.kind_page_bytes(1);
        let (n_swa_slots, n_full_slots) = eng.paged_slot_counts();
        let hdr = DiskCacheHeader::build_with_fmts(
            n_tokens,
            eng.kvb,
            eng.full_fmt,
            eng.swa_fmt,
            n_full_slots,
            n_swa_slots,
            0,
            false,
            eng.n_vocab,
            eng.rope_dim(),
            0,
            eng.model_fingerprint(),
            hash_tokens(toks),
        );
        let path = self.chunk_path(name);
        let (file, direct_io) = open_persistent_write(&path, self.use_direct)?;
        write_aligned_section(&file, 0, &hdr.encode())?;
        let mut tok_bytes = Vec::with_capacity(n_tokens * 4);
        for &t in toks { tok_bytes.extend_from_slice(&t.to_le_bytes()); }
        write_aligned_section(&file, hdr.toks_off, &tok_bytes)?;

        if pb % DISK_ALIGN == 0 {
            let mut page_ab = AlignedBuf::zeroed(pb);
            for s in 0..n_full_slots {
                for p in 0..n_full_pages {
                    eng.read_full_page_raw(seq, s, start_page + p, &mut page_ab.as_mut_slice()[..pb]);
                    let off = hdr.full_off + ((s * n_full_pages + p) * pb) as u64;
                    file.write_all_at(&page_ab.as_slice()[..pb], off)?;
                }
            }
        } else {
            let mut full_raw = vec![0u8; n_full_slots * n_full_pages * pb];
            for s in 0..n_full_slots {
                for p in 0..n_full_pages {
                    let dst = (s * n_full_pages + p) * pb;
                    eng.read_full_page_raw(seq, s, start_page + p, &mut full_raw[dst..dst + pb]);
                }
            }
            write_aligned_section(&file, hdr.full_off, &full_raw)?;
        }
        file.set_len(hdr.total_bytes)?;
        file.sync_data()?;
        advise_dontneed(&file, 0, 0);
        Ok(SaveStats { n_tokens, n_full_pages, n_swa_pages: 0, file_bytes: hdr.total_bytes, direct_io })
    }

    /// Assemble an arbitrary sequence of persisted full-attention chunks (placed in any order via
    /// NoPE page-table mapping) plus optional trailing `New` tokens, reconstructing the SWA window
    /// and 3-tap conv seam via bounded SWA replay (`<= swa_replay` tokens) without overwriting any
    /// pasted full-attention page.
    pub fn assemble_chunks(
        &self,
        eng: &Engine,
        seq: usize,
        specs: &[DiskChunkSpec<'_>],
        swa_replay: usize,
    ) -> io::Result<(Vec<u32>, AssembleStats)> {
        assert!(eng.paged_decode(), "DiskChunkStore requires INK_PAGED_KV=1");
        assert_eq!(eng.rope_dim(), 0, "DiskChunkStore requires a NoPE model (rope.dimension_count == 0)");
        assert!(seq < eng.streams, "stream {seq} of {}", eng.streams);

        eng.tier_leave(0);
        eng.reset_stream(seq);

        let (_n_swa_slots, n_full_slots) = eng.paged_slot_counts();
        let pb = eng.kind_page_bytes(1);
        let mut all_toks: Vec<u32> = Vec::new();
        let mut pasted_full_pages = 0usize;
        let mut new_ranges: Vec<(usize, usize)> = Vec::new();
        let mut page_ab = (pb % DISK_ALIGN == 0).then(|| AlignedBuf::zeroed(pb));

        for spec in specs {
            match *spec {
                DiskChunkSpec::Cached(name) => {
                    assert_eq!(all_toks.len() % KV_BLK, 0, "Cached chunk must start on a 32-token page boundary");
                    let path = self.chunk_path(name);
                    let (file, _) = open_persistent_read(&path, self.use_direct)?;
                    let hdr = DiskCacheHeader::decode(&read_aligned_section(&file, 0, DISK_ALIGN)?)?;
                    if hdr.rope_dim != 0 {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "chunk is not NoPE (rope_dim != 0)"));
                    }
                    disk_blob_format(&hdr)
                        .check(&eng.kv_format())
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
                    let tok_bytes = read_aligned_section(&file, hdr.toks_off, hdr.toks_len as usize)?;
                    let toks: Vec<u32> = tok_bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                    if hash_tokens(&toks) != hdr.toks_hash {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "chunk token checksum mismatch"));
                    }
                    let base_page = all_toks.len() / KV_BLK;
                    let n_pg = hdr.n_full_pages as usize;
                    let pids: Vec<u32> = {
                        let mut pg = eng.paged.borrow_mut();
                        let p = pg.as_mut().unwrap();
                        (0..n_pg).map(|k| {
                            let pid = p.full.alloc();
                            p.seqs[seq].full.set(base_page + k, pid);
                            pid
                        }).collect()
                    };
                    if let Some(ab) = page_ab.as_mut() {
                        let pg = eng.paged.borrow();
                        let p = pg.as_ref().unwrap();
                        let stride = p.full.n_pages;
                        for s in 0..n_full_slots {
                            for (k, &pid) in pids.iter().enumerate() {
                                let off = hdr.full_off + ((s * n_pg + k) * pb) as u64;
                                file.read_exact_at(&mut ab.as_mut_slice()[..pb], off)?;
                                p.full.buf.write_range((s * stride + pid as usize) * pb, &ab.as_slice()[..pb]);
                            }
                        }
                    } else {
                        let full_raw = read_aligned_section(&file, hdr.full_off, hdr.full_len as usize)?;
                        let pg = eng.paged.borrow();
                        let p = pg.as_ref().unwrap();
                        let stride = p.full.n_pages;
                        for s in 0..n_full_slots {
                            for (k, &pid) in pids.iter().enumerate() {
                                let src = (s * n_pg + k) * pb;
                                p.full.buf.write_range((s * stride + pid as usize) * pb, &full_raw[src..src + pb]);
                            }
                        }
                    }
                    advise_dontneed(&file, 0, 0);
                    all_toks.extend_from_slice(&toks);
                    pasted_full_pages += n_pg;
                }
                DiskChunkSpec::New(toks) => {
                    if !toks.is_empty() {
                        let s0 = all_toks.len();
                        all_toks.extend_from_slice(toks);
                        new_ranges.push((s0, all_toks.len()));
                    }
                }
            }
        }
        let n_tokens = all_toks.len();
        assert!(n_tokens > 0 && n_tokens < eng.max_ctx, "assembled context out of bounds ({n_tokens})");
        eng.set_tokens_on(seq, 0, &all_toks);
        {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            p.seqs[seq].n_pos = n_tokens;
            p.seqs[seq].last_page[1] = n_tokens.div_ceil(KV_BLK) as i64 - 1;
        }
        eng.sync_paged_tables(seq);

        // Determine bounded SWA replay start over the cached prefix before any trailing `New` tokens
        let tail_new_start = match new_ranges.last() {
            Some(&(s0, s1)) if s1 == n_tokens => s0,
            _ => n_tokens,
        };
        // First compute any non-trailing `New` spans (writes full + SWA KV)
        let mut prefilled_new_tokens = 0usize;
        for &(s0, s1) in &new_ranges {
            if s1 == n_tokens { continue; }
            eng.zero_cs_stream(seq);
            eng.ensure_batch((s1 - s0).min(eng.chunk));
            let mut p0 = s0;
            let mut last = None;
            while p0 < s1 {
                let t = (s1 - p0).min(eng.chunk);
                let cb = eng.gpu.cmd();
                eng.encode_prefill_ex(seq, &cb, p0, t, false, false, PrefillOpts { skip_full_kv_write: false, skip_swa_kv_write: false, swa_min_kpos: s0 });
                cb.commit();
                last = Some(cb);
                p0 += t;
                prefilled_new_tokens += t;
            }
            if let Some(cb) = last { cb.waitUntilCompleted(); }
        }

        // Bounded SWA replay over the cached tail `[r0 .. tail_new_start)` with `skip_full_kv_write = true`,
        // followed seamlessly by any trailing `New` tokens `[tail_new_start .. n_tokens)` with `skip_full_kv_write = false`.
        let w = if swa_replay == 0 { EXT } else { swa_replay };
        let r0 = n_tokens.saturating_sub(w).min(tail_new_start);
        eng.zero_cs_stream(seq);
        let swa_replay_tokens = tail_new_start - r0;
        let run_span = |a: usize, b: usize, skip_full: bool, want_logits: bool| {
            if a >= b { return; }
            eng.ensure_batch((b - a).min(eng.chunk));
            let mut p0 = a;
            let mut last = None;
            while p0 < b {
                let t = (b - p0).min(eng.chunk);
                let is_last = p0 + t == b;
                let cb = eng.gpu.cmd();
                eng.encode_prefill_ex(
                    seq,
                    &cb,
                    p0,
                    t,
                    want_logits && is_last,
                    want_logits && is_last,
                    PrefillOpts { skip_full_kv_write: skip_full, skip_swa_kv_write: false, swa_min_kpos: r0 },
                );
                cb.commit();
                last = Some(cb);
                p0 += t;
            }
            if let Some(cb) = last { cb.waitUntilCompleted(); }
        };
        let has_trailing_new = tail_new_start < n_tokens;
        run_span(r0, tail_new_start, true, !has_trailing_new);
        if has_trailing_new {
            run_span(tail_new_start, n_tokens, false, true);
            prefilled_new_tokens += n_tokens - tail_new_start;
        }
        eng.paged_finish_prefill_on(seq);
        let first_token = eng.token_at_on(seq, n_tokens);

        Ok((all_toks, AssembleStats {
            n_tokens,
            pasted_full_pages,
            prefilled_new_tokens,
            swa_replay_tokens,
            first_token,
        }))
    }
}

/// Pack a stream's active partial KIVI kv8 tail (`n_rows` in `1..32`) into a sealed KIVI page block
/// `[n_slots * page_bytes]` so unaligned `.inkd` caches keep the exact 4096 B `O_DIRECT` file layout.
fn pack_kivi_tail_to_pages(fmt: crate::kivi::KvFmt, is_swa: bool, n_slots: usize, n_rows: usize, tail: &[u8]) -> Vec<u8> {
    use crate::engine::{HD, NKV};
    let pb = fmt.page_bytes();
    let hb = fmt.head_bytes();
    let k_4b = fmt.k_is_4b(is_swa);
    let v_4b = fmt.v_is_4b(is_swa);
    let half_len = [
        if k_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
        if v_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
    ];
    let half_sub = [0usize, crate::kivi::half_sub_off(1, k_4b)];
    let mut out = vec![0u8; n_slots * pb];
    let mut mat = [[0.0f32; HD]; KV_BLK];
    for s in 0..n_slots {
        for which in 0..2usize {
            let is_4b = if which == 0 { k_4b } else { v_4b };
            for g in 0..NKV {
                let tbase = (s * 2 * NKV + which * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES;
                for r in 0..n_rows {
                    crate::kvrec::row_to_f32(&tail[tbase + r * HD..tbase + (r + 1) * HD], 1, &mut mat[r]);
                }
                let fill = mat[0];
                for r in n_rows..KV_BLK { mat[r] = fill; }
                let hoff = s * pb + g * hb + half_sub[which];
                crate::kivi::pack_half_block(&mat, is_4b, &mut out[hoff..hoff + half_len[which]]);
            }
        }
    }
    out
}

/// Unpack the first `n_rows` (`1..32`) of a sealed KIVI page block `[n_slots * page_bytes]` into
/// a stream's active kv8 tail buffer (`n_slots * KIVI_TAIL_SLOT_BYTES`).
fn unpack_kivi_pages_to_tail(fmt: crate::kivi::KvFmt, is_swa: bool, n_slots: usize, n_rows: usize, page_raw: &[u8]) -> Vec<u8> {
    use crate::engine::{HD, NKV};
    let pb = fmt.page_bytes();
    let hb = fmt.head_bytes();
    let k_4b = fmt.k_is_4b(is_swa);
    let v_4b = fmt.v_is_4b(is_swa);
    let half_len = [
        if k_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
        if v_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES },
    ];
    let half_sub = [0usize, crate::kivi::half_sub_off(1, k_4b)];
    let mut tail = vec![0u8; n_slots * crate::kivi::KIVI_TAIL_SLOT_BYTES];
    let mut frow = [0.0f32; HD];
    for s in 0..n_slots {
        for which in 0..2usize {
            let is_4b = if which == 0 { k_4b } else { v_4b };
            for g in 0..NKV {
                let hoff = s * pb + g * hb + half_sub[which];
                let tbase = (s * 2 * NKV + which * NKV + g) * crate::kivi::KIVI_TAIL_HEAD_BYTES;
                for r in 0..n_rows {
                    crate::kivi::unpack_row(&page_raw[hoff..hoff + half_len[which]], is_4b, r, &mut frow);
                    crate::kvrec::f32_to_row(&frow, 1, &mut tail[tbase + r * HD..tbase + (r + 1) * HD]);
                }
            }
        }
    }
    tail
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trips_and_aligns_sections() {
        let toks: Vec<u32> = (0..1500).map(|i| (i * 13 + 7) as u32).collect();
        let fp = model_fingerprint(131072, 8, 40, 0, 0.1, 128.0, 131072, 3072);
        for (kvb, kv4, save_cs, swa_pages) in [(2, false, true, 0), (1, false, true, 0), (1, true, true, 0), (2, false, false, 0), (1, false, true, 33), (1, true, true, 33)] {
            let h = DiskCacheHeader::build(
                toks.len(),
                kvb,
                kv4,
                8,
                40,
                swa_pages,
                save_cs,
                131072,
                0,
                42,
                fp,
                hash_tokens(&toks),
            );
            let raw = h.encode();
            assert_eq!(raw.len(), DISK_ALIGN);
            let back = DiskCacheHeader::decode(&raw).unwrap();
            assert_eq!(back, h);
            assert_eq!(back.toks_off % DISK_ALIGN as u64, 0);
            assert_eq!(back.full_off % DISK_ALIGN as u64, 0);
            assert_eq!(back.cs_off % DISK_ALIGN as u64, 0);
            assert_eq!(back.swa_meta_off % DISK_ALIGN as u64, 0);
            assert_eq!(back.swa_off % DISK_ALIGN as u64, 0);
            assert_eq!(back.logits_off % DISK_ALIGN as u64, 0);
            assert_eq!(back.total_bytes % DISK_ALIGN as u64, 0);
            assert_eq!(back.has_cs(), save_cs);
            assert_eq!(back.has_swa(), swa_pages > 0);
            assert_eq!(back.has_logits(), swa_pages > 0);
            assert_eq!(back.is_kv8(), kvb == 1);
            assert_eq!(back.is_kv4(), kv4);
            assert_eq!(back.n_full_pages as usize, 1500usize.div_ceil(KV_BLK));
        }
    }

    #[test]
    fn header_rejects_corruption_and_bad_magic() {
        let h = DiskCacheHeader::build(128, 2, false, 8, 40, 0, true, 131072, 0, 0, 99, 123);
        let mut raw = h.encode();
        raw[16] ^= 0xff;
        assert!(DiskCacheHeader::decode(&raw).is_err());

        let mut bad_magic = h.encode();
        bad_magic[0] = b'X';
        assert!(DiskCacheHeader::decode(&bad_magic).is_err());
    }

    #[test]
    fn bounded_replay_ranges_cover_short_long_and_exact_paste() {
        // Short context (< EXT): replays from 0
        assert_eq!(bounded_replay_range(500, EXT, false), Some((0, 500)));
        // Long context (> EXT): bounded to last EXT tokens
        assert_eq!(bounded_replay_range(2048, EXT, false), Some((1024, 2048)));
        assert_eq!(bounded_replay_range(16384, EXT, false), Some((15360, 16384)));
        // Exact paste: SWA saved and replay_window == 0 -> no replay
        assert_eq!(bounded_replay_range(2048, 0, true), None);
        // If SWA not saved, replay_window == 0 defaults to EXT
        assert_eq!(bounded_replay_range(2048, 0, false), Some((1024, 2048)));
        // Custom repair/replay windows (W=3 conv-exact, 256, EXT+3)
        assert_eq!(bounded_replay_range(2048, 3, false), Some((2045, 2048)));
        assert_eq!(bounded_replay_range(2048, EXT + 3, false), Some((1021, 2048)));
        assert_eq!(bounded_replay_range(0, EXT, false), None);
    }

    #[test]
    fn disk_size_savings_without_swa_are_substantial() {
        // At 1024 tokens in kv8: full-only (32 * 8 * 64 KiB = 16 MiB) vs with SWA (+ 33 * 40 * 64 KiB = 82.5 MiB)
        let h_replay = DiskCacheHeader::build(1024, 1, false, 8, 40, 0, true, 131072, 0, 0, 1, 2);
        let h_exact = DiskCacheHeader::build(1024, 1, false, 8, 40, 33, true, 131072, 0, 0, 1, 2);
        assert!(h_replay.total_bytes * 4 < h_exact.total_bytes);
    }
}
