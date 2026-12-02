//! Pre-processed `.ikv` KV cartridges for Inkling 2 Mini (NoPE full-attention pages).
//!
//! Because Inkling 2 Mini has zero RoPE (`rope.dimension_count == 0`) on its 8 global full-attention
//! slots, any file or document can be compiled ONCE into a 4 KiB-aligned `.ikv` cartridge:
//!   - Prepends a throwaway `bos_sink` prefix (default 8 tokens) during prefill, then strips it via
//!     `Engine::gpu_reloc_paged_rows` so token 0 of the file never absorbs the BOS attention sink.
//!   - Stores raw full-attention pages (`fp16`, `kv8`, or `WHT-KV4`) alongside the exact token IDs.
//!   - Mounts whole files OR arbitrary page-aligned slices (`sed`/ranged reads!) directly into
//!     `PagedBatchEngine`'s `ChunkCache` (GPU VRAM or Host RAM spill tier) for cross-user &
//!     multi-agent reuse at ANY offset with zero full-slot recomputation!

use crate::engine::Engine;
use crate::kvcache_disk::hash_tokens;
use crate::paged::KV_BLK;
use crate::scr::RowReloc;
use crate::session::Session;
use crate::tokenizer::Tokenizer;

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const IKV_MAGIC: &[u8; 8] = b"INKIKV01";
pub const IKV_VERSION: u32 = 1;
pub const IKV_ALIGN: usize = 4096;
pub const DEFAULT_BOS_SINK: usize = 8;

/// KV storage encoding stored in an `.ikv` cartridge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum IkvMode {
    Fp16 = 0,
    Kv8 = 1,
    Kv4 = 2,
}

impl IkvMode {
    pub fn from_engine(eng: &Engine) -> Self {
        if eng.kv4 {
            IkvMode::Kv4
        } else if eng.kv8 {
            IkvMode::Kv8
        } else {
            IkvMode::Fp16
        }
    }

    pub fn from_u32(v: u32) -> io::Result<Self> {
        match v {
            0 => Ok(IkvMode::Fp16),
            1 => Ok(IkvMode::Kv8),
            2 => Ok(IkvMode::Kv4),
            _ => Err(io::Error::new(io::ErrorKind::InvalidData, format!("unknown ikv mode {v}"))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            IkvMode::Fp16 => "fp16",
            IkvMode::Kv8 => "kv8",
            IkvMode::Kv4 => "kv4",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IkvHeader {
    pub version: u32,
    pub mode: IkvMode,
    pub bos_stripped: u32,
    pub n_tokens: u32,
    pub n_pages: u32,
    pub n_full: u32,
    pub page_bytes: u32,
    pub model_fp: u64,
    pub token_hash: u64,
    pub payload_off: u64,
    pub label: String,
}

impl IkvHeader {
    pub fn encode(&self) -> [u8; IKV_ALIGN] {
        let mut buf = [0u8; IKV_ALIGN];
        buf[0..8].copy_from_slice(IKV_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&(self.mode as u32).to_le_bytes());
        buf[16..20].copy_from_slice(&self.bos_stripped.to_le_bytes());
        buf[20..24].copy_from_slice(&self.n_tokens.to_le_bytes());
        buf[24..28].copy_from_slice(&self.n_pages.to_le_bytes());
        buf[28..32].copy_from_slice(&self.n_full.to_le_bytes());
        buf[32..36].copy_from_slice(&self.page_bytes.to_le_bytes());
        buf[40..48].copy_from_slice(&self.model_fp.to_le_bytes());
        buf[48..56].copy_from_slice(&self.token_hash.to_le_bytes());
        buf[56..64].copy_from_slice(&self.payload_off.to_le_bytes());
        let lb = self.label.as_bytes();
        let max_l = IKV_ALIGN - 68;
        let llen = lb.len().min(max_l);
        buf[64..68].copy_from_slice(&(llen as u32).to_le_bytes());
        buf[68..68 + llen].copy_from_slice(&lb[..llen]);
        buf
    }

    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        if buf.len() < IKV_ALIGN || &buf[0..8] != IKV_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not an INKIKV01 cartridge"));
        }
        let rd_u32 = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
        let rd_u64 = |o: usize| u64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
        let version = rd_u32(8);
        if version != IKV_VERSION {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("unsupported ikv version {version}")));
        }
        let mode = IkvMode::from_u32(rd_u32(12))?;
        let bos_stripped = rd_u32(16);
        let n_tokens = rd_u32(20);
        let n_pages = rd_u32(24);
        let n_full = rd_u32(28);
        let page_bytes = rd_u32(32);
        let model_fp = rd_u64(40);
        let token_hash = rd_u64(48);
        let payload_off = rd_u64(56);
        let llen = (rd_u32(64) as usize).min(IKV_ALIGN - 68);
        let label = String::from_utf8_lossy(&buf[68..68 + llen]).to_string();
        if n_tokens == 0 || n_tokens as usize % KV_BLK != 0 || n_pages as usize != n_tokens as usize / KV_BLK {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid ikv token/page count: n_tokens={n_tokens}, n_pages={n_pages}"),
            ));
        }
        if n_full == 0 || page_bytes == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid ikv zero slot/page size"));
        }
        let min_off = IKV_ALIGN as u64 + (n_tokens as u64) * 4;
        if payload_off < min_off {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid ikv payload_off {payload_off} < {min_off}"),
            ));
        }
        Ok(Self {
            version,
            mode,
            bos_stripped,
            n_tokens,
            n_pages,
            n_full,
            page_bytes,
            model_fp,
            token_hash,
            payload_off,
            label,
        })
    }

    pub fn page_stride_bytes(&self) -> usize {
        self.n_full as usize * self.page_bytes as usize
    }

    pub fn payload_bytes(&self) -> usize {
        self.n_pages as usize * self.page_stride_bytes()
    }
}

/// Loaded `.ikv` cartridge in host RAM (tokens + raw full-attention pages).
#[derive(Clone)]
pub struct IkvCartridge {
    pub header: IkvHeader,
    pub tokens: Vec<u32>,
    /// `n_pages` entries, each `[n_full * page_bytes]` raw GPU page bytes.
    pub pages: Vec<Vec<u8>>,
}

impl IkvCartridge {
    /// Validate that this cartridge matches the loaded `Engine` (model fingerprint + KV encoding).
    pub fn validate_for_engine(&self, eng: &Engine) -> Result<(), String> {
        let want_mode = IkvMode::from_engine(eng);
        if self.header.mode != want_mode {
            return Err(format!(
                "ikv mode mismatch: cartridge is {:?}, engine is {:?}",
                self.header.mode, want_mode
            ));
        }
        let (_, n_full) = eng.paged_slot_counts();
        let pb = eng.kind_page_bytes(1);
        if self.header.n_full as usize != n_full || self.header.page_bytes as usize != pb {
            return Err(format!(
                "ikv geometry mismatch: cartridge {}x{} B vs engine {}x{} B",
                self.header.n_full, self.header.page_bytes, n_full, pb
            ));
        }
        let fp = engine_fingerprint(eng);
        if self.header.model_fp != fp {
            return Err(format!(
                "ikv model fingerprint mismatch: cartridge 0x{:016x} vs engine 0x{:016x}",
                self.header.model_fp, fp
            ));
        }
        Ok(())
    }

    /// Extract a page-aligned slice `[start_page .. end_page)` (`(tokens, raw_full_pages)`).
    /// Useful for ranged `sed` / `read_file` slices with zero GPU recomputation!
    pub fn slice_pages(&self, start_page: usize, end_page: usize) -> Option<(Vec<u32>, Vec<Vec<u8>>)> {
        let np = self.pages.len();
        let sp = start_page.min(np);
        let ep = end_page.min(np);
        if sp >= ep {
            return None;
        }
        let t0 = sp * KV_BLK;
        let t1 = (ep * KV_BLK).min(self.tokens.len());
        if t1 <= t0 {
            return None;
        }
        // Only whole 32-token pages are reusable as position-independent NoPE chunks unless trailing.
        let aligned_len = ((t1 - t0) / KV_BLK) * KV_BLK;
        if aligned_len == 0 {
            return None;
        }
        let n_take = aligned_len / KV_BLK;
        Some((
            self.tokens[t0..t0 + aligned_len].to_vec(),
            self.pages[sp..sp + n_take].to_vec(),
        ))
    }

    /// Extract a token-range slice `[start_tok .. end_tok)` snapped inward to whole 32-token pages.
    pub fn slice_tokens_aligned(&self, start_tok: usize, end_tok: usize) -> Option<(Vec<u32>, Vec<Vec<u8>>)> {
        let sp = start_tok.div_ceil(KV_BLK);
        let ep = end_tok.min(self.tokens.len()) / KV_BLK;
        self.slice_pages(sp, ep)
    }
}

pub fn engine_fingerprint(eng: &Engine) -> u64 {
    eng.model_fingerprint()
}

fn align_up(n: usize, a: usize) -> usize {
    (n + a - 1) & !(a - 1)
}

/// Compile `text` into a BOS-stripped, 4 KiB-aligned `.ikv` cartridge on disk.
/// Uses stream `0` of `eng` and resets stream `0` before returning (0 page leaks).
pub fn pack_ikv(
    eng: &Engine,
    tk: &Tokenizer,
    text: &str,
    label: &str,
    bos_sink: usize,
    out_path: &Path,
) -> io::Result<IkvHeader> {
    pack_ikv_on(eng, 0, tk, text, label, bos_sink, out_path)
}

/// Like `pack_ikv`, using a caller-specified free stream `slot` (resets `slot` before returning).
pub fn pack_ikv_on(
    eng: &Engine,
    slot: usize,
    tk: &Tokenizer,
    text: &str,
    label: &str,
    bos_sink: usize,
    out_path: &Path,
) -> io::Result<IkvHeader> {
    assert!(eng.paged_decode(), "pack_ikv requires paged KV");
    if eng.tier_on() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "pack_ikv cannot combine with --kv-disk",
        ));
    }
    eng.assert_nope("pack_ikv");

    let content_toks = tk.encode(text, false);
    if content_toks.len() < KV_BLK {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("content too short for .ikv ({} tokens < {KV_BLK})", content_toks.len()),
        ));
    }
    let aligned_n = (content_toks.len() / KV_BLK) * KV_BLK;
    let content_toks = &content_toks[..aligned_n];
    let n_pages = aligned_n / KV_BLK;

    // Validate total length BEFORE allocating `full_input` (prevents OOM/overflow on untrusted `bos_sink`).
    let total_in = bos_sink.saturating_add(aligned_n);
    if total_in.saturating_add(2) >= eng.max_ctx {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("content ({aligned_n} + {bos_sink} tok) exceeds engine max_ctx {}", eng.max_ctx),
        ));
    }

    // Check free page headroom before touching the pool so live servers never panic under load.
    let total_src = total_in.div_ceil(KV_BLK);
    let need_full = total_src + if bos_sink > 0 { n_pages } else { 0 };
    let need_swa = crate::paged::seq_page_demand(total_in)
        .0
        .max(crate::paged::swa_pages(eng.chunk).min(total_src));
    {
        let pg = eng.paged.borrow();
        let p = pg.as_ref().unwrap();
        if p.free_pages(0) < need_swa || p.free_pages(1) < need_full {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!(
                    "insufficient free pages for pack_ikv (need {need_swa} SWA / {need_full} full, free {} / {})",
                    p.free_pages(0), p.free_pages(1)
                ),
            ));
        }
    }

    // Prepend `bos_sink` throwaway sink tokens (e.g. newlines) so token 0 of the content never
    // absorbs the BOS attention sink, then strip them via `gpu_reloc_paged_rows`!
    let mut full_input = Vec::with_capacity(total_in);
    if bos_sink > 0 {
        let nl = tk.encode("\n", false);
        let pad_tok = nl.first().copied().unwrap_or(0);
        for _ in 0..bos_sink {
            full_input.push(pad_tok);
        }
    }
    full_input.extend_from_slice(content_toks);

    eng.reset_stream(slot);
    {
        let mut ses = Session::with_stream(eng, tk, slot);
        let _ = ses.prefill(&full_input);
    }

    // Read the `n_pages` clean full-attention pages: if `bos_sink > 0`, relocate rows
    // `[bos_sink .. bos_sink + aligned_n)` into freshly allocated clean pages `[0 .. n_pages)`!
    let raw_pages: Vec<Vec<u8>> = if bos_sink == 0 {
        let pids: Vec<u32> = {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            (0..n_pages).map(|lp| p.seqs[slot].full.entry(lp)).collect()
        };
        pids.into_iter().map(|pid| eng.read_page_all_slots_raw(1, pid)).collect()
    } else {
        let (src_pids, dst_pids) = {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            let total_src = full_input.len().div_ceil(KV_BLK);
            let sp: Vec<u32> = (0..total_src).map(|lp| p.seqs[slot].full.entry(lp)).collect();
            let mut dp = Vec::with_capacity(n_pages);
            for _ in 0..n_pages {
                dp.push(p.full.alloc());
            }
            (sp, dp)
        };
        let run = RowReloc { old_pos: bos_sink, new_pos: 0, len: aligned_n };
        eng.gpu_reloc_paged_rows(1, &src_pids, &dst_pids, 0, 0, &[run]);
        let pages: Vec<Vec<u8>> = dst_pids.iter().map(|&pid| eng.read_page_all_slots_raw(1, pid)).collect();
        {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            for pid in dst_pids {
                p.unpin_pid(1, pid);
            }
        }
        pages
    };
    eng.reset_stream(slot);

    let (_, n_full) = eng.paged_slot_counts();
    let page_bytes = eng.kind_page_bytes(1);
    let tok_bytes = aligned_n * 4;
    let payload_off = IKV_ALIGN + align_up(tok_bytes, IKV_ALIGN);
    let hdr = IkvHeader {
        version: IKV_VERSION,
        mode: IkvMode::from_engine(eng),
        bos_stripped: bos_sink as u32,
        n_tokens: aligned_n as u32,
        n_pages: n_pages as u32,
        n_full: n_full as u32,
        page_bytes: page_bytes as u32,
        model_fp: engine_fingerprint(eng),
        token_hash: hash_tokens(content_toks),
        payload_off: payload_off as u64,
        label: label.to_string(),
    };

    write_ikv_file(out_path, &hdr, content_toks, &raw_pages)?;
    Ok(hdr)
}

pub fn write_ikv_file(path: &Path, hdr: &IkvHeader, tokens: &[u32], pages: &[Vec<u8>]) -> io::Result<()> {
    let mut f = File::create(path)?;
    f.write_all(&hdr.encode())?;
    let mut tok_buf = Vec::with_capacity(tokens.len() * 4);
    for &t in tokens {
        tok_buf.extend_from_slice(&t.to_le_bytes());
    }
    f.write_all(&tok_buf)?;
    let pad = (hdr.payload_off as usize) - (IKV_ALIGN + tok_buf.len());
    if pad > 0 {
        f.write_all(&vec![0u8; pad])?;
    }
    for p in pages {
        debug_assert_eq!(p.len(), hdr.page_stride_bytes());
        f.write_all(p)?;
    }
    f.sync_all()?;
    Ok(())
}

pub fn inspect_ikv(path: &Path) -> io::Result<IkvHeader> {
    let mut f = File::open(path)?;
    let mut hbuf = [0u8; IKV_ALIGN];
    f.read_exact(&mut hbuf)?;
    IkvHeader::decode(&hbuf)
}

pub fn load_ikv(path: &Path) -> io::Result<IkvCartridge> {
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len();
    if file_len < IKV_ALIGN as u64 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "ikv file shorter than header"));
    }
    let mut hbuf = [0u8; IKV_ALIGN];
    f.read_exact(&mut hbuf)?;
    let hdr = IkvHeader::decode(&hbuf)?;

    // Validate header sizes against actual file length BEFORE allocating.
    let tok_bytes = (hdr.n_tokens as u64)
        .checked_mul(4)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ikv token byte length overflow"))?;
    let tok_end = (IKV_ALIGN as u64)
        .checked_add(tok_bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ikv token range overflow"))?;
    if tok_end > hdr.payload_off || hdr.payload_off > file_len {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "ikv payload_off out of file bounds"));
    }
    let stride_u64 = (hdr.n_full as u64)
        .checked_mul(hdr.page_bytes as u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ikv page stride overflow"))?;
    let payload_bytes = (hdr.n_pages as u64)
        .checked_mul(stride_u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ikv payload byte length overflow"))?;
    let payload_end = hdr
        .payload_off
        .checked_add(payload_bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ikv payload end overflow"))?;
    if payload_end > file_len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("ikv payload exceeds file size ({payload_end} > {file_len})"),
        ));
    }

    let mut tbuf = vec![0u8; tok_bytes as usize];
    f.read_exact(&mut tbuf)?;
    let tokens: Vec<u32> = tbuf
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if hash_tokens(&tokens) != hdr.token_hash {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "ikv token hash mismatch"));
    }

    f.seek(SeekFrom::Start(hdr.payload_off))?;

    let stride = stride_u64 as usize;
    let mut pages = Vec::with_capacity(hdr.n_pages as usize);
    for _ in 0..hdr.n_pages {
        let mut p = vec![0u8; stride];
        f.read_exact(&mut p)?;
        pages.push(p);
    }
    Ok(IkvCartridge { header: hdr, tokens, pages })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ikv_header_and_file_roundtrip_and_slice() {
        let tokens: Vec<u32> = (0..128).map(|i| 100 + i).collect();
        let stride = 8 * 64;
        let pages: Vec<Vec<u8>> = (0..4).map(|p| vec![(p * 17 + 3) as u8; stride]).collect();
        let payload_off = IKV_ALIGN + align_up(tokens.len() * 4, IKV_ALIGN);
        let hdr = IkvHeader {
            version: IKV_VERSION,
            mode: IkvMode::Kv4,
            bos_stripped: DEFAULT_BOS_SINK as u32,
            n_tokens: tokens.len() as u32,
            n_pages: 4,
            n_full: 8,
            page_bytes: 64,
            model_fp: 0x1234_5678_9abc_def0,
            token_hash: hash_tokens(&tokens),
            payload_off: payload_off as u64,
            label: "src/engine.rs".into(),
        };
        let tmp = std::env::temp_dir().join("inkling_test_roundtrip.ikv");
        write_ikv_file(&tmp, &hdr, &tokens, &pages).unwrap();
        let h2 = inspect_ikv(&tmp).unwrap();
        assert_eq!(h2, hdr);
        let loaded = load_ikv(&tmp).unwrap();
        assert_eq!(loaded.tokens, tokens);
        assert_eq!(loaded.pages, pages);

        let (stoks, spages) = loaded.slice_pages(1, 3).unwrap();
        assert_eq!(stoks, tokens[32..96]);
        assert_eq!(spages.len(), 2);
        assert_eq!(spages[0], pages[1]);
        assert_eq!(spages[1], pages[2]);

        let (atoks, apages) = loaded.slice_tokens_aligned(10, 120).unwrap();
        assert_eq!(atoks, tokens[32..96]);
        assert_eq!(apages.len(), 2);
        let _ = std::fs::remove_file(&tmp);

        // Reject crafted header claiming huge payload on a 4 KiB file before allocating
        let bad_hdr = IkvHeader {
            n_tokens: 32,
            n_pages: 1,
            n_full: u32::MAX,
            page_bytes: u32::MAX,
            payload_off: (IKV_ALIGN * 2) as u64,
            label: "bad".into(),
            ..hdr
        };
        let bad_tmp = std::env::temp_dir().join("inkling_test_crafted.ikv");
        std::fs::write(&bad_tmp, bad_hdr.encode()).unwrap();
        assert!(load_ikv(&bad_tmp).is_err());
        let _ = std::fs::remove_file(&bad_tmp);
    }
}
