//! Pre-processed `.ikv` KV cartridges for Inkling 2 Mini (NoPE full-attention pages + optional
//! trailing SWA window & 3-tap conv seam).
//!
//! Because Inkling 2 Mini has zero RoPE (`rope.dimension_count == 0`) on its 8 global full-attention
//! slots, any file or document can be compiled ONCE into a 4 KiB-aligned `.ikv` cartridge:
//!   - Prepends an optional throwaway `bos_sink` prefix (default 8 tokens; 0 for pos-0 exact prefix
//!     cartridges) during prefill, then strips it via `Engine::gpu_reloc_paged_rows` so token 0 of
//!     an arbitrary-offset file never absorbs the BOS attention sink.
//!   - Stores raw full-attention pages (`fp16`, `kv8`, or `WHT-KV4`) alongside the exact token IDs.
//!   - In v2 (default), also stores the trailing SWA window (up to 32 pages / 1024 tokens, `kv8`
//!     under `--kv4`/`--kv8` or `fp16`) and the 48-slot 3-tap conv seam (`CS_SEQ * 4` bytes) at the
//!     end of the file, enabling zero-replay paste for sub-1024-token files AND arbitrary-offset
//!     end-of-prompt files alike!
//!   - Mounts whole files OR arbitrary page-aligned slices (`sed`/ranged reads!) directly into
//!     `PagedBatchEngine`'s `ChunkCache` (GPU VRAM or Host RAM spill tier) for cross-user &
//!     multi-agent reuse at ANY offset with zero full-slot recomputation!

use crate::engine::{Engine, CS_SEQ};
use crate::kvcache_disk::hash_tokens;
use crate::paged::{KV_BLK, SWA_PAGES};
use crate::scr::RowReloc;
use crate::session::Session;
use crate::tokenizer::Tokenizer;

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const IKV_MAGIC: &[u8; 8] = b"INKIKV01";
pub const IKV_VERSION: u32 = 2;
pub const IKV_ALIGN: usize = 4096;
pub const DEFAULT_BOS_SINK: usize = 8;

/// KV storage encoding stored in an `.ikv` cartridge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum IkvMode {
    Fp16 = 0,
    Kv8 = 1,
    Kv4 = 2,
    Kv4All = 3,
    Kivi64 = 4,
    Kivi72 = 5,
    Kv4SwaKivi64 = 6,
    Kv8SwaKivi64 = 7,
    Fp16SwaKivi64 = 8,
    Kv4SwaKivi72 = 9,
    Kv8SwaKivi72 = 10,
    Fp16SwaKivi72 = 11,
    Kivi72SwaKivi64 = 12,
    Kivi64SwaKivi72 = 13,
}

impl IkvMode {
    pub fn from_engine(eng: &Engine) -> Self {
        use crate::kivi::KvFmt;
        match (eng.full_fmt, eng.swa_fmt) {
            (KvFmt::Kivi64, KvFmt::Kivi64) => IkvMode::Kivi64,
            (KvFmt::Kivi72, KvFmt::Kivi72) => IkvMode::Kivi72,
            (KvFmt::Kv4, KvFmt::Kivi64) => IkvMode::Kv4SwaKivi64,
            (KvFmt::Kv8, KvFmt::Kivi64) => IkvMode::Kv8SwaKivi64,
            (KvFmt::Fp16, KvFmt::Kivi64) => IkvMode::Fp16SwaKivi64,
            (KvFmt::Kv4, KvFmt::Kivi72) => IkvMode::Kv4SwaKivi72,
            (KvFmt::Kv8, KvFmt::Kivi72) => IkvMode::Kv8SwaKivi72,
            (KvFmt::Fp16, KvFmt::Kivi72) => IkvMode::Fp16SwaKivi72,
            (KvFmt::Kivi72, KvFmt::Kivi64) => IkvMode::Kivi72SwaKivi64,
            (KvFmt::Kivi64, KvFmt::Kivi72) => IkvMode::Kivi64SwaKivi72,
            (KvFmt::Kv4, KvFmt::Kv4) => IkvMode::Kv4All,
            (KvFmt::Kv4, _) => IkvMode::Kv4,
            (KvFmt::Kv8, _) => IkvMode::Kv8,
            _ => IkvMode::Fp16,
        }
    }

    pub fn from_u32(v: u32) -> io::Result<Self> {
        match v {
            0 => Ok(IkvMode::Fp16),
            1 => Ok(IkvMode::Kv8),
            2 => Ok(IkvMode::Kv4),
            3 => Ok(IkvMode::Kv4All),
            4 => Ok(IkvMode::Kivi64),
            5 => Ok(IkvMode::Kivi72),
            6 => Ok(IkvMode::Kv4SwaKivi64),
            7 => Ok(IkvMode::Kv8SwaKivi64),
            8 => Ok(IkvMode::Fp16SwaKivi64),
            9 => Ok(IkvMode::Kv4SwaKivi72),
            10 => Ok(IkvMode::Kv8SwaKivi72),
            11 => Ok(IkvMode::Fp16SwaKivi72),
            12 => Ok(IkvMode::Kivi72SwaKivi64),
            13 => Ok(IkvMode::Kivi64SwaKivi72),
            _ => Err(io::Error::new(io::ErrorKind::InvalidData, format!("unknown ikv mode {v}"))),
        }
    }

    pub fn fmts(self) -> (crate::kivi::KvFmt, crate::kivi::KvFmt) {
        use crate::kivi::KvFmt;
        match self {
            IkvMode::Fp16 => (KvFmt::Fp16, KvFmt::Fp16),
            IkvMode::Kv8 => (KvFmt::Kv8, KvFmt::Kv8),
            IkvMode::Kv4 => (KvFmt::Kv4, KvFmt::Kv8),
            IkvMode::Kv4All => (KvFmt::Kv4, KvFmt::Kv4),
            IkvMode::Kivi64 => (KvFmt::Kivi64, KvFmt::Kivi64),
            IkvMode::Kivi72 => (KvFmt::Kivi72, KvFmt::Kivi72),
            IkvMode::Kv4SwaKivi64 => (KvFmt::Kv4, KvFmt::Kivi64),
            IkvMode::Kv8SwaKivi64 => (KvFmt::Kv8, KvFmt::Kivi64),
            IkvMode::Fp16SwaKivi64 => (KvFmt::Fp16, KvFmt::Kivi64),
            IkvMode::Kv4SwaKivi72 => (KvFmt::Kv4, KvFmt::Kivi72),
            IkvMode::Kv8SwaKivi72 => (KvFmt::Kv8, KvFmt::Kivi72),
            IkvMode::Fp16SwaKivi72 => (KvFmt::Fp16, KvFmt::Kivi72),
            IkvMode::Kivi72SwaKivi64 => (KvFmt::Kivi72, KvFmt::Kivi64),
            IkvMode::Kivi64SwaKivi72 => (KvFmt::Kivi64, KvFmt::Kivi72),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            IkvMode::Fp16 => "fp16",
            IkvMode::Kv8 => "kv8",
            IkvMode::Kv4 => "kv4",
            IkvMode::Kv4All => "kv4-all",
            IkvMode::Kivi64 => "kivi64",
            IkvMode::Kivi72 => "kivi72",
            IkvMode::Kv4SwaKivi64 => "kv4+swa-kivi64",
            IkvMode::Kv8SwaKivi64 => "kv8+swa-kivi64",
            IkvMode::Fp16SwaKivi64 => "fp16+swa-kivi64",
            IkvMode::Kv4SwaKivi72 => "kv4+swa-kivi72",
            IkvMode::Kv8SwaKivi72 => "kv8+swa-kivi72",
            IkvMode::Fp16SwaKivi72 => "fp16+swa-kivi72",
            IkvMode::Kivi72SwaKivi64 => "kivi72+swa-kivi64",
            IkvMode::Kivi64SwaKivi72 => "kivi64+swa-kivi72",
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
    /// Trailing SWA + 3-tap conv seam metadata (all 0 in v1 or `--no-swa-seam` cartridges).
    pub n_swa_pages: u32,
    pub n_swa_slots: u32,
    pub swa_page_bytes: u32,
    pub cs_bytes: u32,
    pub seam_off: u64,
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
        if self.version == 1 {
            let lb = self.label.as_bytes();
            let max_l = IKV_ALIGN - 68;
            let llen = lb.len().min(max_l);
            buf[64..68].copy_from_slice(&(llen as u32).to_le_bytes());
            buf[68..68 + llen].copy_from_slice(&lb[..llen]);
        } else {
            buf[64..68].copy_from_slice(&self.n_swa_pages.to_le_bytes());
            buf[68..72].copy_from_slice(&self.n_swa_slots.to_le_bytes());
            buf[72..76].copy_from_slice(&self.swa_page_bytes.to_le_bytes());
            buf[76..80].copy_from_slice(&self.cs_bytes.to_le_bytes());
            buf[80..88].copy_from_slice(&self.seam_off.to_le_bytes());
            // 88..92 reserved (0)
            let lb = self.label.as_bytes();
            let max_l = IKV_ALIGN - 96;
            let llen = lb.len().min(max_l);
            buf[92..96].copy_from_slice(&(llen as u32).to_le_bytes());
            buf[96..96 + llen].copy_from_slice(&lb[..llen]);
        }
        buf
    }

    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        if buf.len() < IKV_ALIGN || &buf[0..8] != IKV_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not an INKIKV01 cartridge"));
        }
        let rd_u32 = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
        let rd_u64 = |o: usize| u64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
        let version = rd_u32(8);
        if version != 1 && version != IKV_VERSION {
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
        let (n_swa_pages, n_swa_slots, swa_page_bytes, cs_bytes, seam_off, label) = if version == 1 {
            let llen = (rd_u32(64) as usize).min(IKV_ALIGN - 68);
            let label = String::from_utf8_lossy(&buf[68..68 + llen]).to_string();
            (0, 0, 0, 0, 0, label)
        } else {
            let n_swa_pages = rd_u32(64);
            let n_swa_slots = rd_u32(68);
            let swa_page_bytes = rd_u32(72);
            let cs_bytes = rd_u32(76);
            let seam_off = rd_u64(80);
            let llen = (rd_u32(92) as usize).min(IKV_ALIGN - 96);
            let label = String::from_utf8_lossy(&buf[96..96 + llen]).to_string();
            (n_swa_pages, n_swa_slots, swa_page_bytes, cs_bytes, seam_off, label)
        };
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
        if n_swa_pages == 0 {
            if n_swa_slots != 0 || swa_page_bytes != 0 || cs_bytes != 0 || seam_off != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid ikv non-zero seam metadata with n_swa_pages=0",
                ));
            }
        } else {
            if n_swa_pages > n_pages || n_swa_pages as usize > SWA_PAGES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid ikv n_swa_pages={n_swa_pages} (n_pages={n_pages}, max={SWA_PAGES})"),
                ));
            }
            if n_swa_slots == 0 || swa_page_bytes == 0 || cs_bytes == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid ikv zero swa/cs seam size",
                ));
            }
            if seam_off < payload_off {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid ikv seam_off {seam_off} < payload_off {payload_off}"),
                ));
            }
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
            n_swa_pages,
            n_swa_slots,
            swa_page_bytes,
            cs_bytes,
            seam_off,
            label,
        })
    }

    pub fn has_seam(&self) -> bool {
        self.n_swa_pages > 0
    }

    pub fn page_stride_bytes(&self) -> usize {
        self.n_full as usize * self.page_bytes as usize
    }

    pub fn payload_bytes(&self) -> usize {
        self.n_pages as usize * self.page_stride_bytes()
    }

    pub fn swa_page_stride_bytes(&self) -> usize {
        self.n_swa_slots as usize * self.swa_page_bytes as usize
    }

    pub fn seam_bytes(&self) -> usize {
        if self.n_swa_pages == 0 {
            0
        } else {
            self.n_swa_pages as usize * (4 + self.swa_page_stride_bytes()) + self.cs_bytes as usize
        }
    }
}

/// Optional trailing SWA window + 48-slot 3-tap conv state stored at the end of a v2 `.ikv` cartridge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IkvTailSeam {
    /// Trailing SWA pages `(logical_page_in_cartridge, raw_all_slots_bytes)`.
    pub swa_pages: Vec<(usize, Vec<u8>)>,
    /// 48-slot 3-tap conv state snapshot (`CS_SEQ * 4` bytes) at the exact end of the cartridge.
    pub cs_seam: Vec<u8>,
}

/// Loaded `.ikv` cartridge in host RAM (tokens + raw full-attention pages + optional SWA/CS seam).
#[derive(Clone)]
pub struct IkvCartridge {
    pub header: IkvHeader,
    pub tokens: Vec<u32>,
    /// `n_pages` entries, each `[n_full * page_bytes]` raw GPU page bytes.
    pub pages: Vec<Vec<u8>>,
    /// Optional trailing SWA window + 3-tap conv seam at the end of the cartridge.
    pub seam: Option<IkvTailSeam>,
}

impl IkvCartridge {
    /// Validate that this cartridge matches the loaded `Engine` (layout + model fingerprint),
    /// including SWA & conv-state geometry when a trailing seam is present. The layout predicate is
    /// [`crate::engine::KvFormat::check`], shared with the disk cache and CPU promotion.
    pub fn validate_for_engine(&self, eng: &Engine) -> Result<(), String> {
        let (full_fmt, swa_fmt) = self.header.mode.fmts();
        let kvb = if matches!(full_fmt, crate::kivi::KvFmt::Fp16) { 2 } else { 1 };
        let kv4 = full_fmt.is_kv4();
        let blob = crate::engine::KvFormat {
            kvb,
            kv4,
            full_fmt,
            swa_fmt,
            n_full_slots: self.header.n_full as usize,
            n_swa_slots: self.header.n_swa_slots as usize,
            full_page_bytes: self.header.page_bytes as usize,
            swa_page_bytes: self.header.swa_page_bytes as usize,
            cs_bytes: self.header.cs_bytes as usize,
            fingerprint: self.header.model_fp,
        };
        blob.check(&eng.kv_format()).map_err(|e| format!("ikv: {e}"))?;
        if let Some(seam) = &self.seam {
            let want_cs = CS_SEQ * 4;
            if seam.swa_pages.len() != self.header.n_swa_pages as usize || seam.cs_seam.len() != want_cs {
                return Err("ikv SWA seam payload length mismatch".into());
            }
        }
        Ok(())
    }

    /// Extract a page-aligned slice `[start_page .. end_page)` (`(tokens, raw_full_pages)`).
    /// Useful for ranged `sed` / `read_file` slices with zero GPU recomputation!
    pub fn slice_pages(&self, start_page: usize, end_page: usize) -> Option<(Vec<u32>, Vec<Vec<u8>>)> {
        let (toks, pages, _) = self.slice_pages_with_seam(start_page, end_page)?;
        Some((toks, pages))
    }

    /// Like `slice_pages`, also preserving the rebased trailing SWA + CS seam whenever the slice
    /// reaches the exact end of the cartridge (`end_page >= n_pages`).
    pub fn slice_pages_with_seam(
        &self,
        start_page: usize,
        end_page: usize,
    ) -> Option<(Vec<u32>, Vec<Vec<u8>>, Option<IkvTailSeam>)> {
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
        let seam = if sp + n_take == np {
            self.seam.as_ref().and_then(|s| {
                let rebased: Vec<(usize, Vec<u8>)> = s
                    .swa_pages
                    .iter()
                    .filter(|&&(lp, _)| lp >= sp)
                    .map(|(lp, raw)| (lp - sp, raw.clone()))
                    .collect();
                if rebased.is_empty() {
                    None
                } else {
                    Some(IkvTailSeam { swa_pages: rebased, cs_seam: s.cs_seam.clone() })
                }
            })
        } else {
            None
        };
        Some((
            self.tokens[t0..t0 + aligned_len].to_vec(),
            self.pages[sp..sp + n_take].to_vec(),
            seam,
        ))
    }

    /// Extract a token-range slice `[start_tok .. end_tok)` snapped inward to whole 32-token pages.
    pub fn slice_tokens_aligned(&self, start_tok: usize, end_tok: usize) -> Option<(Vec<u32>, Vec<Vec<u8>>)> {
        let sp = start_tok.div_ceil(KV_BLK);
        let ep = end_tok.min(self.tokens.len()) / KV_BLK;
        self.slice_pages(sp, ep)
    }

    /// Like `slice_tokens_aligned`, also preserving the trailing SWA + CS seam when the slice hits the end.
    pub fn slice_tokens_aligned_with_seam(
        &self,
        start_tok: usize,
        end_tok: usize,
    ) -> Option<(Vec<u32>, Vec<Vec<u8>>, Option<IkvTailSeam>)> {
        let sp = start_tok.div_ceil(KV_BLK);
        let ep = end_tok.min(self.tokens.len()) / KV_BLK;
        self.slice_pages_with_seam(sp, ep)
    }
}

pub fn engine_fingerprint(eng: &Engine) -> u64 {
    eng.model_fingerprint()
}

fn align_up(n: usize, a: usize) -> usize {
    (n + a - 1) & !(a - 1)
}

/// Exact `(need_swa, need_full)` free page headroom required by `pack_ikv`.
pub fn pack_ikv_page_demand(aligned_n: usize, bos_sink: usize, chunk: usize, include_seam: bool) -> (usize, usize) {
    let n_pages = aligned_n / KV_BLK;
    let total_in = bos_sink.saturating_add(aligned_n);
    let total_src = total_in.div_ceil(KV_BLK);
    let need_full = total_src + if bos_sink > 0 { n_pages } else { 0 };
    let prefill_swa = crate::paged::seq_page_demand(total_in)
        .0
        .max(crate::paged::swa_pages(chunk).min(total_src));
    // Post-prefill SWA tail reloc streams 1 temp SWA page at a time after `paged_finish_prefill_on`
    // has already retired the stream down to `<= SWA_PAGES` live pages.
    let reloc_swa = if include_seam && bos_sink > 0 {
        total_src.min(SWA_PAGES) + 1
    } else {
        0
    };
    (prefill_swa.max(reloc_swa), need_full)
}

/// `pack_ikv` options (defaults: stream `0`, 8-token BOS sink, trailing SWA + CS seam).
#[derive(Clone, Copy, Debug)]
pub struct PackOpts {
    /// Free engine stream to pack on; reset before and after (0 page leaks).
    pub slot: usize,
    /// Throwaway BOS sink tokens prepended and stripped (`0` = position-exact cartridge).
    pub bos_sink: usize,
    /// Store the trailing SWA window + 3-tap conv seam.
    pub include_seam: bool,
}

impl Default for PackOpts {
    fn default() -> Self {
        PackOpts { slot: 0, bos_sink: DEFAULT_BOS_SINK, include_seam: true }
    }
}

impl PackOpts {
    /// Free `(swa, full)` page headroom this pack needs for `aligned_n` content tokens.
    pub fn page_demand(&self, aligned_n: usize, chunk: usize) -> (usize, usize) {
        pack_ikv_page_demand(aligned_n, self.bos_sink, chunk, self.include_seam)
    }
}

/// Compile `text` into a 4 KiB-aligned v2 `.ikv` cartridge on disk.
/// Uses and resets `opts.slot`; every failure leaves the pool clean.
pub fn pack_ikv(
    eng: &Engine,
    tk: &Tokenizer,
    text: &str,
    label: &str,
    opts: PackOpts,
    out_path: &Path,
) -> io::Result<IkvHeader> {
    let PackOpts { slot, bos_sink, include_seam } = opts;
    if !eng.paged_decode() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "pack_ikv requires paged KV"));
    }
    if eng.tier_on() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "pack_ikv cannot combine with --kv-disk",
        ));
    }
    if eng.rope_dim != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("pack_ikv requires a NoPE model (rope.dimension_count == 0), got {}", eng.rope_dim),
        ));
    }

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
    let (need_swa, need_full) = opts.page_demand(aligned_n, eng.chunk);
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
        ses.prefill(&full_input);   // only the KV/CS state matters; the next-token id is not used
    }

    // 1. Read the `n_pages` clean full-attention pages: if `bos_sink > 0`, relocate rows
    //    `[bos_sink .. bos_sink + aligned_n)` into freshly allocated clean pages `[0 .. n_pages)`!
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
        eng.gpu_reloc_paged_rows_ex(1, &src_pids, &dst_pids, 0, 0, &[run], Some((slot, full_input.len())), None);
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

    // 2. Optionally capture the trailing SWA window (`swa_lp0 .. n_pages`, up to 32 pages) +
    //    48-slot 3-tap conv state snapshot so the file can be pasted with zero SWA replay!
    let swa_win = eng.swa_window();
    let swa_lp0 = (aligned_n + 1).saturating_sub(swa_win) / KV_BLK;
    let n_swa_tail = n_pages - swa_lp0;
    let seam: Option<IkvTailSeam> = if include_seam {
        let cs_seam = eng.snapshot_stream_cs(slot);
        let swa_pages: Vec<(usize, Vec<u8>)> = if bos_sink == 0 {
            let captured = {
                let pg = eng.paged.borrow();
                let p = pg.as_ref().unwrap();
                let mut v = Vec::with_capacity(n_swa_tail);
                let mut missing = None;
                for lp in swa_lp0..n_pages {
                    let idx = p.seqs[slot].swa.index_of(lp);
                    if p.seqs[slot].swa.page_of[idx] != lp as i64 {
                        missing = Some(lp);
                        break;
                    }
                    v.push((lp, p.seqs[slot].swa.entries[idx]));
                }
                match missing {
                    Some(lp) => Err(io::Error::new(
                        io::ErrorKind::Other,
                        format!("pack_ikv: SWA tail page {lp} was retired before capture"),
                    )),
                    None => Ok(v),
                }
            };
            let pids: Vec<(usize, u32)> = match captured {
                Ok(v) => v,
                Err(e) => {
                    eng.reset_stream(slot);
                    return Err(e);
                }
            };
            pids.into_iter()
                .map(|(lp, pid)| (lp, eng.read_page_all_slots_raw(0, pid)))
                .collect()
        } else {
            // Stream-relocate 1 output SWA page at a time using a single temp SWA page so `pack-ikv`
            // never needs more SWA pages than normal single-stream prefill (works on tight 1-stream
            // `--kv4` pools and busy live servers!).
            let (src_swa_pt, src_swa_wrap, tmp_pid, keep_lp) = {
                let mut pg = eng.paged.borrow_mut();
                let p = pg.as_mut().unwrap();
                let keep = (p.seqs[slot].n_pos + 1).saturating_sub(swa_win) / KV_BLK;
                let sp = p.seqs[slot].swa.entries.clone();
                let sw = p.seqs[slot].swa.wrap;
                let tp = p.swa.alloc();
                (sp, sw, tp, keep)
            };
            // Copy from `swa_lp0 * KV_BLK` whenever its source page is still live; otherwise
            // start at `(aligned_n + 1).saturating_sub(EXT)` (the exact oldest key any subsequent
            // token can attend to, guaranteed live even when `bos_sink % KV_BLK == KV_BLK - 1`).
            let first_stripped = if (bos_sink + swa_lp0 * KV_BLK) / KV_BLK >= keep_lp {
                swa_lp0 * KV_BLK
            } else {
                (aligned_n + 1).saturating_sub(eng.swa_window()).max(swa_lp0 * KV_BLK)
            };
            let mut pages: Vec<(usize, Vec<u8>)> = Vec::with_capacity(n_swa_tail);
            for i in 0..n_swa_tail {
                let lp = swa_lp0 + i;
                let seg_start = (lp * KV_BLK).max(first_stripped);
                let seg_end = ((lp + 1) * KV_BLK).min(aligned_n);
                let run = RowReloc {
                    old_pos: bos_sink + seg_start,
                    new_pos: seg_start - lp * KV_BLK,
                    len: seg_end - seg_start,
                };
                eng.gpu_reloc_paged_rows_ex(0, &src_swa_pt, &[tmp_pid], src_swa_wrap, 0, &[run], Some((slot, full_input.len())), None);
                pages.push((lp, eng.read_page_all_slots_raw(0, tmp_pid)));
            }
            {
                let mut pg = eng.paged.borrow_mut();
                let p = pg.as_mut().unwrap();
                p.unpin_pid(0, tmp_pid);
            }
            pages
        };
        Some(IkvTailSeam { swa_pages, cs_seam })
    } else {
        None
    };

    eng.reset_stream(slot);

    let (n_swa, n_full) = eng.paged_slot_counts();
    let page_bytes = eng.kind_page_bytes(1);
    let swa_page_bytes = eng.kind_page_bytes(0);
    let tok_bytes = aligned_n * 4;
    let payload_off = IKV_ALIGN + align_up(tok_bytes, IKV_ALIGN);
    let payload_end = payload_off + n_pages * (n_full * page_bytes);
    let (n_swa_pages, n_swa_slots, swa_pb_hdr, cs_bytes, seam_off) = if let Some(ref s) = seam {
        (
            s.swa_pages.len() as u32,
            n_swa as u32,
            swa_page_bytes as u32,
            s.cs_seam.len() as u32,
            align_up(payload_end, IKV_ALIGN) as u64,
        )
    } else {
        (0, 0, 0, 0, 0)
    };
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
        n_swa_pages,
        n_swa_slots,
        swa_page_bytes: swa_pb_hdr,
        cs_bytes,
        seam_off,
        label: label.to_string(),
    };

    write_ikv_file(out_path, &hdr, content_toks, &raw_pages, seam.as_ref())?;
    Ok(hdr)
}

pub fn write_ikv_file(
    path: &Path,
    hdr: &IkvHeader,
    tokens: &[u32],
    pages: &[Vec<u8>],
    seam: Option<&IkvTailSeam>,
) -> io::Result<()> {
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
    if let Some(s) = seam {
        debug_assert_eq!(s.swa_pages.len(), hdr.n_swa_pages as usize);
        debug_assert_eq!(s.cs_seam.len(), hdr.cs_bytes as usize);
        let payload_end = (hdr.payload_off as usize) + hdr.payload_bytes();
        let seam_pad = (hdr.seam_off as usize).checked_sub(payload_end).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "ikv seam_off precedes payload_end")
        })?;
        if seam_pad > 0 {
            f.write_all(&vec![0u8; seam_pad])?;
        }
        for (lp, raw) in &s.swa_pages {
            debug_assert_eq!(raw.len(), hdr.swa_page_stride_bytes());
            f.write_all(&(*lp as u32).to_le_bytes())?;
            f.write_all(raw)?;
        }
        f.write_all(&s.cs_seam)?;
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

    let swa_stride_u64 = if hdr.n_swa_pages > 0 {
        let ss = (hdr.n_swa_slots as u64)
            .checked_mul(hdr.swa_page_bytes as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ikv swa stride overflow"))?;
        let per_page = ss
            .checked_add(4)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ikv swa entry size overflow"))?;
        let swa_total = (hdr.n_swa_pages as u64)
            .checked_mul(per_page)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ikv swa total overflow"))?;
        let seam_total = swa_total
            .checked_add(hdr.cs_bytes as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ikv seam size overflow"))?;
        if hdr.seam_off < payload_end || hdr.seam_off > file_len {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "ikv seam_off out of bounds"));
        }
        let seam_end = hdr
            .seam_off
            .checked_add(seam_total)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ikv seam end overflow"))?;
        if seam_end > file_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("ikv seam exceeds file size ({seam_end} > {file_len})"),
            ));
        }
        ss
    } else {
        0
    };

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

    let seam = if hdr.n_swa_pages > 0 {
        f.seek(SeekFrom::Start(hdr.seam_off))?;
        let swa_stride = swa_stride_u64 as usize;
        let mut swa_pages = Vec::with_capacity(hdr.n_swa_pages as usize);
        let mut lp_buf = [0u8; 4];
        for _ in 0..hdr.n_swa_pages {
            f.read_exact(&mut lp_buf)?;
            let lp = u32::from_le_bytes(lp_buf);
            if lp >= hdr.n_pages {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("ikv swa page logical index {lp} >= n_pages {}", hdr.n_pages),
                ));
            }
            let mut raw = vec![0u8; swa_stride];
            f.read_exact(&mut raw)?;
            swa_pages.push((lp as usize, raw));
        }
        let mut cs_seam = vec![0u8; hdr.cs_bytes as usize];
        f.read_exact(&mut cs_seam)?;
        Some(IkvTailSeam { swa_pages, cs_seam })
    } else {
        None
    };

    Ok(IkvCartridge { header: hdr, tokens, pages, seam })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ikv_v1_compat_and_v2_seam_roundtrip_and_slice() {
        let tokens: Vec<u32> = (0..128).map(|i| 100 + i).collect();
        let stride = 8 * 64;
        let pages: Vec<Vec<u8>> = (0..4).map(|p| vec![(p * 17 + 3) as u8; stride]).collect();
        let payload_off = IKV_ALIGN + align_up(tokens.len() * 4, IKV_ALIGN);

        // 1. v1 backward compatibility (seam = None)
        let hdr_v1 = IkvHeader {
            version: 1,
            mode: IkvMode::Kv4,
            bos_stripped: DEFAULT_BOS_SINK as u32,
            n_tokens: tokens.len() as u32,
            n_pages: 4,
            n_full: 8,
            page_bytes: 64,
            model_fp: 0x1234_5678_9abc_def0,
            token_hash: hash_tokens(&tokens),
            payload_off: payload_off as u64,
            n_swa_pages: 0,
            n_swa_slots: 0,
            swa_page_bytes: 0,
            cs_bytes: 0,
            seam_off: 0,
            label: "src/engine.rs".into(),
        };
        let tmp_v1 = std::env::temp_dir().join("inkling_test_roundtrip_v1.ikv");
        write_ikv_file(&tmp_v1, &hdr_v1, &tokens, &pages, None).unwrap();
        assert_eq!(inspect_ikv(&tmp_v1).unwrap(), hdr_v1);
        let loaded_v1 = load_ikv(&tmp_v1).unwrap();
        assert_eq!(loaded_v1.tokens, tokens);
        assert_eq!(loaded_v1.pages, pages);
        assert!(loaded_v1.seam.is_none());
        let _ = std::fs::remove_file(&tmp_v1);

        // 2. v2 with trailing SWA + CS seam round-trip & slice
        let swa_stride = 40 * 32;
        let swa_pages: Vec<(usize, Vec<u8>)> = (0..4)
            .map(|lp| (lp, vec![(lp * 29 + 7) as u8; swa_stride]))
            .collect();
        let cs_seam = vec![0xA5u8; 256];
        let seam = IkvTailSeam { swa_pages: swa_pages.clone(), cs_seam: cs_seam.clone() };
        let payload_end = payload_off + pages.len() * stride;
        let seam_off = align_up(payload_end, IKV_ALIGN);
        let hdr_v2 = IkvHeader {
            version: IKV_VERSION,
            mode: IkvMode::Kv4,
            bos_stripped: 0,
            n_tokens: tokens.len() as u32,
            n_pages: 4,
            n_full: 8,
            page_bytes: 64,
            model_fp: 0x1234_5678_9abc_def0,
            token_hash: hash_tokens(&tokens),
            payload_off: payload_off as u64,
            n_swa_pages: 4,
            n_swa_slots: 40,
            swa_page_bytes: 32,
            cs_bytes: cs_seam.len() as u32,
            seam_off: seam_off as u64,
            label: "src/kv4.rs".into(),
        };
        let tmp_v2 = std::env::temp_dir().join("inkling_test_roundtrip_v2.ikv");
        write_ikv_file(&tmp_v2, &hdr_v2, &tokens, &pages, Some(&seam)).unwrap();
        assert_eq!(inspect_ikv(&tmp_v2).unwrap(), hdr_v2);
        let loaded_v2 = load_ikv(&tmp_v2).unwrap();
        assert_eq!(loaded_v2.tokens, tokens);
        assert_eq!(loaded_v2.pages, pages);
        assert_eq!(loaded_v2.seam.as_ref(), Some(&seam));

        // Mid-file slice drops seam; tail slice rebases seam!
        let (stoks, spages, sseam) = loaded_v2.slice_pages_with_seam(1, 3).unwrap();
        assert_eq!(stoks, tokens[32..96]);
        assert_eq!(spages, pages[1..3]);
        assert!(sseam.is_none());

        let (ttoks, tpages, tseam) = loaded_v2.slice_pages_with_seam(2, 4).unwrap();
        assert_eq!(ttoks, tokens[64..128]);
        assert_eq!(tpages, pages[2..4]);
        let tseam = tseam.expect("tail slice must keep rebased SWA+CS seam");
        assert_eq!(tseam.swa_pages.len(), 2);
        assert_eq!(tseam.swa_pages[0].0, 0);
        assert_eq!(tseam.swa_pages[1].0, 1);
        assert_eq!(tseam.swa_pages[0].1, swa_pages[2].1);
        assert_eq!(tseam.cs_seam, cs_seam);

        let (atoks, apages) = loaded_v2.slice_tokens_aligned(10, 120).unwrap();
        assert_eq!(atoks, tokens[32..96]);
        assert_eq!(apages.len(), 2);
        let _ = std::fs::remove_file(&tmp_v2);

        // 3. Reject crafted header claiming huge full or seam payload BEFORE allocating
        let bad_hdr = IkvHeader {
            n_tokens: 32,
            n_pages: 1,
            n_full: u32::MAX,
            page_bytes: u32::MAX,
            payload_off: (IKV_ALIGN * 2) as u64,
            n_swa_pages: 0,
            n_swa_slots: 0,
            swa_page_bytes: 0,
            cs_bytes: 0,
            seam_off: 0,
            label: "bad".into(),
            ..hdr_v2.clone()
        };
        let bad_tmp = std::env::temp_dir().join("inkling_test_crafted.ikv");
        std::fs::write(&bad_tmp, bad_hdr.encode()).unwrap();
        assert!(load_ikv(&bad_tmp).is_err());

        let bad_seam_hdr = IkvHeader {
            n_swa_slots: u32::MAX,
            swa_page_bytes: u32::MAX,
            ..hdr_v2
        };
        std::fs::write(&bad_tmp, bad_seam_hdr.encode()).unwrap();
        assert!(load_ikv(&bad_tmp).is_err());
        let _ = std::fs::remove_file(&bad_tmp);
    }
}
