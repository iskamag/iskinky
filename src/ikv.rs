//! Pre-processed `.ikv` v5 (`INKIKV05`) directly-copyable KV cartridges for Inkling 2 Mini:
//! NoPE full-attention pages + optional per-head NoPE Semantic Squads + precomputed 96-byte
//! Platonic E8 descriptors (`PageE8Desc`) + optional trailing SWA window & 3-tap conv seam.
//!
//! Because Inkling 2 Mini has zero RoPE (`rope.dimension_count == 0`) on its 8 global full-attention
//! slots, any file or document can be compiled ONCE into a 4 KiB-aligned `.ikv` v5 cartridge:
//!   - **Page-aligned chat BOS strip (`DEFAULT_BOS_SINK = 32`):** prefills the model's chat opening
//!     before the file, pads it to one page with `Engine::pad_token()`, and drops page 0 directly
//!     (`bos_sink = 0` for pos-0 exact prefix cartridges; unaligned sinks use row reloc).
//!   - **Baked tail padding (`n_content_tokens` -> `n_tokens = ceil_32`):** pads the final partial
//!     1..31 tokens with `Engine::pad_token()` inside the cartridge itself so 100% of the file is
//!     preserved and every mount copies raw pages directly into the KV pool with zero KIVI reloc.
//!   - **Precomputed Platonic E8 descriptors (`IKV_FLAG_HAS_DESC`):** stores the exact 96-byte
//!     `PageE8Desc` per `(page, slot, g)` (`6 KiB/page`), uploaded directly to `SparseState::desc_buf`
//!     on mount so `k_summarize_e8_pages` never needs to run on mounted cartridges.
//!   - **Per-head NoPE Semantic Squads (`--squads` / `IKV_FLAG_SQUADS`):** optionally clusters cold
//!     full-attention pages `[0..n_cold_pages)` independently per `(slot, g)` via cone-centered
//!     cosine `e-means` into homogeneous 32-token semantic pages so short/single-token needles are
//!     not diluted by unrelated chronological filler tokens (100% transparent to FlashAttention,
//!     `PagedKv`, and `SubQ2`).

use crate::engine::{Engine, CS_SEQ, HD, NKV};
use crate::kivi::KvFmt;
use crate::kvcache_disk::hash_tokens;
use crate::paged::{KV_BLK, SWA_PAGES};
use crate::scr::RowReloc;
use crate::session::Session;
use crate::sparse::E8_DESC_BYTES;
use crate::tokenizer::Tokenizer;

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const IKV_MAGIC: &[u8; 8] = b"INKIKV05";
pub const IKV_VERSION: u32 = 5;
pub const IKV_ALIGN: usize = 4096;
/// Default throwaway BOS sink length: the chat opening padded to one 32-token page.
pub const DEFAULT_BOS_SINK: usize = KV_BLK;
/// Chat framing prefilled before a file so the attention sink lands on the model's message openers,
/// not on the file's first real token. Stripped from the stored token vector and pages.
pub const IKV_BOS_OPENING: &str =
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Reference files:\n";

/// Header flag: leading `[0..n_cold_pages)` full-attention pages are packed into per-`(slot, g)`
/// homogeneous 32-token NoPE Semantic Squads.
pub const IKV_FLAG_SQUADS: u32 = 1 << 0;
/// Header flag: cartridge includes precomputed 96-byte `PageE8Desc` records at `desc_off`.
pub const IKV_FLAG_HAS_DESC: u32 = 1 << 1;

/// KV storage encoding stored in an `.ikv` cartridge (explicit discriminants preserve wire layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum IkvMode {
    Fp16 = 0,
    Kv8 = 1,
    Kivi64 = 4,
    Kivi72 = 5,
    Kv8SwaKivi64 = 7,
    Fp16SwaKivi64 = 8,
    Kv8SwaKivi72 = 10,
    Fp16SwaKivi72 = 11,
    Kivi72SwaKivi64 = 12,
    Kivi64SwaKivi72 = 13,
}

impl IkvMode {
    pub fn from_engine(eng: &Engine) -> Self {
        match (eng.full_fmt, eng.swa_fmt) {
            (KvFmt::Kivi64, KvFmt::Kivi64) => IkvMode::Kivi64,
            (KvFmt::Kivi72, KvFmt::Kivi72) => IkvMode::Kivi72,
            (KvFmt::Kv8, KvFmt::Kivi64) => IkvMode::Kv8SwaKivi64,
            (KvFmt::Fp16, KvFmt::Kivi64) => IkvMode::Fp16SwaKivi64,
            (KvFmt::Kv8, KvFmt::Kivi72) => IkvMode::Kv8SwaKivi72,
            (KvFmt::Fp16, KvFmt::Kivi72) => IkvMode::Fp16SwaKivi72,
            (KvFmt::Kivi72, KvFmt::Kivi64) => IkvMode::Kivi72SwaKivi64,
            (KvFmt::Kivi64, KvFmt::Kivi72) => IkvMode::Kivi64SwaKivi72,
            (KvFmt::Kv8, _) => IkvMode::Kv8,
            _ => IkvMode::Fp16,
        }
    }

    pub fn from_u32(v: u32) -> io::Result<Self> {
        match v {
            0 => Ok(IkvMode::Fp16),
            1 => Ok(IkvMode::Kv8),
            4 => Ok(IkvMode::Kivi64),
            5 => Ok(IkvMode::Kivi72),
            7 => Ok(IkvMode::Kv8SwaKivi64),
            8 => Ok(IkvMode::Fp16SwaKivi64),
            10 => Ok(IkvMode::Kv8SwaKivi72),
            11 => Ok(IkvMode::Fp16SwaKivi72),
            12 => Ok(IkvMode::Kivi72SwaKivi64),
            13 => Ok(IkvMode::Kivi64SwaKivi72),
            _ => Err(io::Error::new(io::ErrorKind::InvalidData, format!("unknown or deprecated ikv mode {v}"))),
        }
    }

    pub fn fmts(self) -> (KvFmt, KvFmt) {
        match self {
            IkvMode::Fp16 => (KvFmt::Fp16, KvFmt::Fp16),
            IkvMode::Kv8 => (KvFmt::Kv8, KvFmt::Kv8),
            IkvMode::Kivi64 => (KvFmt::Kivi64, KvFmt::Kivi64),
            IkvMode::Kivi72 => (KvFmt::Kivi72, KvFmt::Kivi72),
            IkvMode::Kv8SwaKivi64 => (KvFmt::Kv8, KvFmt::Kivi64),
            IkvMode::Fp16SwaKivi64 => (KvFmt::Fp16, KvFmt::Kivi64),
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
            IkvMode::Kivi64 => "kivi64",
            IkvMode::Kivi72 => "kivi72",
            IkvMode::Kv8SwaKivi64 => "kv8+swa-kivi64",
            IkvMode::Fp16SwaKivi64 => "fp16+swa-kivi64",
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
    /// Number of throwaway opening tokens stripped before writing (`0` = pos-0 exact). In v5 these
    /// are the chat opening plus `pad_token()` filler, not a run of newlines.
    pub bos_stripped: u32,
    /// Total stored token count (`n_pages * 32`, including any baked tail pad tokens).
    pub n_tokens: u32,
    /// Original unpadded content token count (`<= n_tokens`, `n_tokens - n_content_tokens < 32`).
    pub n_content_tokens: u32,
    pub n_pages: u32,
    pub n_full: u32,
    pub page_bytes: u32,
    /// Bitmask of `IKV_FLAG_*` (`IKV_FLAG_SQUADS`, `IKV_FLAG_HAS_DESC`).
    pub flags: u32,
    /// Leading cold pages `[0..n_cold_pages)` packed as per-`(slot, g)` NoPE Semantic Squads (`0` if chronological).
    pub n_cold_pages: u32,
    pub model_fp: u64,
    pub token_hash: u64,
    pub payload_off: u64,
    /// Trailing SWA + 3-tap conv seam metadata (all 0 in `--no-swa-seam` cartridges).
    pub n_swa_pages: u32,
    pub n_swa_slots: u32,
    pub swa_page_bytes: u32,
    pub cs_bytes: u32,
    pub seam_off: u64,
    /// Precomputed 96-byte `PageE8Desc` section offset & byte length (`0` if absent).
    pub desc_off: u64,
    pub desc_bytes: u64,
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
        buf[36..40].copy_from_slice(&self.flags.to_le_bytes());
        buf[40..48].copy_from_slice(&self.model_fp.to_le_bytes());
        buf[48..56].copy_from_slice(&self.token_hash.to_le_bytes());
        buf[56..64].copy_from_slice(&self.payload_off.to_le_bytes());
        buf[64..68].copy_from_slice(&self.n_swa_pages.to_le_bytes());
        buf[68..72].copy_from_slice(&self.n_swa_slots.to_le_bytes());
        buf[72..76].copy_from_slice(&self.swa_page_bytes.to_le_bytes());
        buf[76..80].copy_from_slice(&self.cs_bytes.to_le_bytes());
        buf[80..88].copy_from_slice(&self.seam_off.to_le_bytes());
        buf[88..92].copy_from_slice(&self.n_content_tokens.to_le_bytes());
        buf[92..96].copy_from_slice(&self.n_cold_pages.to_le_bytes());
        buf[96..104].copy_from_slice(&self.desc_off.to_le_bytes());
        buf[104..112].copy_from_slice(&self.desc_bytes.to_le_bytes());
        let lb = self.label.as_bytes();
        let max_l = IKV_ALIGN - 116;
        let llen = lb.len().min(max_l);
        buf[112..116].copy_from_slice(&(llen as u32).to_le_bytes());
        buf[116..116 + llen].copy_from_slice(&lb[..llen]);
        buf
    }

    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        if buf.len() < IKV_ALIGN || &buf[0..8] != IKV_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not an INKIKV05 cartridge (re-pack with `pack-ikv`)",
            ));
        }
        let rd_u32 = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
        let rd_u64 = |o: usize| u64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
        let version = rd_u32(8);
        if version != IKV_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported ikv version {version} (expected {IKV_VERSION})"),
            ));
        }
        let mode = IkvMode::from_u32(rd_u32(12))?;
        let bos_stripped = rd_u32(16);
        let n_tokens = rd_u32(20);
        let n_pages = rd_u32(24);
        let n_full = rd_u32(28);
        let page_bytes = rd_u32(32);
        let flags = rd_u32(36);
        let model_fp = rd_u64(40);
        let token_hash = rd_u64(48);
        let payload_off = rd_u64(56);
        let n_swa_pages = rd_u32(64);
        let n_swa_slots = rd_u32(68);
        let swa_page_bytes = rd_u32(72);
        let cs_bytes = rd_u32(76);
        let seam_off = rd_u64(80);
        let n_content_tokens = rd_u32(88);
        let n_cold_pages = rd_u32(92);
        let desc_off = rd_u64(96);
        let desc_bytes = rd_u64(104);
        let llen = (rd_u32(112) as usize).min(IKV_ALIGN - 116);
        let label = String::from_utf8_lossy(&buf[116..116 + llen]).to_string();

        if n_tokens == 0 || n_tokens as usize % KV_BLK != 0 || n_pages as usize != n_tokens as usize / KV_BLK {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid ikv token/page count: n_tokens={n_tokens}, n_pages={n_pages}"),
            ));
        }
        if n_content_tokens == 0 || n_content_tokens > n_tokens || (n_tokens - n_content_tokens) as usize >= KV_BLK {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid ikv n_content_tokens={n_content_tokens} for n_tokens={n_tokens}"),
            ));
        }
        if n_full == 0 || page_bytes == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid ikv zero slot/page size"));
        }
        if n_cold_pages > n_pages {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid ikv n_cold_pages={n_cold_pages} > n_pages={n_pages}"),
            ));
        }
        if (flags & IKV_FLAG_SQUADS) == 0 && n_cold_pages != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid ikv non-zero n_cold_pages without IKV_FLAG_SQUADS",
            ));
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
        if (flags & IKV_FLAG_HAS_DESC) != 0 {
            let want_desc = (n_pages as u64)
                .checked_mul(n_full as u64)
                .and_then(|v| v.checked_mul((NKV * E8_DESC_BYTES) as u64))
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ikv desc_bytes overflow"))?;
            if desc_bytes != want_desc || desc_off < payload_off {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid ikv desc section: off={desc_off}, bytes={desc_bytes} (want {want_desc})"),
                ));
            }
        } else if desc_off != 0 || desc_bytes != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid ikv non-zero desc metadata without IKV_FLAG_HAS_DESC",
            ));
        }
        Ok(Self {
            version,
            mode,
            bos_stripped,
            n_tokens,
            n_content_tokens,
            n_pages,
            n_full,
            page_bytes,
            flags,
            n_cold_pages,
            model_fp,
            token_hash,
            payload_off,
            n_swa_pages,
            n_swa_slots,
            swa_page_bytes,
            cs_bytes,
            seam_off,
            desc_off,
            desc_bytes,
            label,
        })
    }

    pub fn has_seam(&self) -> bool {
        self.n_swa_pages > 0
    }

    pub fn has_squads(&self) -> bool {
        (self.flags & IKV_FLAG_SQUADS) != 0 && self.n_cold_pages > 0
    }

    pub fn has_descs(&self) -> bool {
        (self.flags & IKV_FLAG_HAS_DESC) != 0 && self.desc_bytes > 0
    }

    pub fn desc_page_stride_bytes(&self) -> usize {
        self.n_full as usize * NKV * E8_DESC_BYTES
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

/// Optional trailing SWA window + 48-slot 3-tap conv state stored at the end of an `.ikv` cartridge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IkvTailSeam {
    /// Trailing SWA pages `(logical_page_in_cartridge, raw_all_slots_bytes)`.
    pub swa_pages: Vec<(usize, Vec<u8>)>,
    /// 48-slot 3-tap conv state snapshot (`CS_SEQ * 4` bytes) at the exact end of the cartridge.
    pub cs_seam: Vec<u8>,
}

/// Loaded `.ikv` v5 cartridge in host RAM (tokens + raw full-attention pages + precomputed
/// Platonic E8 descriptors + optional trailing SWA/CS seam).
#[derive(Clone)]
pub struct IkvCartridge {
    pub header: IkvHeader,
    /// `n_tokens` token IDs (`0..n_content_tokens` real content + trailing `pad_token()`s).
    pub tokens: Vec<u32>,
    /// `n_pages` entries, each `[n_full * page_bytes]` raw GPU page bytes.
    pub pages: Vec<Vec<u8>>,
    /// Optional precomputed `PageE8Desc` buffers (`n_pages` entries of `n_full * NKV * 96` B).
    pub descs: Option<Vec<Vec<u8>>>,
    /// Optional trailing SWA window + 3-tap conv seam at the end of the cartridge.
    pub seam: Option<IkvTailSeam>,
}

impl IkvCartridge {
    /// Validate that this cartridge matches the loaded `Engine` (layout + model fingerprint),
    /// including SWA & conv-state geometry when a trailing seam is present. The layout predicate is
    /// [`crate::engine::KvFormat::check`], shared with the disk cache and CPU promotion.
    pub fn validate_for_engine(&self, eng: &Engine) -> Result<(), String> {
        let (full_fmt, swa_fmt) = self.header.mode.fmts();
        let kvb = if matches!(full_fmt, KvFmt::Fp16) { 2 } else { 1 };
        let blob = crate::engine::KvFormat {
            kvb,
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
        if let Some(descs) = &self.descs {
            let want_stride = self.header.desc_page_stride_bytes();
            if descs.len() != self.pages.len() || descs.iter().any(|d| d.len() != want_stride) {
                return Err("ikv E8 descriptor payload length mismatch".into());
            }
        }
        Ok(())
    }

    /// Extract a page-aligned slice `[start_page .. end_page)` (`(tokens, raw_full_pages)`).
    /// Useful for ranged `sed` / `read_file` slices with zero GPU recomputation!
    pub fn slice_pages(&self, start_page: usize, end_page: usize) -> Option<(Vec<u32>, Vec<Vec<u8>>)> {
        let (toks, pages, _, _) = self.slice_pages_full(start_page, end_page)?;
        Some((toks, pages))
    }

    /// Like `slice_pages`, also preserving the rebased trailing SWA + CS seam whenever the slice
    /// reaches the exact end of the cartridge (`end_page >= n_pages`).
    pub fn slice_pages_with_seam(
        &self,
        start_page: usize,
        end_page: usize,
    ) -> Option<(Vec<u32>, Vec<Vec<u8>>, Option<IkvTailSeam>)> {
        let (toks, pages, _, seam) = self.slice_pages_full(start_page, end_page)?;
        Some((toks, pages, seam))
    }

    /// Extract a page-aligned slice `[start_page .. end_page)` including sliced precomputed E8
    /// descriptors and rebased trailing SWA+CS seam. Refuses partial mid-squad slices inside
    /// `[0..n_cold_pages)` when `IKV_FLAG_SQUADS` is set.
    #[allow(clippy::type_complexity)]
    pub fn slice_pages_full(
        &self,
        start_page: usize,
        end_page: usize,
    ) -> Option<(Vec<u32>, Vec<Vec<u8>>, Option<Vec<Vec<u8>>>, Option<IkvTailSeam>)> {
        let np = self.pages.len();
        let sp = start_page.min(np);
        let ep = end_page.min(np);
        if sp >= ep {
            return None;
        }
        if self.header.has_squads() {
            let nc = self.header.n_cold_pages as usize;
            let whole_squads = sp == 0 && ep >= nc;
            let after_squads = sp >= nc;
            if !whole_squads && !after_squads {
                return None;
            }
        }
        let t0 = sp * KV_BLK;
        let t1 = (ep * KV_BLK).min(self.tokens.len());
        if t1 <= t0 {
            return None;
        }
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
        let descs = self.descs.as_ref().map(|ds| ds[sp..sp + n_take].to_vec());
        Some((
            self.tokens[t0..t0 + aligned_len].to_vec(),
            self.pages[sp..sp + n_take].to_vec(),
            descs,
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

    /// Like `slice_tokens_aligned_with_seam`, also returning sliced precomputed E8 descriptors.
    #[allow(clippy::type_complexity)]
    pub fn slice_tokens_aligned_full(
        &self,
        start_tok: usize,
        end_tok: usize,
    ) -> Option<(Vec<u32>, Vec<Vec<u8>>, Option<Vec<Vec<u8>>>, Option<IkvTailSeam>)> {
        let sp = start_tok.div_ceil(KV_BLK);
        let ep = end_tok.min(self.tokens.len()) / KV_BLK;
        self.slice_pages_full(sp, ep)
    }
}

pub fn engine_fingerprint(eng: &Engine) -> u64 {
    eng.model_fingerprint()
}

fn align_up(n: usize, a: usize) -> usize {
    (n + a - 1) & !(a - 1)
}

/// Actual throwaway BOS length for a v5 pack: `0` stays pos-0 exact; otherwise the whole chat
/// opening is kept even when the caller asked for fewer tokens.
pub fn bos_sink_len(requested: usize, opening_len: usize) -> usize {
    if requested == 0 { 0 } else { requested.max(opening_len) }
}

/// Throwaway BOS token vector: the chat opening followed by `pad_token()` filler.
fn build_bos_prefix(opening: &[u32], bos_sink: usize, pad_tok: u32) -> Vec<u32> {
    if bos_sink == 0 {
        return Vec::new();
    }
    let mut p = Vec::with_capacity(bos_sink);
    p.extend_from_slice(opening);
    p.resize(bos_sink, pad_tok);
    p
}

/// Exact `(need_swa, need_full)` free page headroom required by `pack_ikv`.
pub fn pack_ikv_page_demand(aligned_n: usize, bos_sink: usize, chunk: usize, include_seam: bool) -> (usize, usize) {
    let n_pages = aligned_n / KV_BLK;
    let total_in = bos_sink.saturating_add(aligned_n);
    let total_src = total_in.div_ceil(KV_BLK);
    let aligned_bos = bos_sink % KV_BLK == 0;
    let need_full = total_src + if !aligned_bos { n_pages } else { 0 };
    let prefill_swa = crate::paged::seq_page_demand(total_in)
        .0
        .max(crate::paged::swa_pages(chunk).min(total_src));
    // Post-prefill SWA tail reloc is only needed when `bos_sink` is not a multiple of `KV_BLK`.
    let reloc_swa = if include_seam && !aligned_bos {
        total_src.min(SWA_PAGES) + 1
    } else {
        0
    };
    (prefill_swa.max(reloc_swa), need_full)
}

/// `pack_ikv` options (defaults: stream `0`, page-aligned chat BOS sink, trailing SWA + CS seam, chronological).
#[derive(Clone, Copy, Debug)]
pub struct PackOpts {
    /// Free engine stream to pack on; reset before and after (0 page leaks).
    pub slot: usize,
    /// Throwaway BOS length: chat opening padded with `pad_token()` (`32` = zero-reloc page strip; `0` = pos-0 exact).
    pub bos_sink: usize,
    /// Store the trailing SWA window + 3-tap conv seam.
    pub include_seam: bool,
    /// Pack cold full-attention pages `[0..n_cold)` into per-`(slot, g)` NoPE Semantic Squads.
    pub squads: bool,
}

impl Default for PackOpts {
    fn default() -> Self {
        PackOpts { slot: 0, bos_sink: DEFAULT_BOS_SINK, include_seam: true, squads: false }
    }
}

impl PackOpts {
    /// Free `(swa, full)` page headroom this pack needs for `aligned_n` padded tokens.
    pub fn page_demand(&self, opening_len: usize, aligned_n: usize, chunk: usize) -> (usize, usize) {
        pack_ikv_page_demand(aligned_n, bos_sink_len(self.bos_sink, opening_len), chunk, self.include_seam)
    }
}

/// Repack cold full-attention pages `[0..n_cold)` independently per `(slot, g)` into homogeneous
/// 32-token NoPE Semantic Squads using cone-centered cosine `e-means`.
///
/// Preserves the exact multiset of `(K_t, V_t)` pairs per `(slot, g)` across `[0..n_cold)` (100%
/// invariant for NoPE full attention with flat `rel_bias` at distance `>= 1024`), while eliminating
/// chronological page dilution of short/single-token needles!
pub fn repack_cold_pages_squads(raw_pages: &mut [Vec<u8>], n_full: usize, full_fmt: KvFmt) {
    let n_cold = raw_pages.len();
    if n_cold < 4 || n_full == 0 {
        return;
    }
    let pb = full_fmt.page_bytes();
    let n_toks = n_cold * KV_BLK;
    let k_loc = (n_cold / 3).clamp(2, 256);
    let k_is_4b = full_fmt.k_is_4b(false);
    let v_is_4b = full_fmt.v_is_4b(false);
    let head_bytes = full_fmt.head_bytes();
    let k_half_bytes = if k_is_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES };
    let v_half_bytes = if v_is_4b { crate::kivi::KIVI4_HALF_BYTES } else { crate::kivi::KIVI3_HALF_BYTES };
    let v_sub_off = crate::kivi::half_sub_off(1, k_is_4b);
    let kvb = match full_fmt {
        KvFmt::Fp16 => 2usize,
        KvFmt::Kv8 => 1usize,
        _ => 0usize,
    };

    // Process 1 full-attention slot at a time with `NKV = 8` heads clustered in parallel.
    for slot in 0..n_full {
        let slot_off = slot * pb;
        let pages_ro: &[Vec<u8>] = raw_pages;
        let mut head_outs: Vec<Vec<Vec<u8>>> = vec![Vec::new(); NKV];

        std::thread::scope(|sc| {
            for (g, dst_head) in head_outs.iter_mut().enumerate() {
                sc.spawn(move || {
                    // 1. Unpack K (for clustering) and V (for KIVI) or raw bytes (for Fp16/Kv8).
                    let mut k_vecs = vec![[0.0f32; HD]; n_toks];
                    let mut v_vecs: Vec<[f32; HD]> = if full_fmt.is_kivi() {
                        vec![[0.0f32; HD]; n_toks]
                    } else {
                        Vec::new()
                    };
                    for p in 0..n_cold {
                        let slot_raw = &pages_ro[p][slot_off..slot_off + pb];
                        let base_t = p * KV_BLK;
                        match full_fmt {
                            KvFmt::Kivi64 | KvFmt::Kivi72 => {
                                let h_off = g * head_bytes;
                                let k_blk = crate::kivi::unpack_half_block(
                                    &slot_raw[h_off..h_off + k_half_bytes],
                                    k_is_4b,
                                );
                                let v_blk = crate::kivi::unpack_half_block(
                                    &slot_raw[h_off + v_sub_off..h_off + v_sub_off + v_half_bytes],
                                    v_is_4b,
                                );
                                k_vecs[base_t..base_t + KV_BLK].copy_from_slice(&k_blk);
                                v_vecs[base_t..base_t + KV_BLK].copy_from_slice(&v_blk);
                            }
                            KvFmt::Fp16 | KvFmt::Kv8 => {
                                let g_off = g * KV_BLK * HD * kvb;
                                for t in 0..KV_BLK {
                                    let r0 = g_off + t * HD * kvb;
                                    crate::kvrec::row_to_f32(&slot_raw[r0..r0 + HD * kvb], kvb, &mut k_vecs[base_t + t]);
                                }
                            }
                        }
                    }

                    // 2. Cone-center & L2-normalize K vectors.
                    let mut mu = [0.0f32; HD];
                    let inv_n = 1.0f32 / n_toks as f32;
                    for kv in &k_vecs {
                        for d in 0..HD {
                            mu[d] += kv[d];
                        }
                    }
                    for d in 0..HD {
                        mu[d] *= inv_n;
                    }
                    let mut u_vecs = vec![[0.0f32; HD]; n_toks];
                    for t in 0..n_toks {
                        let mut n2 = 0.0f32;
                        for d in 0..HD {
                            let c = k_vecs[t][d] - mu[d];
                            u_vecs[t][d] = c;
                            n2 += c * c;
                        }
                        let inv = 1.0f32 / (n2.sqrt() + 1e-8f32);
                        for d in 0..HD {
                            u_vecs[t][d] *= inv;
                        }
                    }

                    // 3. Deterministic strided cone-centered cosine `e-means` (3 fitting passes + full assign).
                    let mut centroids = vec![[0.0f32; HD]; k_loc];
                    for c in 0..k_loc {
                        let idx = (c * n_toks) / k_loc;
                        centroids[c] = u_vecs[idx];
                    }
                    let fit_stride = (n_toks / 4096).max(1);
                    let mut sums = vec![[0.0f32; HD]; k_loc];
                    let mut counts = vec![0u32; k_loc];
                    for _iter in 0..3 {
                        for s in &mut sums {
                            s.fill(0.0);
                        }
                        counts.fill(0);
                        let mut worst_sim = f32::INFINITY;
                        let mut worst_t = 0usize;
                        let mut t = 0usize;
                        while t < n_toks {
                            let u = &u_vecs[t];
                            let mut best_c = 0usize;
                            let mut best_d = f32::NEG_INFINITY;
                            for c in 0..k_loc {
                                let cent = &centroids[c];
                                let mut dot = 0.0f32;
                                for d in 0..HD {
                                    dot += u[d] * cent[d];
                                }
                                if dot > best_d {
                                    best_d = dot;
                                    best_c = c;
                                }
                            }
                            if best_d < worst_sim {
                                worst_sim = best_d;
                                worst_t = t;
                            }
                            counts[best_c] += 1;
                            let sm = &mut sums[best_c];
                            for d in 0..HD {
                                sm[d] += u[d];
                            }
                            t += fit_stride;
                        }
                        let mut revive_cursor = worst_t;
                        for c in 0..k_loc {
                            if counts[c] == 0 {
                                centroids[c] = u_vecs[revive_cursor % n_toks];
                                revive_cursor = revive_cursor.wrapping_add(137);
                            } else {
                                let mut n2 = 0.0f32;
                                for d in 0..HD {
                                    n2 += sums[c][d] * sums[c][d];
                                }
                                let inv = 1.0f32 / (n2.sqrt() + 1e-8f32);
                                for d in 0..HD {
                                    centroids[c][d] = sums[c][d] * inv;
                                }
                            }
                        }
                    }

                    // 4. Full assignment pass over all `n_toks` + stable sort by bucket (preserves
                    //    chronological adjacency for multi-token needles landing in the same bucket!).
                    let mut assign = vec![0u16; n_toks];
                    for t in 0..n_toks {
                        let u = &u_vecs[t];
                        let mut best_c = 0usize;
                        let mut best_d = f32::NEG_INFINITY;
                        for c in 0..k_loc {
                            let cent = &centroids[c];
                            let mut dot = 0.0f32;
                            for d in 0..HD {
                                dot += u[d] * cent[d];
                            }
                            if dot > best_d {
                                best_d = dot;
                                best_c = c;
                            }
                        }
                        assign[t] = best_c as u16;
                    }
                    let mut order: Vec<usize> = (0..n_toks).collect();
                    order.sort_by_key(|&t| assign[t]);

                    // 5. Repack reordered tokens into `n_cold` homogeneous 32-token squad tiles.
                    let mut out_pages = Vec::with_capacity(n_cold);
                    match full_fmt {
                        KvFmt::Kivi64 | KvFmt::Kivi72 => {
                            let mut k_blk = [[0.0f32; HD]; KV_BLK];
                            let mut v_blk = [[0.0f32; HD]; KV_BLK];
                            for p in 0..n_cold {
                                for r in 0..KV_BLK {
                                    let src_t = order[p * KV_BLK + r];
                                    k_blk[r] = k_vecs[src_t];
                                    v_blk[r] = v_vecs[src_t];
                                }
                                let mut hb = vec![0u8; head_bytes];
                                crate::kivi::pack_half_block(&k_blk, k_is_4b, &mut hb[..k_half_bytes]);
                                crate::kivi::pack_half_block(
                                    &v_blk,
                                    v_is_4b,
                                    &mut hb[v_sub_off..v_sub_off + v_half_bytes],
                                );
                                out_pages.push(hb);
                            }
                        }
                        KvFmt::Fp16 | KvFmt::Kv8 => {
                            let row_bytes = HD * kvb;
                            let k_grp_off = g * KV_BLK * row_bytes;
                            let v_grp_off = (NKV + g) * KV_BLK * row_bytes;
                            for p in 0..n_cold {
                                // Store concatenated `[K_32_rows | V_32_rows]` for this `(slot, g)`.
                                let mut kv_tile = vec![0u8; 2 * KV_BLK * row_bytes];
                                for r in 0..KV_BLK {
                                    let src_t = order[p * KV_BLK + r];
                                    let sp = src_t / KV_BLK;
                                    let sr = src_t % KV_BLK;
                                    let src_slot = &pages_ro[sp][slot_off..slot_off + pb];
                                    let sk = k_grp_off + sr * row_bytes;
                                    let sv = v_grp_off + sr * row_bytes;
                                    kv_tile[r * row_bytes..(r + 1) * row_bytes]
                                        .copy_from_slice(&src_slot[sk..sk + row_bytes]);
                                    kv_tile[(KV_BLK + r) * row_bytes..(KV_BLK + r + 1) * row_bytes]
                                        .copy_from_slice(&src_slot[sv..sv + row_bytes]);
                                }
                                out_pages.push(kv_tile);
                            }
                        }
                    }
                    *dst_head = out_pages;
                });
            }
        });

        // Scatter repacked `(slot, g)` tiles back into `raw_pages[0..n_cold]`.
        match full_fmt {
            KvFmt::Kivi64 | KvFmt::Kivi72 => {
                for p in 0..n_cold {
                    let slot_dst = &mut raw_pages[p][slot_off..slot_off + pb];
                    for g in 0..NKV {
                        let h_off = g * head_bytes;
                        slot_dst[h_off..h_off + head_bytes].copy_from_slice(&head_outs[g][p]);
                    }
                }
            }
            KvFmt::Fp16 | KvFmt::Kv8 => {
                let grp_bytes = KV_BLK * HD * kvb;
                for p in 0..n_cold {
                    let slot_dst = &mut raw_pages[p][slot_off..slot_off + pb];
                    for g in 0..NKV {
                        let tile = &head_outs[g][p];
                        let k_off = g * grp_bytes;
                        let v_off = (NKV + g) * grp_bytes;
                        slot_dst[k_off..k_off + grp_bytes].copy_from_slice(&tile[..grp_bytes]);
                        slot_dst[v_off..v_off + grp_bytes].copy_from_slice(&tile[grp_bytes..]);
                    }
                }
            }
        }
    }
}

/// Compile `text` into a 4 KiB-aligned directly-copyable v5 `.ikv` cartridge on disk.
/// Uses and resets `opts.slot`; every failure leaves the pool clean.
pub fn pack_ikv(
    eng: &Engine,
    tk: &Tokenizer,
    text: &str,
    label: &str,
    opts: PackOpts,
    out_path: &Path,
) -> io::Result<IkvHeader> {
    let PackOpts { slot, bos_sink, include_seam, squads } = opts;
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

    let raw_content = tk.encode(text, false);
    if raw_content.len() < KV_BLK {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("content too short for .ikv ({} tokens < {KV_BLK})", raw_content.len()),
        ));
    }
    let n_content_tokens = raw_content.len();
    let padded_n = n_content_tokens.div_ceil(KV_BLK) * KV_BLK;
    let n_pages = padded_n / KV_BLK;
    let pad_tok = eng.pad_token();
    let mut padded_toks = Vec::with_capacity(padded_n);
    padded_toks.extend_from_slice(&raw_content);
    padded_toks.resize(padded_n, pad_tok);

    let opening = tk.encode(IKV_BOS_OPENING, true);
    let bos_sink = bos_sink_len(bos_sink, opening.len());
    let bos_prefix = build_bos_prefix(&opening, bos_sink, pad_tok);

    // Validate total length BEFORE allocating `full_input` (prevents OOM/overflow on untrusted `bos_sink`).
    let total_in = bos_sink.saturating_add(padded_n);
    if total_in.saturating_add(2) >= eng.max_ctx {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("content ({padded_n} + {bos_sink} tok) exceeds engine max_ctx {}", eng.max_ctx),
        ));
    }

    // Check free page headroom before touching the pool so live servers never panic under load.
    let (need_swa, need_full) = pack_ikv_page_demand(padded_n, bos_sink, eng.chunk, include_seam);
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

    // Prefill the chat opening + `pad_token()` filler so the attention sink lands on framing tokens.
    // When `bos_sink % KV_BLK == 0` (default 32), stripping is a zero-reloc direct page read.
    let mut full_input = Vec::with_capacity(total_in);
    full_input.extend_from_slice(&bos_prefix);
    full_input.extend_from_slice(&padded_toks);

    eng.reset_stream(slot);
    {
        let mut ses = Session::with_stream(eng, tk, slot);
        ses.prefill_kv_only(&full_input); // only the KV/CS state matters
    }

    let aligned_bos = bos_sink % KV_BLK == 0;
    let bos_pages = bos_sink / KV_BLK;

    // 1. Read the `n_pages` clean full-attention pages: zero-reloc direct read when `bos_sink` is
    //    page-aligned (0 or default 32), or row-relocate when unaligned (e.g. explicit `bos_sink=8`).
    let (mut raw_pages, page_pids): (Vec<Vec<u8>>, Vec<u32>) = if aligned_bos {
        let pids: Vec<u32> = {
            let pg = eng.paged.borrow();
            let p = pg.as_ref().unwrap();
            (0..n_pages).map(|lp| p.seqs[slot].full.entry(bos_pages + lp)).collect()
        };
        (pids.iter().map(|&pid| eng.read_page_all_slots_raw(1, pid)).collect(), pids)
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
        let run = RowReloc { old_pos: bos_sink, new_pos: 0, len: padded_n };
        eng.gpu_reloc_paged_rows_ex(1, &src_pids, &dst_pids, 0, 0, &[run], Some((slot, full_input.len())), None);
        let pages: Vec<Vec<u8>> = dst_pids.iter().map(|&pid| eng.read_page_all_slots_raw(1, pid)).collect();
        {
            let mut pg = eng.paged.borrow_mut();
            let p = pg.as_mut().unwrap();
            for &pid in &dst_pids {
                p.unpin_pid(1, pid);
            }
        }
        (pages, dst_pids)
    };

    // 2. Optionally capture the trailing SWA window (`swa_lp0 .. n_pages`, up to 32 pages) +
    //    48-slot 3-tap conv state snapshot so the file can be pasted with zero SWA replay!
    let swa_win = eng.swa_window();
    let swa_lp0 = (padded_n + 1).saturating_sub(swa_win) / KV_BLK;
    let n_swa_tail = n_pages - swa_lp0;
    let seam: Option<IkvTailSeam> = if include_seam {
        let cs_seam = eng.snapshot_stream_cs(slot);
        let swa_pages: Vec<(usize, Vec<u8>)> = if aligned_bos {
            let captured = {
                let pg = eng.paged.borrow();
                let p = pg.as_ref().unwrap();
                let mut v = Vec::with_capacity(n_swa_tail);
                let mut missing = None;
                for lp in swa_lp0..n_pages {
                    let src_lp = bos_pages + lp;
                    let idx = p.seqs[slot].swa.index_of(src_lp);
                    if p.seqs[slot].swa.page_of[idx] != src_lp as i64 {
                        missing = Some(src_lp);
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
            // Stream-relocate 1 output SWA page at a time using a single temp SWA page so unaligned
            // `bos_sink` never needs extra SWA headroom.
            let (src_swa_pt, src_swa_wrap, tmp_pid, keep_lp) = {
                let mut pg = eng.paged.borrow_mut();
                let p = pg.as_mut().unwrap();
                let keep = (p.seqs[slot].n_pos + 1).saturating_sub(swa_win) / KV_BLK;
                let sp = p.seqs[slot].swa.entries.clone();
                let sw = p.seqs[slot].swa.wrap;
                let tp = p.swa.alloc();
                (sp, sw, tp, keep)
            };
            let first_stripped = if (bos_sink + swa_lp0 * KV_BLK) / KV_BLK >= keep_lp {
                swa_lp0 * KV_BLK
            } else {
                (padded_n + 1).saturating_sub(eng.swa_window()).max(swa_lp0 * KV_BLK)
            };
            let mut pages: Vec<(usize, Vec<u8>)> = Vec::with_capacity(n_swa_tail);
            for i in 0..n_swa_tail {
                let lp = swa_lp0 + i;
                let seg_start = (lp * KV_BLK).max(first_stripped);
                let seg_end = ((lp + 1) * KV_BLK).min(padded_n);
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

    let (n_swa, n_full) = eng.paged_slot_counts();
    let full_fmt = eng.full_fmt;

    // 3. Optionally pack cold full-attention pages `[0..n_cold)` into per-`(slot, g)` NoPE Semantic Squads.
    //    Always leave up to `SWA_PAGES` (32) trailing pages chronological even for `--no-swa-seam`
    //    cartridges so a file placed at the very end of a prompt still reuses its entire cold prefix!
    let n_cold = if squads {
        let nc = n_pages.saturating_sub(SWA_PAGES);
        if nc >= 4 {
            repack_cold_pages_squads(&mut raw_pages[..nc], n_full, full_fmt);
            nc
        } else {
            0
        }
    } else {
        0
    };

    let page_bytes = eng.kind_page_bytes(1);
    let swa_page_bytes = eng.kind_page_bytes(0);
    let tok_bytes = padded_n * 4;
    let payload_off = IKV_ALIGN + align_up(tok_bytes, IKV_ALIGN);
    let payload_end = payload_off + n_pages * (n_full * page_bytes);
    let (n_swa_pages, n_swa_slots, swa_pb_hdr, cs_bytes, seam_off, after_seam) = if let Some(ref s) = seam {
        let so = align_up(payload_end, IKV_ALIGN);
        let seam_len = s.swa_pages.len() * (4 + n_swa * swa_page_bytes) + s.cs_seam.len();
        (
            s.swa_pages.len() as u32,
            n_swa as u32,
            swa_page_bytes as u32,
            s.cs_seam.len() as u32,
            so as u64,
            so + seam_len,
        )
    } else {
        (0, 0, 0, 0, 0, payload_end)
    };
    // Bake the GPU summarizer's own 96-byte `PageE8Desc` records for the final page bytes (after
    // squad repacking) so mounting copies them straight into VRAM: exact by construction, no
    // host-side re-encoding that could drift from `k_summarize_e8_pages`. Relocated (unaligned
    // BOS) and repacked squad pages have no descriptor yet; the aligned chronological pages were
    // summarized by the prefill itself.
    let descs: Option<Vec<Vec<u8>>> = if eng.sparse_on() {
        if n_cold > 0 || !aligned_bos {
            for (&pid, raw) in page_pids[..n_cold].iter().zip(&raw_pages[..n_cold]) {
                eng.write_page_all_slots_raw(1, pid, raw);
            }
            eng.summarize_pages_gpu(&page_pids);
        }
        let d = eng.read_page_e8_descs(&page_pids);
        (d.len() == page_pids.len()).then_some(d)
    } else {
        None
    };
    eng.reset_stream(slot);
    // No descriptor section (sparse off) => no offset either: a non-zero `desc_off` without
    // `IKV_FLAG_HAS_DESC` is rejected by `IkvHeader::decode`/`inspect_ikv`.
    let desc_off = if descs.is_some() { align_up(after_seam, IKV_ALIGN) as u64 } else { 0 };
    let desc_bytes = descs.as_ref().map_or(0, |_| (n_pages * n_full * NKV * E8_DESC_BYTES) as u64);
    let flags = if descs.is_some() { IKV_FLAG_HAS_DESC } else { 0 } | if n_cold > 0 { IKV_FLAG_SQUADS } else { 0 };

    let hdr = IkvHeader {
        version: IKV_VERSION,
        mode: IkvMode::from_engine(eng),
        bos_stripped: bos_sink as u32,
        n_tokens: padded_n as u32,
        n_content_tokens: n_content_tokens as u32,
        n_pages: n_pages as u32,
        n_full: n_full as u32,
        page_bytes: page_bytes as u32,
        flags,
        n_cold_pages: n_cold as u32,
        model_fp: engine_fingerprint(eng),
        token_hash: hash_tokens(&padded_toks),
        payload_off: payload_off as u64,
        n_swa_pages,
        n_swa_slots,
        swa_page_bytes: swa_pb_hdr,
        cs_bytes,
        seam_off,
        desc_off,
        desc_bytes,
        label: label.to_string(),
    };

    write_ikv_file(out_path, &hdr, &padded_toks, &raw_pages, seam.as_ref(), descs.as_deref())?;
    Ok(hdr)
}

pub fn write_ikv_file(
    path: &Path,
    hdr: &IkvHeader,
    tokens: &[u32],
    pages: &[Vec<u8>],
    seam: Option<&IkvTailSeam>,
    descs: Option<&[Vec<u8>]>,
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
    let mut cursor = (hdr.payload_off as usize) + hdr.payload_bytes();
    if let Some(s) = seam {
        debug_assert_eq!(s.swa_pages.len(), hdr.n_swa_pages as usize);
        debug_assert_eq!(s.cs_seam.len(), hdr.cs_bytes as usize);
        let seam_pad = (hdr.seam_off as usize).checked_sub(cursor).ok_or_else(|| {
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
        cursor = (hdr.seam_off as usize) + hdr.seam_bytes();
    }
    if let Some(ds) = descs {
        debug_assert_eq!(ds.len(), hdr.n_pages as usize);
        let desc_pad = (hdr.desc_off as usize).checked_sub(cursor).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "ikv desc_off precedes previous section end")
        })?;
        if desc_pad > 0 {
            f.write_all(&vec![0u8; desc_pad])?;
        }
        for d in ds {
            debug_assert_eq!(d.len(), hdr.desc_page_stride_bytes());
            f.write_all(d)?;
        }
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

    let mut min_next_off = payload_end;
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
        min_next_off = seam_end;
        ss
    } else {
        0
    };

    if hdr.has_descs() {
        if hdr.desc_off < min_next_off || hdr.desc_off > file_len {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "ikv desc_off out of bounds"));
        }
        let desc_end = hdr
            .desc_off
            .checked_add(hdr.desc_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ikv desc end overflow"))?;
        if desc_end > file_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("ikv desc exceeds file size ({desc_end} > {file_len})"),
            ));
        }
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

    let descs = if hdr.has_descs() {
        f.seek(SeekFrom::Start(hdr.desc_off))?;
        let dstride = hdr.desc_page_stride_bytes();
        let mut ds = Vec::with_capacity(hdr.n_pages as usize);
        for _ in 0..hdr.n_pages {
            let mut d = vec![0u8; dstride];
            f.read_exact(&mut d)?;
            ds.push(d);
        }
        Some(ds)
    } else {
        None
    };

    Ok(IkvCartridge { header: hdr, tokens, pages, descs, seam })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ikv_v5_roundtrip_desc_seam_slice_and_squads() {
        let tokens: Vec<u32> = (0..128).map(|i| 100 + i).collect();
        let stride = 8 * 64;
        let pages: Vec<Vec<u8>> = (0..4).map(|p| vec![(p * 17 + 3) as u8; stride]).collect();
        let dstride = 8 * NKV * E8_DESC_BYTES;
        let descs: Vec<Vec<u8>> = (0..4).map(|p| vec![(p * 11 + 5) as u8; dstride]).collect();
        let payload_off = IKV_ALIGN + align_up(tokens.len() * 4, IKV_ALIGN);

        // 1. v5 with baked tail pad (`n_content_tokens=115`), SWA+CS seam, and precomputed E8 descs
        let swa_stride = 40 * 32;
        let swa_pages: Vec<(usize, Vec<u8>)> = (0..4)
            .map(|lp| (lp, vec![(lp * 29 + 7) as u8; swa_stride]))
            .collect();
        let cs_seam = vec![0xA5u8; 256];
        let seam = IkvTailSeam { swa_pages: swa_pages.clone(), cs_seam: cs_seam.clone() };
        let payload_end = payload_off + pages.len() * stride;
        let seam_off = align_up(payload_end, IKV_ALIGN);
        let seam_bytes = swa_pages.len() * (4 + swa_stride) + cs_seam.len();
        let desc_off = align_up(seam_off + seam_bytes, IKV_ALIGN);
        let hdr = IkvHeader {
            version: IKV_VERSION,
            mode: IkvMode::Kivi72,
            bos_stripped: DEFAULT_BOS_SINK as u32,
            n_tokens: tokens.len() as u32,
            n_content_tokens: 115,
            n_pages: 4,
            n_full: 8,
            page_bytes: 64,
            flags: IKV_FLAG_HAS_DESC,
            n_cold_pages: 0,
            model_fp: 0x1234_5678_9abc_def0,
            token_hash: hash_tokens(&tokens),
            payload_off: payload_off as u64,
            n_swa_pages: 4,
            n_swa_slots: 40,
            swa_page_bytes: 32,
            cs_bytes: cs_seam.len() as u32,
            seam_off: seam_off as u64,
            desc_off: desc_off as u64,
            desc_bytes: (4 * dstride) as u64,
            label: "src/kivi.rs".into(),
        };
        let tmp = std::env::temp_dir().join("inkling_test_roundtrip_v5.ikv");
        write_ikv_file(&tmp, &hdr, &tokens, &pages, Some(&seam), Some(&descs)).unwrap();
        assert_eq!(inspect_ikv(&tmp).unwrap(), hdr);
        let loaded = load_ikv(&tmp).unwrap();
        assert_eq!(loaded.tokens, tokens);
        assert_eq!(loaded.pages, pages);
        assert_eq!(loaded.descs.as_ref(), Some(&descs));
        assert_eq!(loaded.seam.as_ref(), Some(&seam));

        // Mid-file slice drops seam & slices descs; tail slice rebases seam!
        let (stoks, spages, sdescs, sseam) = loaded.slice_pages_full(1, 3).unwrap();
        assert_eq!(stoks, tokens[32..96]);
        assert_eq!(spages, pages[1..3]);
        assert_eq!(sdescs.as_deref(), Some(&descs[1..3]));
        assert!(sseam.is_none());

        let (ttoks, tpages, tdescs, tseam) = loaded.slice_pages_full(2, 4).unwrap();
        assert_eq!(ttoks, tokens[64..128]);
        assert_eq!(tpages, pages[2..4]);
        assert_eq!(tdescs.as_deref(), Some(&descs[2..4]));
        let tseam = tseam.expect("tail slice must keep rebased SWA+CS seam");
        assert_eq!(tseam.swa_pages.len(), 2);
        assert_eq!(tseam.swa_pages[0].0, 0);
        assert_eq!(tseam.swa_pages[1].0, 1);
        assert_eq!(tseam.swa_pages[0].1, swa_pages[2].1);
        assert_eq!(tseam.cs_seam, cs_seam);

        let (atoks, apages) = loaded.slice_tokens_aligned(10, 120).unwrap();
        assert_eq!(atoks, tokens[32..96]);
        assert_eq!(apages.len(), 2);
        let _ = std::fs::remove_file(&tmp);

        // 2. Squads flag rejects partial mid-squad slice while allowing whole-squad slice
        let mut sq_cart = loaded.clone();
        sq_cart.header.flags |= IKV_FLAG_SQUADS;
        sq_cart.header.n_cold_pages = 4;
        assert!(sq_cart.slice_pages_full(1, 3).is_none(), "partial mid-squad slice must be rejected");
        assert!(sq_cart.slice_pages_full(0, 4).is_some(), "full-squad slice must be accepted");

        // 3. Reject legacy v4 magic & crafted headers BEFORE allocating
        let bad_tmp = std::env::temp_dir().join("inkling_test_crafted_v5.ikv");
        let mut old_magic = hdr.encode();
        old_magic[0..8].copy_from_slice(b"INKIKV04");
        std::fs::write(&bad_tmp, old_magic).unwrap();
        assert!(load_ikv(&bad_tmp).is_err());

        let bad_hdr = IkvHeader {
            n_tokens: 32,
            n_content_tokens: 32,
            n_pages: 1,
            n_full: u32::MAX,
            page_bytes: u32::MAX,
            flags: 0,
            n_cold_pages: 0,
            payload_off: (IKV_ALIGN * 2) as u64,
            n_swa_pages: 0,
            n_swa_slots: 0,
            swa_page_bytes: 0,
            cs_bytes: 0,
            seam_off: 0,
            desc_off: 0,
            desc_bytes: 0,
            label: "bad".into(),
            ..hdr.clone()
        };
        std::fs::write(&bad_tmp, bad_hdr.encode()).unwrap();
        assert!(load_ikv(&bad_tmp).is_err());
        let _ = std::fs::remove_file(&bad_tmp);
    }

    #[test]
    fn repack_cold_pages_squads_separates_semantic_clusters_losslessly() {
        // Construct 6 pages (192 tokens) in Kivi72 with 2 well-separated semantic topics interleaved
        // evenly across every chronological page, and verify Squads clusters them cleanly!
        let n_full = 1usize;
        let n_cold = 6usize;
        let fmt = KvFmt::Kivi72;
        let pb = fmt.page_bytes();
        let hb = fmt.head_bytes();
        let k_bytes = crate::kivi::KIVI4_HALF_BYTES;
        let mut raw_pages: Vec<Vec<u8>> = vec![vec![0u8; n_full * pb]; n_cold];
        let mut k_a = [0.0f32; HD];
        let mut k_b = [0.0f32; HD];
        for d in 0..HD {
            k_a[d] = if d < 64 { 2.0 } else { -2.0 };
            k_b[d] = if d < 64 { -2.0 } else { 2.0 };
        }
        for p in 0..n_cold {
            for g in 0..NKV {
                let mut k_blk = [[0.0f32; HD]; KV_BLK];
                let mut v_blk = [[0.0f32; HD]; KV_BLK];
                for t in 0..KV_BLK {
                    let is_a = (t & 1) == 0;
                    k_blk[t] = if is_a { k_a } else { k_b };
                    v_blk[t].fill(if is_a { 1.0 } else { -1.0 });
                }
                let h_off = g * hb;
                crate::kivi::pack_half_block(&k_blk, true, &mut raw_pages[p][h_off..h_off + k_bytes]);
                crate::kivi::pack_half_block(&v_blk, true, &mut raw_pages[p][h_off + k_bytes..h_off + hb]);
            }
        }
        repack_cold_pages_squads(&mut raw_pages, n_full, fmt);

        // After Squads repacking, exact multiset of topic A (96) and topic B (96) is preserved AND
        // every page should be 100% pure (all 32 tokens from the same topic)!
        let mut count_a = 0usize;
        let mut count_b = 0usize;
        for p in 0..n_cold {
            let k_blk = crate::kivi::unpack_half_block(&raw_pages[p][..k_bytes], true);
            let v_blk = crate::kivi::unpack_half_block(&raw_pages[p][k_bytes..hb], true);
            let mut page_a = 0usize;
            for t in 0..KV_BLK {
                if k_blk[t][0] > 0.0 {
                    page_a += 1;
                    assert!(v_blk[t][0] > 0.5, "V must stay paired with K during squad permutation!");
                } else {
                    assert!(v_blk[t][0] < -0.5, "V must stay paired with K during squad permutation!");
                }
            }
            assert!(page_a == 0 || page_a == KV_BLK, "page {p} not pure after squad clustering: {page_a}/32");
            count_a += page_a;
            count_b += KV_BLK - page_a;
        }
        assert_eq!(count_a, 96);
        assert_eq!(count_b, 96);
    }
}
