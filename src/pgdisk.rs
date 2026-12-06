//! Paged disk tier: `--kv-disk` with `INK_PAGED_KV=1` (docs/paged-kv.md).
//!
//! A full-attention page cannot be rebuilt from a bounded window, so the pages a decode step does not
//! read stay in a file while the resident pool holds the newest `hold_pages` of them. A step streams
//! the cold pages into a staging pool and reads them through a staging page table with the ordinary
//! paged decode kernel, so no arithmetic differs: the split-K geometry of a step is the one a fully
//! resident run uses, and the cold part ends on a split boundary, so every split sums exactly the
//! keys (in the same order) it sums when everything is resident.
//!
//! Everything here is pure: page counts, boundaries, rounds and file offsets. `Engine` in
//! src/engine.rs does the file and buffer IO.

use crate::paged::KV_BLK;

/// smallest resident pool, in pages: a step needs the newest page, the page its cold boundary lands
/// in, and room for the page that a spill and an allocation hand over
pub const MIN_HOLD: usize = 4;
/// how far behind the newest position rows are final: two decode steps are in flight, and a page's
/// rows are written at its own positions until the steps that carry them have run
pub const FLIGHT: usize = 32;

/// resident pages for a context of `pages` full-attention pages: at most half of the cache (what
/// `--kv-disk` promises) and never fewer than `MIN_HOLD`
pub fn hold_pages(pages: usize) -> usize { (pages / 2).max(MIN_HOLD).min(pages) }

/// last page whose rows are final at `pos`
pub fn done_page(pos: usize) -> usize { pos.saturating_sub(FLIGHT) / KV_BLK }

/// spill target of the step at `pos`: every page below it is in the file and has left the pool. It never
/// goes back (a released pid is not brought back) and never passes `done_page` (the page may still be
/// written or read by an in-flight step).
pub fn spill_to(pos: usize, hold: usize, res_page: usize) -> usize {
    let want = (pos / KV_BLK + 1).saturating_sub(hold);
    res_page.max(want.min(done_page(pos)))
}

/// cold boundary, in positions: the largest multiple of `kps` at or below the oldest resident page.
/// Keys below it are not all in the pool, so they come from the file; `kps` is a multiple of the page
/// size, so the cold part is a whole number of pages and of splits.
pub fn cold_boundary(res_page: usize, kps: usize) -> usize { res_page * KV_BLK / kps * kps }

/// Resident floor of a step: the spill target rounded up to the split's page count, so the cold
/// boundary — a split boundary — is exactly the oldest resident page. Below it every key is in the
/// file, at or above it every key is in the pool. Needs `hold >= kps/32 + 1`, else the rounding can
/// want a page whose rows are not final yet (a context that short keeps everything resident instead).
pub fn resident_floor(pos: usize, hold: usize, res_page: usize, kps: usize) -> usize {
    let m = kps / KV_BLK;
    spill_to(pos, hold, res_page).div_ceil(m) * m
}

/// The layout of a streamed paged run, for accounting and tests: how many full-attention pages are in
/// the file, how many the resident pool holds, how many the context has, and the staging shape.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PgLayout {
    pub spilled_pages: usize,
    pub pool_pages: usize,
    pub ctx_pages: usize,
    pub page_bytes: usize,
    pub per_half: usize,
}

impl PgLayout {
    /// bytes the tier holds beside the page pool: the two staging halves and the two cold page tables
    pub fn staging_bytes(&self) -> usize { 2 * self.per_half * self.page_bytes + 2 * self.ctx_pages * 4 }
    /// bytes of the full-attention pages that are only on disk
    pub fn disk_bytes(&self, n_slots: usize) -> usize { self.spilled_pages * n_slots * self.page_bytes }
}

/// one staging round: a run of whole cold splits and the pool pages they cover
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Round { pub split0: usize, pub split1: usize, pub page0: usize, pub page1: usize, pub half: usize }

/// Divide the cold splits `[0, sp0)` into staging rounds of at most `per_half * KV_BLK / kps` splits,
/// alternating between the two staging halves (the GPU reads one while the host fills the other).
pub fn rounds(sp0: usize, kps: usize, per_half: usize) -> Vec<Round> {
    assert!(kps % KV_BLK == 0 && kps > 0, "a split must be whole pages");
    assert!(per_half * KV_BLK >= kps, "a staging half of {per_half} pages cannot hold a {kps}-key split");
    let per = (per_half * KV_BLK / kps).max(1);
    let mut v = Vec::new();
    let mut s = 0;
    while s < sp0 {
        let e = (s + per).min(sp0);
        v.push(Round { split0: s, split1: e, page0: s * kps / KV_BLK, page1: e * kps / KV_BLK, half: v.len() & 1 });
        s = e;
    }
    v
}

/// pages one staging half holds when a split can reach `kps_max` keys: two splits per round, so a layer
/// execution divides into a handful of rounds and the file reads overlap the dispatch before them
pub fn per_half(kps_max: usize) -> usize { (2 * kps_max / KV_BLK).max(2) }

/// file offset of one page block of one slot: the pool's per-slot page blocks with the whole context's
/// page count as the stride, so the file layout never depends on how many pages are resident and a
/// spilled page is a raw copy of the block it was in
pub fn file_off(n_pages_max: usize, page_bytes: usize, slot: usize, page: usize) -> u64 {
    ((slot * n_pages_max + page) * page_bytes) as u64
}

/// bytes the file can ever hold
pub fn file_len(n_pages_max: usize, page_bytes: usize, n_slots: usize) -> u64 {
    file_off(n_pages_max, page_bytes, n_slots, 0)
}

/// Alignment for direct / page-aligned disk I/O (4 KiB matches Linux block & page size;
/// both fp16 128 KiB and kv8 64 KiB page blocks are exact multiples of this).
pub const DISK_ALIGN: usize = 4096;

pub fn align_up(v: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (v + align - 1) & !(align - 1)
}

pub fn align_up_u64(v: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (v + align - 1) & !(align - 1)
}

/// Drop `[off, off + len)` (`len == 0` -> whole file) from the OS page cache on Linux.
/// Replaces the broken macOS `F_NOCACHE` (`0 == F_DUPFD` on Linux!) fcntl.
pub fn advise_dontneed(file: &std::fs::File, off: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        unsafe {
            let _ = libc::posix_fadvise(
                file.as_raw_fd(),
                off as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, off, len);
    }
}

/// Hint sequential read-ahead on Linux when streaming persisted pages back from disk.
pub fn advise_sequential(file: &std::fs::File, off: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        unsafe {
            let _ = libc::posix_fadvise(
                file.as_raw_fd(),
                off as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_SEQUENTIAL,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, off, len);
    }
}

/// Hint that a future read will use this page block. Dual top-K uses this for the pages outside the
/// attended set: the narrow set stays the only attention read, the wide set warms the host path.
pub fn advise_willneed(file: &std::fs::File, off: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        unsafe {
            let _ = libc::posix_fadvise(
                file.as_raw_fd(),
                off as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_WILLNEED,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, off, len);
    }
}

/// Open a temporary uncached K/V tier file (unlinked immediately so it lives as long as the process).
/// Uses `F_NOCACHE` on macOS and `posix_fadvise(POSIX_FADV_DONTNEED)` on Linux (avoiding the
/// `F_NOCACHE == 0 == F_DUPFD` bug on Linux).
pub fn open_temp_uncached(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        unsafe {
            libc::fcntl(file.as_raw_fd(), crate::hip::F_NOCACHE, 1);
        }
    }
    #[cfg(target_os = "linux")]
    {
        advise_dontneed(&file, 0, 0);
    }
    let _ = std::fs::remove_file(path);
    Ok(file)
}

/// Open a persistent cache file for reading. On Linux with `direct = true`, tries `O_DIRECT` first
/// and falls back cleanly to buffered + `posix_fadvise` if the filesystem rejects `O_DIRECT`
/// (e.g. tmpfs / overlayfs). Returns `(file, using_direct_io)`.
pub fn open_persistent_read(path: &std::path::Path, direct: bool) -> std::io::Result<(std::fs::File, bool)> {
    #[cfg(target_os = "linux")]
    if direct {
        use std::os::unix::fs::OpenOptionsExt;
        match std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path) {
            Ok(f) => return Ok((f, true)),
            Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {}
            Err(e) => return Err(e),
        }
    }
    let f = std::fs::OpenOptions::new().read(true).open(path)?;
    #[cfg(target_os = "macos")]
    if direct {
        use std::os::fd::AsRawFd;
        unsafe { libc::fcntl(f.as_raw_fd(), crate::hip::F_NOCACHE, 1); }
    }
    advise_sequential(&f, 0, 0);
    Ok((f, false))
}

/// Open a persistent cache file for creating/writing. Same `O_DIRECT` + graceful fallback as
/// `open_persistent_read`. Returns `(file, using_direct_io)`.
pub fn open_persistent_write(path: &std::path::Path, direct: bool) -> std::io::Result<(std::fs::File, bool)> {
    #[cfg(target_os = "linux")]
    if direct {
        use std::os::unix::fs::OpenOptionsExt;
        match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            Ok(f) => return Ok((f, true)),
            Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {}
            Err(e) => return Err(e),
        }
    }
    let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(path)?;
    #[cfg(target_os = "macos")]
    if direct {
        use std::os::fd::AsRawFd;
        unsafe { libc::fcntl(f.as_raw_fd(), crate::hip::F_NOCACHE, 1); }
    }
    Ok((f, false))
}

/// A `DISK_ALIGN`-aligned byte buffer for `O_DIRECT` file reads and writes.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    layout: std::alloc::Layout,
}

impl AlignedBuf {
    pub fn zeroed(len: usize) -> AlignedBuf {
        let alloc_len = align_up(len.max(DISK_ALIGN), DISK_ALIGN);
        let layout = std::alloc::Layout::from_size_align(alloc_len, DISK_ALIGN).expect("aligned layout");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "AlignedBuf allocation failed ({alloc_len} bytes)");
        AlignedBuf { ptr, len: alloc_len, layout }
    }
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged::PageFreelist;

    #[test]
    fn hold_keeps_at_most_half_and_never_zero() {
        for pages in 1..2000 {
            let h = hold_pages(pages);
            assert!(h >= MIN_HOLD.min(pages), "hold {h} of {pages}");
            assert!(h <= pages);
            if pages > MIN_HOLD * 2 { assert!(h < pages, "a tier that keeps everything spills nothing"); }
        }
        assert_eq!(hold_pages(32), 16);
        assert_eq!(hold_pages(512), 256);
    }

    #[test]
    fn spill_target_is_monotone_and_lags_the_writes() {
        let hold = hold_pages(128);
        let mut res = 0;
        for pos in (0..4096).step_by(7) {
            let to = spill_to(pos, hold, res);
            assert!(to >= res, "spill target went back at {pos}");
            assert!(to <= done_page(pos), "spilled page {to} is not final at {pos}");
            res = to;
        }
        // early positions keep everything: nothing is final yet
        assert_eq!(spill_to(0, hold, 0), 0);
        assert_eq!(spill_to(31, hold, 0), 0);
        // once the context is longer than the pool, the frontier follows the newest position
        assert_eq!(spill_to(4095, hold, 0), 4095 / 32 + 1 - hold);
    }

    #[test]
    fn cold_boundary_is_a_split_and_never_past_the_oldest_page() {
        for res in 0..300usize {
            for kps in [32usize, 64, 96, 288, 512, 1024, 2048, 4096] {
                let b = cold_boundary(res, kps);
                assert_eq!(b % kps, 0);
                assert!(b <= res * KV_BLK);
                if b > 0 { assert!(b + kps > res * KV_BLK, "the boundary is more than one split behind"); }
            }
        }
    }

    #[test]
    fn the_resident_floor_is_a_split_boundary_that_is_final() {
        let pages = 512;
        let hold = hold_pages(pages);
        let mut res = 0;
        for pos in (512..pages * KV_BLK).step_by(3) {
            let kps = 32 * (pos + 1).div_ceil(256);
            assert!(hold >= kps / KV_BLK + 1, "hold {hold} too small for {kps}");
            let f = resident_floor(pos, hold, res, kps);
            assert!(f >= res, "the floor went back at {pos}");
            assert!(f <= done_page(pos), "floor {f} wants a page that is not final at {pos}");
            assert!(f * KV_BLK <= pos, "the cold boundary is past the newest key at {pos}");
            assert_eq!(cold_boundary(f, kps), f * KV_BLK, "the boundary is not the resident floor");
            assert_eq!((f * KV_BLK) % kps, 0);
            res = f;
        }
    }

    #[test]
    fn rounds_partition_the_cold_splits_into_whole_page_runs() {
        for kps in [32usize, 96, 512, 2048] {
            for per_half in [2usize, 8, 33, 64] {
                if per_half * KV_BLK < kps { continue; }
                for sp0 in 0..40 {
                    let r = rounds(sp0, kps, per_half);
                    if sp0 == 0 { assert!(r.is_empty()); }
                    let mut s = 0;
                    for (i, x) in r.iter().enumerate() {
                        assert_eq!(x.split0, s);
                        assert!(x.split1 > x.split0);
                        assert!(x.split1 <= sp0);
                        assert_eq!(x.half, i & 1);
                        assert_eq!(x.page0, x.split0 * kps / KV_BLK);
                        assert_eq!(x.page1, x.split1 * kps / KV_BLK);
                        assert!(x.page1 - x.page0 <= per_half, "a round overflows the staging half");
                        s = x.split1;
                    }
                    assert_eq!(s, sp0);
                }
            }
        }
    }

    #[test]
    fn the_layout_accounts_for_the_staging_and_the_file() {
        let l = PgLayout { spilled_pages: 6, pool_pages: 18, ctx_pages: 32, page_bytes: 128 << 10, per_half: 8 };
        assert_eq!(l.staging_bytes(), 2 * 8 * (128 << 10) + 2 * 32 * 4);
        assert_eq!(l.disk_bytes(8), 6 * 8 * (128 << 10));
        assert!(l.spilled_pages + l.pool_pages <= l.ctx_pages + 2, "the pool keeps at most the context's pages");
    }

    #[test]
    fn a_staging_half_always_holds_a_split() {
        // per_half is sized from the widest split the context can reach; a round must never be empty
        for max_ctx in [1024usize, 4160, 8192, 16384, 32768, 131072] {
            let kps_max = 32 * max_ctx.div_ceil(256);
            let ph = per_half(kps_max);
            assert!(ph * KV_BLK >= kps_max, "staging half of {ph} pages cannot hold a {kps_max}-key split");
            assert!(!rounds(9, kps_max, ph).is_empty() || kps_max == 0);
        }
    }

    #[test]
    fn file_is_bounded_by_the_whole_cache() {
        let pb = 128 << 10;
        assert_eq!(file_off(128, pb, 0, 0), 0);
        assert_eq!(file_off(128, pb, 0, 1), pb as u64);
        assert_eq!(file_off(128, pb, 1, 0), (128 * pb) as u64);
        assert_eq!(file_len(128, pb, 8), (8 * 128 * pb) as u64);
        // one slot's consecutive pages are adjacent, so a staging read is one contiguous read
        assert_eq!(file_off(128, pb, 3, 7) + pb as u64, file_off(128, pb, 3, 8));
    }

    /// The steady state of a streamed run: one page leaves the pool every 32 steps and one arrives. The
    /// arriving page must not take the pid the leaving page just gave up (a step in flight may still be
    /// reading it), and the pool must never hold a page that is also on disk.
    /// The steady state of a streamed run: one page leaves the pool every 32 steps and one arrives. A
    /// pid must be reused only after every step that could have read it has run, and the pool must
    /// never hold a page that is also in the file.
    #[test]
    fn a_streamed_run_never_reuses_a_pid_an_in_flight_step_still_reads() {
        let pages = 400usize;
        let hold = hold_pages(pages);
        // enter after a prefill of exactly `hold` pages: nothing is spilled yet and the two spare pids
        // are all the slack there is between a release and its reuse
        let n = hold * KV_BLK - 1;
        let mut last = (n - 1) / KV_BLK;
        let mut res = spill_to(n, hold, 0);
        assert_eq!(res, 0);
        let mut free = PageFreelist::new(hold + 2);
        let mut pid_of = vec![u32::MAX; pages];
        let mut released_at = vec![usize::MAX; hold + 2];
        for p in res..=last { pid_of[p] = free.alloc(); }
        assert_eq!(free.free_count(), 2);
        for pos in n..pages * KV_BLK - KV_BLK {
            let to = spill_to(pos, hold, res);
            for p in res..to {
                assert_ne!(pid_of[p], u32::MAX, "page {p} is already in the file");
                let pid = pid_of[p];
                pid_of[p] = u32::MAX;
                assert!(free.release(pid));
                released_at[pid as usize] = pos;
            }
            res = to;
            if pos / KV_BLK > last {
                last += 1;
                let pid = free.alloc();
                assert!(pid_of[last..].iter().all(|&q| q != pid), "the arriving page takes a live pid");
                let when = released_at[pid as usize];
                assert!(when == usize::MAX || when + 2 * KV_BLK <= pos,
                        "pid {pid} was released at {when} and reused at {pos}");
                pid_of[last] = pid;
            }
            assert!(pid_of[..res].iter().all(|&q| q == u32::MAX), "page below the frontier is still resident at {pos}");
            assert_eq!(free.live() + free.free_count(), hold + 2);
            assert_eq!(free.live(), last + 1 - res);
        }
        assert_eq!(free.live(), hold, "the frontier keeps exactly `hold` pages");
    }

    #[test]
    fn alignment_and_aligned_buf_are_4k_aligned() {
        assert_eq!(align_up(0, DISK_ALIGN), 0);
        assert_eq!(align_up(1, DISK_ALIGN), DISK_ALIGN);
        assert_eq!(align_up(4096, DISK_ALIGN), 4096);
        assert_eq!(align_up(4097, DISK_ALIGN), 8192);
        assert_eq!(align_up_u64(65536, DISK_ALIGN as u64), 65536);
        let ab = AlignedBuf::zeroed(100);
        assert_eq!(ab.len(), DISK_ALIGN);
        assert_eq!((ab.as_slice().as_ptr() as usize) % DISK_ALIGN, 0);
        assert!(ab.as_slice().iter().all(|&b| b == 0));
    }

    #[test]
    fn persistent_open_round_trips_aligned_io() {
        use std::os::unix::fs::FileExt;
        let path = std::env::temp_dir().join(format!("inkling-pgdisk-test-{}.bin", std::process::id()));
        let mut wbuf = AlignedBuf::zeroed(DISK_ALIGN);
        for (i, b) in wbuf.as_mut_slice().iter_mut().enumerate() {
            *b = (i.wrapping_mul(37).wrapping_add(11) & 0xff) as u8;
        }
        {
            let (f, _direct) = open_persistent_write(&path, true).expect("open_persistent_write");
            f.write_all_at(wbuf.as_slice(), 0).expect("write aligned");
            advise_dontneed(&f, 0, DISK_ALIGN as u64);
        }
        {
            let (f, _direct) = open_persistent_read(&path, true).expect("open_persistent_read");
            let mut rbuf = AlignedBuf::zeroed(DISK_ALIGN);
            f.read_exact_at(rbuf.as_mut_slice(), 0).expect("read aligned");
            assert_eq!(rbuf.as_slice(), wbuf.as_slice());
        }
        let _ = std::fs::remove_file(&path);
    }
}
