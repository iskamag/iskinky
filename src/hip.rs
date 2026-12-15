//! HIP (AMD ROCm) compute backend for the inkling engine.
//!
//! Engine-facing shape:
//!
//! * buffers are handles whose `contents()` the CPU can read *and* write,
//! * kernels are launched by *buffer slot index* (`Enc::buf` / `Enc::bytes`),
//! * dispatches recorded on one encoder run in order.
//!
//! HIP device memory is not CPU-accessible, so `Buf` keeps a host shadow: `contents()` pulls the
//! device copy down (and marks the shadow dirty for upload), and every launch first pushes dirty
//! shadows up. Kernels are pre-compiled into a shared object (see `build.rs`) and resolved by
//! symbol name.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::ptr::{null_mut, NonNull};

pub type Stream = *mut c_void;
pub type Event = *mut c_void;
pub type HipFunction = *mut c_void;

#[link(name = "amdhip64")]
extern "C" {
    fn hipGetDeviceCount(n: *mut c_int) -> c_int;
    fn hipSetDevice(d: c_int) -> c_int;
    fn hipMalloc(p: *mut *mut c_void, n: usize) -> c_int;
    fn hipFree(p: *mut c_void) -> c_int;
    fn hipHostMalloc(p: *mut *mut c_void, n: usize, flags: u32) -> c_int;
    fn hipHostFree(p: *mut c_void) -> c_int;
    fn hipHostRegister(p: *mut c_void, n: usize, flags: u32) -> c_int;
    fn hipHostUnregister(p: *mut c_void) -> c_int;
    fn hipHostGetDevicePointer(dp: *mut *mut c_void, hp: *mut c_void, flags: u32) -> c_int;
    fn hipMemcpy(dst: *mut c_void, src: *const c_void, n: usize, kind: c_int) -> c_int;
    fn hipMemcpyAsync(dst: *mut c_void, src: *const c_void, n: usize, kind: c_int, s: Stream) -> c_int;
    fn hipStreamCreate(s: *mut Stream) -> c_int;
    fn hipStreamCreateWithFlags(s: *mut Stream, flags: u32) -> c_int;
    fn hipStreamSynchronize(s: Stream) -> c_int;
    fn hipEventCreateWithFlags(e: *mut Event, flags: u32) -> c_int;
    fn hipEventDestroy(e: Event) -> c_int;
    fn hipEventRecord(e: Event, s: Stream) -> c_int;
    fn hipStreamWaitEvent(s: Stream, e: Event, flags: u32) -> c_int;
    fn hipGetFuncBySymbol(f: *mut HipFunction, sym: *const c_void) -> c_int;
    fn hipModuleLaunchKernel(
        f: HipFunction, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32,
        shared: u32, s: Stream, args: *mut *mut c_void, extra: *mut c_void,
    ) -> c_int;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn hipMemset(p: *mut c_void, val: c_int, n: usize) -> c_int;
    fn hipGetErrorString(e: c_int) -> *const c_char;
}

thread_local! { static CHECK: Cell<bool> = Cell::new(false); }
static KERNEL_NAMES: std::sync::OnceLock<std::sync::Mutex<HashMap<usize, String>>> = std::sync::OnceLock::new();

fn kernel_names() -> &'static std::sync::Mutex<HashMap<usize, String>> {
    KERNEL_NAMES.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

fn name_of(f: HipFunction) -> String {
    kernel_names().lock().unwrap().get(&(f as usize)).cloned().unwrap_or_else(|| "?".into())
}

const HIP_MEMCPY_H2D: c_int = 1;
const HIP_MEMCPY_D2H: c_int = 2;
const HIP_HOST_MALLOC_DEFAULT: u32 = 0;
const HIP_STREAM_NON_BLOCKING: u32 = 1;
const HIP_EVENT_DISABLE_TIMING: u32 = 2;

/// Lightweight GPU-side synchronization event (disable-timing; zero host sync on record/wait).
pub struct HipEvent {
    raw: Event,
}

unsafe impl Send for HipEvent {}
unsafe impl Sync for HipEvent {}

impl HipEvent {
    pub fn new() -> HipEvent {
        let mut raw: Event = null_mut();
        unsafe { chk(hipEventCreateWithFlags(&mut raw, HIP_EVENT_DISABLE_TIMING), "hipEventCreateWithFlags") };
        HipEvent { raw }
    }
}

impl Drop for HipEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { let _ = hipEventDestroy(self.raw); }
        }
    }
}

fn chk(e: c_int, what: &str) {
    if e != 0 {
        let msg = unsafe { std::ffi::CStr::from_ptr(hipGetErrorString(e)) }.to_string_lossy().into_owned();
        panic!("HIP error in {what}: {msg} ({e})");
    }
}

/// free and total device memory, bytes
pub fn mem_info() -> (usize, usize) {
    let (mut f, mut t) = (0usize, 0usize);
    unsafe { chk(hipMemGetInfo(&mut f, &mut t), "hipMemGetInfo") };
    (f, t)
}

/// Kernel name -> (host symbol table compiled by build.rs)
pub fn kernels_manifest() -> &'static [&'static str] {
    static NAMES: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    NAMES.get_or_init(|| {
        include_str!("kernels_meta.txt").lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect()
    })
}

// ------------------------------------------------------------------------------------ buffers

enum Storage {
    Device(*mut c_void),
    Pinned(*mut c_void),
    /// Large host-pinned buffers (>= 1 GiB): anonymous `mmap` (already zeroed by the OS) +
    /// `hipHostRegister` (KFD userptr). ~9x faster to allocate than `hipHostMalloc`, avoids
    /// touching multi-GiB pools upfront, and avoids 50%-RAM TTM/compaction stalls on 32 GiB hosts
    /// while matching `hipHostMalloc` PCIe Gen4 bandwidth.
    Registered { host: *mut c_void, dev: *mut c_void, alloc_len: usize },
}

pub struct Buf {
    len: usize,
    st: Storage,
    /// host shadow (allocated on first `contents()`), pinned so copies are fast
    shadow: RefCell<Option<*mut c_void>>,
    dirty_up: Cell<bool>,
    dirty_down: Cell<bool>,
}

unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    fn new_dev(len: usize) -> Buf {
        let mut p: *mut c_void = null_mut();
        let n = len.max(16);
        unsafe {
            let e = hipMalloc(&mut p, n);
            if e != 0 {
                let (f, t) = mem_info();
                let msg = std::ffi::CStr::from_ptr(hipGetErrorString(e)).to_string_lossy().into_owned();
                panic!(
                    "HIP error in hipMalloc({n} B = {:.2} MiB; free={:.2} MiB, total={:.2} MiB): {msg} ({e})",
                    n as f64 / 1048576.0, f as f64 / 1048576.0, t as f64 / 1048576.0
                );
            }
            // The engine relies on zero-filled buffers (device-wide counters, K/V cache, embeddings
            // of unused slots); hipMalloc memory is undefined.
            chk(hipMemset(p, 0, n), "hipMemset");
        }
        Buf { len, st: Storage::Device(p), shadow: RefCell::new(None), dirty_up: Cell::new(false), dirty_down: Cell::new(false) }
    }
    fn new_pinned(len: usize) -> Buf {
        let n = len.max(16);
        // Use anonymous `mmap` + `hipHostRegister` (KFD userptr) for >= 1 GiB host-pinned pools
        // (multi-GiB `--kv-host` full-KV buffers and large weight-stream host tiers).
        const REGISTER_MIN: usize = 1024 << 20;
        if n >= REGISTER_MIN {
            let page = 4096usize;
            let alloc_len = n.div_ceil(page) * page;
            unsafe {
                let p = libc::mmap(
                    null_mut(),
                    alloc_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                );
                if p != libc::MAP_FAILED {
                    let rc = hipHostRegister(p, alloc_len, 0);
                    if rc == 0 {
                        let mut dp: *mut c_void = null_mut();
                        let rc2 = hipHostGetDevicePointer(&mut dp, p, 0);
                        if rc2 == 0 && !dp.is_null() {
                            return Buf {
                                len,
                                st: Storage::Registered { host: p, dev: dp, alloc_len },
                                shadow: RefCell::new(None),
                                dirty_up: Cell::new(false),
                                dirty_down: Cell::new(false),
                            };
                        }
                        let _ = hipHostUnregister(p);
                    }
                    libc::munmap(p, alloc_len);
                }
            }
        }
        let mut p: *mut c_void = null_mut();
        unsafe {
            chk(hipHostMalloc(&mut p, n, HIP_HOST_MALLOC_DEFAULT), "hipHostMalloc");
            std::ptr::write_bytes(p as *mut u8, 0, n);
        }
        Buf { len, st: Storage::Pinned(p), shadow: RefCell::new(None), dirty_up: Cell::new(false), dirty_down: Cell::new(false) }
    }
    pub fn length(&self) -> usize { self.len }
    pub fn dev_ptr(&self) -> *mut c_void {
        match self.st {
            Storage::Device(p) | Storage::Pinned(p) => p,
            Storage::Registered { dev, .. } => dev,
        }
    }
    fn host_pinned_ptr(&self) -> Option<*mut c_void> {
        match self.st {
            Storage::Pinned(p) => Some(p),
            Storage::Registered { host, .. } => Some(host),
            Storage::Device(_) => None,
        }
    }
    fn shadow_ptr(&self) -> *mut c_void {
        let mut s = self.shadow.borrow_mut();
        if s.is_none() {
            let mut p: *mut c_void = null_mut();
            let n = self.len.max(16);
            unsafe {
                chk(hipHostMalloc(&mut p, n, HIP_HOST_MALLOC_DEFAULT), "hipHostMalloc(shadow)");
                std::ptr::write_bytes(p as *mut u8, 0, n);
            }
            *s = Some(p);
        }
        s.unwrap()
    }
    /// CPU view of the buffer. For pinned host buffers, returns the direct zero-copy pointer.
    /// For device buffers, pulls the device copy down first when the GPU wrote it, and marks the
    /// shadow for upload before the next launch (a host-visible staging copy).
    pub fn contents(&self) -> NonNull<c_void> {
        if let Some(p) = self.host_pinned_ptr() {
            self.dirty_down.set(false);
            return NonNull::new(p).unwrap();
        }
        let s = self.shadow_ptr();
        if self.dirty_down.get() {
            unsafe { chk(hipMemcpy(s, self.dev_ptr(), self.len, HIP_MEMCPY_D2H), "contents D2H") };
            self.dirty_down.set(false);
        }
        self.dirty_up.set(true);
        NonNull::new(s).unwrap()
    }
    fn upload_if_dirty(&self) {
        if self.host_pinned_ptr().is_some() {
            self.dirty_up.set(false);
            return;
        }
        if self.dirty_up.get() {
            unsafe { chk(hipMemcpy(self.dev_ptr(), self.shadow_ptr(), self.len, HIP_MEMCPY_H2D), "upload shadow") };
            self.dirty_up.set(false);
        }
    }
    /// device-written since the last `contents()` call
    pub fn sync_down(&self) {
        if self.host_pinned_ptr().is_some() {
            self.dirty_down.set(false);
            return;
        }
        if self.dirty_down.get() {
            let s = self.shadow_ptr();
            unsafe { chk(hipMemcpy(s, self.dev_ptr(), self.len, HIP_MEMCPY_D2H), "sync D2H") };
            self.dirty_down.set(false);
            self.dirty_up.set(true);
        }
    }
    /// Bring just one range down from the device (the sampling path reads ~800 KiB of logits, not the
    /// whole 4.5 MiB arena) and leave nothing marked for upload: the host only reads it.
    pub fn contents_ro_range(&self, byte_off: usize, len: usize) -> NonNull<c_void> {
        if let Some(p) = self.host_pinned_ptr() {
            self.dirty_down.set(false);
            return NonNull::new(p).unwrap();
        }
        let s = self.shadow_ptr();
        if self.dirty_down.get() {
            unsafe { chk(hipMemcpy((s as *mut u8).add(byte_off) as *mut c_void, (self.dev_ptr() as *const u8).add(byte_off) as *const c_void, len, HIP_MEMCPY_D2H), "contents_ro_range D2H") };
            // the range the caller asked for is now current; the flag is re-set by the next launch that binds this buffer
            self.dirty_down.set(false);
        }
        NonNull::new(s).unwrap()
    }
    /// mark the device copy newer than the host shadow (e.g. after `write_range`)
    pub fn mark_dirty_down(&self) { self.dirty_down.set(true); }
    /// Device -> host copy of one range (direct zero-copy memcpy for pinned buffers).
    pub fn read_range<T: Copy>(&self, byte_off: usize, n: usize) -> Vec<T> {
        let mut v: Vec<T> = Vec::with_capacity(n);
        let bytes = n * std::mem::size_of::<T>();
        unsafe {
            match self.st {
                Storage::Pinned(p) | Storage::Registered { host: p, .. } => {
                    std::ptr::copy_nonoverlapping((p as *const u8).add(byte_off), v.as_mut_ptr() as *mut u8, bytes);
                }
                Storage::Device(p) => {
                    chk(hipMemcpy(v.as_mut_ptr() as *mut c_void, (p as *const u8).add(byte_off) as *const c_void, bytes, HIP_MEMCPY_D2H), "read_range");
                }
            }
            v.set_len(n);
        }
        v
    }
    /// Host -> device copy of one range (direct zero-copy memcpy for pinned buffers).
    pub fn write_range<T: Copy>(&self, byte_off: usize, v: &[T]) {
        let bytes = std::mem::size_of_val(v);
        unsafe {
            match self.st {
                Storage::Pinned(p) | Storage::Registered { host: p, .. } => {
                    std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, (p as *mut u8).add(byte_off), bytes);
                }
                Storage::Device(p) => {
                    chk(hipMemcpy((p as *mut u8).add(byte_off) as *mut c_void, v.as_ptr() as *const c_void, bytes, HIP_MEMCPY_H2D), "write_range");
                    if let Some(s) = *self.shadow.borrow() {
                        std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, (s as *mut u8).add(byte_off), bytes);
                    }
                }
            }
        }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        unsafe {
            if let Some(s) = *self.shadow.borrow() { let _ = hipHostFree(s); }
            match self.st {
                Storage::Device(p) => { let _ = hipFree(p); }
                Storage::Pinned(p) => { let _ = hipHostFree(p); }
                Storage::Registered { host, alloc_len, .. } => {
                    let _ = hipHostUnregister(host);
                    libc::munmap(host, alloc_len);
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------- kernels

/// handle for device-level queries used by the engine's probes
#[derive(Clone, Copy, Default)]
pub struct Dev;

impl Dev {
    pub fn name(&self) -> String {
        let (_, total) = mem_info();
        format!("AMD HIP device {} ({:.1} GiB)", std::env::var("HSA_OVERRIDE_GFX_VERSION").unwrap_or_else(|_| "gfx1030".into()), total as f64 / (1u64 << 30) as f64)
    }
}

#[derive(Clone, Copy)]
pub struct Pso { pub f: HipFunction, pub nargs: u32 }

/// HIP passes kernel arguments by value, so an argument the engine means as a pointer would arrive
/// as a host stack address the kernel cannot dereference. Every inline argument is therefore staged
/// in pinned (device-visible) host memory and the kernel gets that address.
struct Stage {
    ptr: *mut c_void,
    slots: usize,
    used: Cell<usize>,
    main_stream: Stream,
    pf_stream: Stream,
    pf_active: Cell<bool>,
    w_stream: Stream,
    w_active: Cell<bool>,
}

impl Stage {
    fn new(slots: usize, slot_bytes: usize, main_stream: Stream, pf_stream: Stream, w_stream: Stream) -> Stage {
        let mut p: *mut c_void = null_mut();
        unsafe { chk(hipHostMalloc(&mut p, slots * slot_bytes, HIP_HOST_MALLOC_DEFAULT), "hipHostMalloc(stage)") };
        Stage {
            ptr: p, slots, used: Cell::new(0),
            main_stream, pf_stream, pf_active: Cell::new(false),
            w_stream, w_active: Cell::new(false),
        }
    }
}

#[derive(Clone)]
pub struct CmdBuf {
    pub stream: Stream,
    t0: std::time::Instant,
    t1: std::rc::Rc<Cell<Option<f64>>>,
    stage: std::rc::Rc<Stage>,
    stage_slot: usize,
}

impl CmdBuf {
    /// dispatches go straight to the stream, so there is nothing to submit
    pub fn commit(&self) {}
    pub fn wait_until_completed(&self) {
        unsafe { chk(hipStreamSynchronize(self.stream), "hipStreamSynchronize") };
        if self.stage.pf_active.get() {
            unsafe { chk(hipStreamSynchronize(self.stage.pf_stream), "hipStreamSynchronize(pf)") };
            self.stage.pf_active.set(false);
        }
        if self.stage.w_active.get() {
            unsafe { chk(hipStreamSynchronize(self.stage.w_stream), "hipStreamSynchronize(w)") };
            self.stage.w_active.set(false);
        }
        if self.t1.get().is_none() { self.t1.set(Some(self.t0.elapsed().as_secs_f64())); }
    }
    #[allow(non_snake_case)]
    pub fn waitUntilCompleted(&self) { self.wait_until_completed() }
    pub fn status(&self) -> i32 { 4 }
    /// GPU timestamps in seconds. HIP exposes no per-launch timestamps through the runtime API, so
    /// this is wall time between the recording of the command buffer and its completion.
    #[allow(non_snake_case)]
    pub fn GPUStartTime(&self) -> f64 { self.t0.elapsed().as_secs_f64() - self.t1.get().unwrap_or(0.0) }
    #[allow(non_snake_case)]
    pub fn GPUEndTime(&self) -> f64 { self.t1.get().unwrap_or_else(|| self.t0.elapsed().as_secs_f64()) }
}

pub struct Gpu {
    pub dev: Dev,
    stream: Stream,
    pf_stream: Stream,
    w_stream: Stream,
    lib: *mut c_void,
    fns: RefCell<HashMap<String, Pso>>,
    stage: std::rc::Rc<Stage>,
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;

impl Gpu {
    /// `src` is accepted for call-site compatibility and ignored: kernels come pre-compiled from build.rs,
    /// located through `INK_KERNELS` (runtime override, e.g. a differential build) or the path the
    /// build script baked in for the requested K/V cache width.
    pub fn new(src: &str, kernels: &[&str]) -> Gpu { Gpu::new_kv8(src, kernels, false) }
    /// `kv8`: load the kernels built with `-DKV8` (8-bit K/V cache rows) instead of the fp16 build
    pub fn new_kv8(_src: &str, kernels: &[&str], kv8: bool) -> Gpu {
        unsafe {
            let mut n = 0;
            chk(hipGetDeviceCount(&mut n), "hipGetDeviceCount");
            assert!(n > 0, "no HIP device");
            chk(hipSetDevice(0), "hipSetDevice");
            let mut stream: Stream = null_mut();
            chk(hipStreamCreate(&mut stream), "hipStreamCreate");
            let mut pf_stream: Stream = null_mut();
            chk(hipStreamCreateWithFlags(&mut pf_stream, HIP_STREAM_NON_BLOCKING), "hipStreamCreateWithFlags(pf)");
            let mut w_stream: Stream = null_mut();
            chk(hipStreamCreateWithFlags(&mut w_stream, HIP_STREAM_NON_BLOCKING), "hipStreamCreateWithFlags(w)");
            CHECK.with(|c| c.set(std::env::var("INK_CHECK").is_ok()));
            let built = if kv8 { option_env!("INK_KERNELS_KV8_SO") } else { option_env!("INK_KERNELS_SO") };
            let fallback = if kv8 { "libinkling_kernels_kv8.so" } else { "libinkling_kernels.so" };
            let path = std::env::var("INK_KERNELS").ok()
                .or_else(|| built.map(|s| s.to_string()))
                .unwrap_or_else(|| fallback.to_string());
            if kv8 && std::env::var("INK_KERNELS").is_err() && !std::path::Path::new(&path).is_file() {
                panic!("--kv8 needs the kernels built with -DKV8, but {path} does not exist: run \
                        `cargo build` (build.rs produces both .so's) or point INK_KERNELS at a kv8 build");
            }
            let c = CString::new(path.clone()).unwrap();
            // RTLD_LOCAL (the default): the fp16 and -DKV8 libraries export the same kernel names and
            // HIP's fatbin registration symbols are global, so a RTLD_GLOBAL second load binds its
            // static constructors to the first library's segments and its own code objects stay
            // unregistered ("invalid device function"). Every lookup goes through the handle.
            let lib = dlopen(c.as_ptr(), RTLD_NOW);
            if lib.is_null() {
                let e = dlerror();
                let msg = if e.is_null() { "unknown".into() } else { std::ffi::CStr::from_ptr(e).to_string_lossy().into_owned() };
                let why = if kv8 { " (the -DKV8 kernel shared object)" } else { "" };
                panic!("cannot load ROCm kernels{why} from {path}: {msg}");
            }
            let g = Gpu { dev: Dev, stream, pf_stream, w_stream, lib, fns: RefCell::new(HashMap::new()), stage: std::rc::Rc::new(Stage::new(65536, 1024, stream, pf_stream, w_stream)) };
            for k in kernels { g.pso(k); }
            g
        }
    }

    pub fn pso(&self, name: &str) -> Pso {
        if let Some(p) = self.fns.borrow().get(name) { return *p; }
        let c = CString::new(name).unwrap();
        let sym = unsafe { dlsym(self.lib, c.as_ptr()) };
        if sym.is_null() {
            panic!("kernel {name} is not part of the ROCm build: see hip/gen.py exclusions");
        }
        let mut f: HipFunction = null_mut();
        chk(unsafe { hipGetFuncBySymbol(&mut f, sym) }, name);
        let p = Pso { f, nargs: 0 };
        kernel_names().lock().unwrap().insert(f as usize, name.to_string());
        self.fns.borrow_mut().insert(name.to_string(), p);
        p
    }

    pub fn buffer(&self, len: usize) -> Buf { Buf::new_dev(len) }
    /// host-pinned buffer: the GPU reads it over PCIe, the CPU sees it directly (used for small,
    /// host-touched state: token table, counters, conv state)
    pub fn buffer_host(&self, len: usize) -> Buf { Buf::new_pinned(len) }
    pub fn buffer_with(&self, data: &[u8]) -> Buf {
        let b = self.buffer(data.len());
        if !data.is_empty() {
            unsafe { chk(hipMemcpy(b.dev_ptr(), data.as_ptr() as *const c_void, data.len(), HIP_MEMCPY_H2D), "buffer_with") };
        }
        b
    }
    pub fn cmd(&self) -> CmdBuf {
        CmdBuf { stream: self.stream, t0: std::time::Instant::now(), t1: std::rc::Rc::new(Cell::new(None)),
                 stage: self.stage.clone(), stage_slot: 1024 }
    }
    pub fn stream(&self) -> Stream { self.stream }
    pub fn pf_stream(&self) -> Stream { self.pf_stream }
    pub fn w_stream(&self) -> Stream { self.w_stream }
    pub fn new_event(&self) -> HipEvent { HipEvent::new() }
    /// Enqueue an asynchronous pinned-Host -> VRAM DMA copy on the main compute stream (zero host sync).
    pub fn memcpy_h2d_async_main(&self, dst_dev: *mut c_void, src_host: *const c_void, bytes: usize) {
        if bytes == 0 { return; }
        unsafe { chk(hipMemcpyAsync(dst_dev, src_host, bytes, HIP_MEMCPY_H2D, self.stream), "hipMemcpyAsync(main H2D)") };
    }
    /// Enqueue an asynchronous pinned-Host -> VRAM DMA copy on the dedicated weight-streaming SDMA stream.
    pub fn memcpy_h2d_async_w(&self, dst_dev: *mut c_void, src_host: *const c_void, bytes: usize) {
        if bytes == 0 { return; }
        self.stage.w_active.set(true);
        unsafe { chk(hipMemcpyAsync(dst_dev, src_host, bytes, HIP_MEMCPY_H2D, self.w_stream), "hipMemcpyAsync(w H2D)") };
    }
    /// Record an event on the dedicated weight-streaming SDMA stream (zero host sync).
    pub fn w_record_event(&self, ev: &HipEvent) {
        self.stage.w_active.set(true);
        unsafe { chk(hipEventRecord(ev.raw, self.w_stream), "hipEventRecord(w)") };
    }
    /// Make the weight-streaming SDMA stream wait on an event from another stream (zero host sync).
    pub fn w_wait_event(&self, ev: &HipEvent) {
        self.stage.w_active.set(true);
        unsafe { chk(hipStreamWaitEvent(self.w_stream, ev.raw, 0), "hipStreamWaitEvent(w)") };
    }
    /// Create a lightweight encoder on the main compute stream without disturbing an active encoder's bindings.
    pub fn sub_enc(&self) -> Enc {
        Enc { stream: self.stream, binds: RefCell::new([None; 12]), pso: Cell::new(None), stage: self.stage.clone(), slot: 1024 }
    }
    /// Create a lightweight encoder on the non-blocking async prefetch stream.
    pub fn pf_enc(&self) -> Enc {
        self.stage.pf_active.set(true);
        Enc { stream: self.pf_stream, binds: RefCell::new([None; 12]), pso: Cell::new(None), stage: self.stage.clone(), slot: 1024 }
    }
    pub fn sync(&self) {
        unsafe { chk(hipStreamSynchronize(self.stream), "hipStreamSynchronize") };
        if self.stage.pf_active.get() {
            unsafe { chk(hipStreamSynchronize(self.pf_stream), "hipStreamSynchronize(pf)") };
            self.stage.pf_active.set(false);
        }
        if self.stage.w_active.get() {
            unsafe { chk(hipStreamSynchronize(self.w_stream), "hipStreamSynchronize(w)") };
            self.stage.w_active.set(false);
        }
    }
}

// -------------------------------------------------------------------------------------- weights

impl Gpu {
    /// Copy the GGUF tensors into the buffers `plan()` chose: one device buffer for the tensors that
    /// fit in VRAM, one host-pinned buffer for the expert overflow (read over PCIe by the MoE
    /// kernels). Returns the device buffer (bound as `W`) and the host buffer, which the engine keeps
    /// alive for the lifetime of the model.
    pub fn load_weights(&self, g: &crate::gguf::Gguf, pl: &mut crate::tier::Weights) -> (Buf, Buf) {
        let dev = self.buffer(pl.dev_bytes.max(16));
        let host = self.buffer_host(pl.host_bytes.max(16));
        pl.install(dev.dev_ptr() as u64, host.dev_ptr() as u64);
        let (mut d, mut h, mut nb) = (0usize, 0usize, 0usize);
        for t in pl.tensors.iter() {
            let src = unsafe { g.map.add(t.file_off as usize) };
            let n = t.bytes as usize;
            match t.tier {
                crate::tier::Tier::Device => unsafe {
                    chk(hipMemcpy((dev.dev_ptr() as *mut u8).add(t.off as usize) as *mut c_void, src as *const c_void, n, HIP_MEMCPY_H2D), "weights H2D");
                    d += n;
                },
                crate::tier::Tier::Host => unsafe {
                    std::ptr::copy_nonoverlapping(src, (host.dev_ptr() as *mut u8).add(t.off as usize), n);
                    h += n; nb += 1;
                },
            }
        }
        self.sync();
        eprintln!("[inkling] ROCm weights: {:.2} GiB on device, {:.2} GiB in pinned host memory ({} tensors over PCIe)",
                  d as f64 / (1u64 << 30) as f64, h as f64 / (1u64 << 30) as f64, nb);
        (dev, host)
    }
}

/// Bytes available for weights: VRAM minus the K/V cache, activations and driver overhead.
/// `paged`: both caches are page pools; a sliding-window pool holds the decode window plus a prefill
/// chunk's own pages. `streams` sizes the pools; there is no dense ring.
pub fn weight_budget(max_ctx: usize, chunk: usize, kvb: usize, paged: bool, streams: usize) -> usize {
    weight_budget_with(max_ctx, chunk, kvb, paged, streams, None, 0)
}

/// Same as `weight_budget`, with an optional Phase 3c `PageBudget`. When `page_budget` is `Some`,
/// weights leave room for the requested `INK_PAGE_MIB` (or the minimum 1-stream chunk pool in auto
/// mode so full weights stay resident when possible, and the remaining free VRAM after load becomes
/// the page pool budget).
pub fn weight_budget_with(
    max_ctx: usize,
    chunk: usize,
    kvb: usize,
    paged: bool,
    streams: usize,
    page_budget: Option<crate::paged::PageBudget>,
    extra_reserve_bytes: usize,
) -> usize {
    weight_budget_with_kv(max_ctx, chunk, kvb, paged, streams, page_budget, extra_reserve_bytes, false, None, None, None, None, 0)
}

/// Same as `weight_budget_with`, with exact KV format, SWA window size & optional pinned Host-RAM
/// full-attention offload (`full_host = true` excludes full-attention pages from the VRAM KV
/// reservation so 100% of model weights stay GPU-resident when headroom permits, and automatically
/// spills the minimal outer layers to Host RAM at high batch sizes like B=32..64).
#[allow(clippy::too_many_arguments)]
pub fn weight_budget_with_kv(
    max_ctx: usize,
    chunk: usize,
    kvb: usize,
    paged: bool,
    streams: usize,
    page_budget: Option<crate::paged::PageBudget>,
    extra_reserve_bytes: usize,
    full_host: bool,
    full_host_mib: Option<usize>,
    swa_win_ovr: Option<usize>,
    swa_pb_ovr: Option<usize>,
    full_pb_ovr: Option<usize>,
    full_vram_extra_per_page: usize,
) -> usize {
    use crate::engine::{E, EXT, HD, MVB_MAX_NT, NKV, N_PHYS, N_SLOT, LOOP_END, LOOP_START};
    let (free, _total) = mem_info();
    let n_swa = N_SLOT - 8;              // 5:1 sliding-window : full attention layers
    let n_full = N_SLOT - n_swa;
    let swa_win = swa_win_ovr.unwrap_or(EXT);
    let swa_keep = crate::paged::swa_keep_pages(swa_win);
    let swa_tbl = crate::paged::swa_pages_for(swa_win, chunk);
    let swa_pb = swa_pb_ovr.unwrap_or_else(|| crate::paged::page_bytes(kvb));
    let full_pb = if full_host { full_vram_extra_per_page } else { full_pb_ovr.unwrap_or_else(|| crate::paged::page_bytes(kvb)) + full_vram_extra_per_page };
    let kv = if let Some(pb) = page_budget {
        let full_tbl = max_ctx.div_ceil(crate::paged::KV_BLK);
        let tables = crate::paged::table_bytes(swa_tbl * streams, full_tbl * streams);
        // Reserve enough VRAM for every stream's mandatory SWA window (+ one prefill chunk),
        // plus Quest summaries / minimal full-KV floor so page-budgeted pool init never panics
        // at B=16..64.
        let swa_min_pages = swa_tbl.max(swa_keep * streams + chunk.div_ceil(crate::paged::KV_BLK));
        let swa_tail_est = if swa_pb <= 36864 { crate::kivi::tail_region_bytes(streams, n_swa) } else { 0 };
        let full_min_pages = if full_host {
            // When full KV lives on Host RAM, cap Quest VRAM E8 descriptor reservation by the
            // actual `--kv-host-mib` page capacity so phantom pages never spill extra MoE layers!
            let host_mib = full_host_mib.unwrap_or(2048).max(16);
            let f_pb = full_pb_ovr.unwrap_or_else(|| crate::paged::page_bytes(kvb));
            let full_tail = if f_pb <= 36864 { crate::kivi::tail_region_bytes(streams, n_full) } else { 0 };
            let full_min = chunk.div_ceil(crate::paged::KV_BLK).max(1);
            let host_cap_pages = ((host_mib << 20).saturating_sub(full_tail) / (n_full * f_pb)).max(full_min);
            (full_tbl * streams).min(host_cap_pages).min(65536)
        } else {
            chunk.div_ceil(crate::paged::KV_BLK).max(8)
        };
        let min_kv = swa_min_pages * n_swa * swa_pb
            + swa_tail_est
            + full_min_pages * n_full * full_pb
            + tables;
        pb.total_mib.map(|m| (m << 20) + tables).unwrap_or(min_kv)
    } else if paged {
        let sp = swa_tbl * streams;
        let fp = max_ctx.div_ceil(crate::paged::KV_BLK) * streams;
        let swa_tail_est = if swa_pb <= 36864 { crate::kivi::tail_region_bytes(streams, n_swa) } else { 0 };
        n_swa * sp * swa_pb + swa_tail_est + n_full * fp * full_pb + crate::paged::table_bytes(sp, fp)
    } else {
        (n_swa * 2 * NKV * max_ctx.min(EXT) * HD * kvb) + (n_full * 2 * NKV * max_ctx * HD * kvb)
    };
    // pbuf (~76 MiB) + decode arena + conv state (~4.2 MiB/stream) + compact BatchDec
    // (~3.0 MiB/slice + <=26 MiB shared logits chunk) + SpecScratch (~4.2 MiB/stream) + BArena/xq
    // (+ 128 MiB ROCm/KFD allocator cushion in page-budgeted mode, matching Engine::load_with_opts).
    let bdec_slots = if streams <= MVB_MAX_NT {
        streams.max(crate::specdec::SPEC_MAX_VERIFY) * 2
    } else {
        streams
    };
    let bdec_mib = bdec_slots * 3 + 28;
    let cushion_mib = if page_budget.is_some() { 128 } else { 0 };
    let act = (112 + 9 * streams.max(1) + bdec_mib + cushion_mib) << 20;
    let batch = chunk * 424 * 1024;
    let reserve: usize = std::env::var("INK_VRAM_RESERVE").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 30);
    let budget = free.saturating_sub(kv + act + batch + reserve + extra_reserve_bytes);
    let _ = (N_PHYS, LOOP_START, LOOP_END, E);
    let host_note = if full_host { ", full KV on host" } else { "" };
    eprintln!("[inkling] VRAM: {:.2} GiB free, {:.2} GiB K/V ({max_ctx} ctx{host_note}), {:.2} GiB weights budget",
              free as f64 / (1u64 << 30) as f64, kv as f64 / (1u64 << 30) as f64, budget as f64 / (1u64 << 30) as f64);
    budget
}

// ------------------------------------------------------------------------------------- encoder

#[derive(Clone, Copy)]
struct Bind { ptr: *mut c_void, buf: *const Buf }

pub struct Enc {
    stream: Stream,
    binds: RefCell<[Option<Bind>; 12]>,
    pso: Cell<Option<Pso>>,
    stage: std::rc::Rc<Stage>,
    slot: usize,
}

impl Enc {
    pub fn new(cb: &CmdBuf) -> Enc {
        Enc { stream: cb.stream, binds: RefCell::new([None; 12]), pso: Cell::new(None), stage: cb.stage.clone(), slot: cb.stage_slot }
    }
    pub fn pso(&self, p: &Pso) { self.pso.set(Some(*p)); }
    /// release an argument slot a one-off dispatch bound (the slot stays bound for every later dispatch
    /// in the same encoder, and they would get an argument they do not declare)
    pub fn unbind(&self, idx: usize) { self.binds.borrow_mut()[idx] = None; }
    pub fn buf(&self, b: &Buf, off: usize, idx: usize) {
        let ptr = unsafe { (b.dev_ptr() as *mut u8).add(off) } as *mut c_void;
        self.binds.borrow_mut()[idx] = Some(Bind { ptr, buf: b as *const Buf });
    }
    fn stage_blob(&self, src: *const u8, len: usize) -> *mut c_void {
        assert!(len <= self.slot, "inline kernel argument of {len} bytes exceeds the {}-byte staging slot", self.slot);
        let mut used = self.stage.used.get();
        if used >= self.stage.slots {
            // Stage slots are shared between `main_stream` and `pf_stream`; ALWAYS synchronize
            // every active stream before wrapping back to slot 0 so no in-flight kernel can have
            // its inline argument struct overwritten!
            unsafe { chk(hipStreamSynchronize(self.stage.main_stream), "stage sync(main)") };
            if self.stage.pf_active.get() {
                unsafe { chk(hipStreamSynchronize(self.stage.pf_stream), "stage sync(pf)") };
                self.stage.pf_active.set(false);
            }
            if self.stage.w_active.get() {
                unsafe { chk(hipStreamSynchronize(self.stage.w_stream), "stage sync(w)") };
                self.stage.w_active.set(false);
            }
            used = 0;
        }
        self.stage.used.set(used + 1);
        let dst = unsafe { (self.stage.ptr as *mut u8).add(used * self.slot) };
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        dst as *mut c_void
    }
    /// Record a GPU-side event on this encoder's stream (zero host sync).
    pub fn record_event(&self, ev: &HipEvent) {
        unsafe { chk(hipEventRecord(ev.raw, self.stream), "hipEventRecord") };
    }
    /// Make this encoder's stream wait on a GPU-side event recorded on another stream (zero host sync).
    pub fn wait_event(&self, ev: &HipEvent) {
        unsafe { chk(hipStreamWaitEvent(self.stream, ev.raw, 0), "hipStreamWaitEvent") };
    }
    pub fn bytes<T>(&self, v: &T, idx: usize) {
        let p = self.stage_blob(v as *const T as *const u8, std::mem::size_of::<T>());
        self.binds.borrow_mut()[idx] = Some(Bind { ptr: p, buf: null_mut() });
    }
    pub fn bytes_slice<T>(&self, v: &[T], idx: usize) {
        let len = std::mem::size_of_val(v);
        let p = self.stage_blob(v.as_ptr() as *const u8, len);
        self.binds.borrow_mut()[idx] = Some(Bind { ptr: p, buf: null_mut() });
    }
    /// stream-ordered launches need no explicit barrier
    pub fn barrier(&self) {}

    fn launch(&self, grid: (usize, usize, usize), tg: usize) {
        let Some(p) = self.pso.get() else { panic!("dispatch without a pipeline state") };
        let binds = self.binds.borrow();
        let n = binds.iter().rposition(|b| b.is_some()).map(|i| i + 1).unwrap_or(0);
        let mut ptrs: [*mut c_void; 12] = [null_mut(); 12];
        let mut args: [*mut c_void; 12] = [null_mut(); 12];
        for i in 0..n {
            match &binds[i] {
                Some(b) => {
                    if !b.buf.is_null() {
                        unsafe { (*b.buf).upload_if_dirty(); }
                    }
                    ptrs[i] = b.ptr;
                }
                None => panic!("kernel argument slot {i} is not bound"),
            }
        }
        for i in 0..n {
            args[i] = (&mut ptrs[i]) as *mut *mut c_void as *mut c_void;
        }
        if CHECK.with(|c| c.get()) { eprintln!("[launch] {} grid {:?}", name_of(p.f), grid); }
        let e = unsafe {
            hipModuleLaunchKernel(p.f, grid.0 as u32, grid.1 as u32, grid.2 as u32, tg as u32, 1, 1, 0, self.stream,
                                  args.as_mut_ptr(), null_mut())
        };
        chk(e, "hipModuleLaunchKernel");
        if CHECK.with(|c| c.get()) {
            // INK_CHECK: turn a faulting kernel into an immediate, named error instead of a poisoned queue
            let s = unsafe { hipStreamSynchronize(self.stream) };
            if s != 0 {
                let msg = unsafe { std::ffi::CStr::from_ptr(hipGetErrorString(s)) }.to_string_lossy().into_owned();
                panic!("kernel {} failed: {msg} (grid {:?}, block {tg})", name_of(p.f), grid);
            }
        }
        for b in binds.iter().flatten() {
            if !b.buf.is_null() { unsafe { (*b.buf).dirty_down.set(true); } }
        }
    }

    pub fn dispatch(&self, grid: (usize, usize, usize), tg: usize) {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 { return; }
        self.launch(grid, tg);
    }

    pub fn end(self) {}
}
