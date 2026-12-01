//! Weight placement for the ROCm port.
//!
//! `Inkling-2-Mini-Q4_K_M.gguf` is 16.2 GiB of weights and the reference card here has 16 GiB, so
//! the weights do not all fit in VRAM. The MoE experts are 94% of the file and only 8 of 128 are
//! read per token, which makes them the cheap thing to tier: whatever does not fit is placed in
//! host-pinned memory (PCIe) instead of device memory. Non-expert tensors (attention, embeddings,
//! lm_head: ~1 GiB) always stay on the device, experts fill the rest greedily from the last layer
//! backwards, and the overflow tensors are read over PCIe.
//!
//! `QW.off` therefore means one of two things after `plan()`/`install()` (see `engine::qw`):
//!   * non-expert tensor:  byte offset into the single device weight buffer (`Engine::w`)
//!   * expert tensor:      absolute address of the tensor (device or host), which is why the MoE
//!                         kernels add no base pointer to it (see hip/gen.py `PATCHES`).

use crate::gguf::Gguf;
use std::collections::HashMap;
use std::sync::RwLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier { Device, Host }

#[derive(Debug)]
pub struct Tensor {
    pub name: String,
    pub file_off: u64,
    pub bytes: u64,
    pub off: u64,      // compacted offset inside its region
    pub tier: Tier,
    pub expert: bool,
}

pub struct Weights {
    pub tensors: Vec<Tensor>,
    pub by_name: HashMap<String, usize>,
    pub dev_bytes: usize,
    pub host_bytes: usize,
    pub dev_base: u64,
    pub host_base: u64,
}

static PLACED: RwLock<Option<Weights>> = RwLock::new(None);

fn is_expert(name: &str) -> bool { name.contains("_exps") }

fn layer_of(name: &str) -> u32 {
    name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse().ok()).unwrap_or(0)
}

/// Decide where every tensor lives. `budget` is the number of bytes available for weights.
pub fn plan(g: &Gguf, budget: usize) -> Weights {
    let mut ts: Vec<Tensor> = g.tensors.values().map(|t| Tensor {
        name: t.name.clone(), file_off: t.file_off, bytes: t.nbytes, off: 0,
        tier: Tier::Device, expert: is_expert(&t.name),
    }).collect();
    // non-experts first (they must be resident), then experts from the last layer backwards so the
    // overflow is concentrated in as few layers as possible
    ts.sort_by(|a, b| {
        (a.expert, if a.expert { u32::MAX - layer_of(&a.name) } else { 0 }, &a.name)
            .cmp(&(b.expert, if b.expert { u32::MAX - layer_of(&b.name) } else { 0 }, &b.name))
    });
    let (mut dev, mut host) = (0usize, 0usize);
    for t in ts.iter_mut() {
        let n = ((t.bytes as usize) + 255) / 256 * 256;
        if dev + n <= budget || !t.expert {
            t.tier = Tier::Device;
            t.off = dev as u64;
            dev += n;
        } else {
            t.tier = Tier::Host;
            t.off = host as u64;
            host += n;
        }
    }
    assert!(dev <= budget || ts.iter().filter(|t| t.tier == Tier::Device && t.expert).count() == 0,
            "non-expert weights alone ({} MiB) exceed the device budget ({} MiB)", dev >> 20, budget >> 20);
    let mut by_name = HashMap::new();
    for (i, t) in ts.iter().enumerate() { by_name.insert(t.name.clone(), i); }
    Weights { tensors: ts, by_name, dev_bytes: dev, host_bytes: host, dev_base: 0, host_base: 0 }
}

impl Weights {
    /// record the buffers the weights were copied into (called by the loader)
    pub fn install(&mut self, dev_base: u64, host_base: u64) {
        self.dev_base = dev_base;
        self.host_base = host_base;
    }
    pub fn summary(&self) -> (usize, usize, usize, usize) {
        let nhost = self.tensors.iter().filter(|t| t.tier == Tier::Host).count();
        (self.dev_bytes, self.host_bytes, nhost, self.tensors.len())
    }
}

/// hand the plan to `engine::qw` (replaces any prior Engine's placement so loading a second Engine
/// in the same process does not inherit freed device/host base addresses from the first Engine)
pub fn set_plan(w: Weights) { *PLACED.write().unwrap() = Some(w); }

/// address of a tensor as the kernels see it (`None` before the plan is installed: Metal path)
pub fn offset_of(name: &str) -> Option<u64> {
    let guard = PLACED.read().unwrap();
    let w = guard.as_ref()?;
    let i = *w.by_name.get(name)?;
    let t = &w.tensors[i];
    Some(match t.tier {
        Tier::Device if t.expert => w.dev_base + t.off,
        Tier::Host => w.host_base + t.off,
        Tier::Device => t.off,
    })
}

pub fn stats() -> Option<(usize, usize, usize, usize)> {
    PLACED.read().unwrap().as_ref().map(|w| w.summary())
}
