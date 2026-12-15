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

/// `token_embd.weight` (469 MiB) is only read as 1..8 sparse rows/step (`+2.3 us/step` over PCIe),
/// so placing it in pinned mapped host RAM frees 469 MiB VRAM (+24K KIVI tokens) at ~0% tok/s cost.
/// Set `INK_DEVICE_EMBD=1` to force it back onto device VRAM.
fn is_host_always(name: &str) -> bool {
    name == "token_embd.weight" && std::env::var("INK_DEVICE_EMBD").map_or(true, |v| v == "0")
}

fn layer_of(name: &str) -> u32 {
    name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse().ok()).unwrap_or(0)
}

/// Spaced outer-layer spill order (`5` stem, `18` tail, `0` stem, ...):
/// - 1 spilled layer (`[5]`): pure stem (1x/step under `--loop-cd`), fits permanently in the 1-slot
///   ring with zero steady-state DMA.
/// - 2 spilled layers (`[5, 18]`): optimal `B = 64` layout! `L5 -> L18` is hidden behind all 36
///   VRAM-resident loop layers (~55-75 ms, 0 stall), `L18` stays cached in slot 0 across contrast
///   and real tails (`wrap_next_step = !in_cd_tail`, zero double-DMA!), and `Real L18 -> next L5`
///   is hidden behind 10 outer layers (`L19..23` + `L0..4`) + `lm_head` (~25-35 ms).
/// - 3..4 spilled layers (`[5, 18, 0]`, `[5, 18, 0, 2]`): keeps at most 1 tail layer spilled so
///   `L18` never double-DMAs under `--loop-cd`.
/// - 5..8 spilled layers (`[5, 18, 0, 2, 22, 4, 1, 3]`): exhausts all 6 stem layers (1x/step)
///   before spilling a 3rd tail layer (`L19`, 2x/step under `--loop-cd`), keeping `<= 2` tail
///   layers resident across contrast and real tails on the 2-slot ring (zero tail double-DMA!).
pub const OUTER_SPILL_ORDER: [usize; 12] = [5, 18, 0, 2, 22, 4, 1, 3, 19, 23, 20, 21];

/// Higher return value = earlier spill to Host RAM (placed later in the greedy Device fill).
fn outer_spill_rank(layer: usize) -> u32 {
    match OUTER_SPILL_ORDER.iter().position(|&l| l == layer) {
        // First to spill (pos 0 = L5) gets largest key so it lands at the tail of `ts`.
        Some(pos) => (OUTER_SPILL_ORDER.len() - pos) as u32,
        None => 0,
    }
}

/// Execution-count priority for expert placement on `inkling2_loop`:
/// - Non-expert tensors always stay on `Device` (priority 0).
/// - Loop-core layers (`LOOP_START..LOOP_END` = `6..18`) execute `N_PASS = 3` times per token, so
///   they are pinned to `Device` ahead of 1x stem (`0..6`) and tail (`18..24`) layers (priority 1).
/// - 1x stem/tail layers spill first (priority 2) in interleaved Tail/Stem order (`OUTER_SPILL_ORDER`),
///   grouped by layer (`gu` + `dn` stay paired so both `WeightStream` and `CpuMoe` handle whole layers).
fn expert_tier_key(name: &str, expert: bool) -> (u8, u32, &str) {
    if !expert {
        return (0, 0, name);
    }
    let l = layer_of(name) as usize;
    let in_loop = l >= crate::engine::LOOP_START && l < crate::engine::LOOP_END;
    if in_loop {
        (1, u32::MAX - l as u32, name)
    } else {
        (2, outer_spill_rank(l), name)
    }
}

/// Decide where every tensor lives. `budget` is the number of bytes available for weights.
pub fn plan(g: &Gguf, budget: usize) -> Weights {
    plan_with_spill(g, budget, 0)
}

/// Same as `plan`, optionally forcing at least `min_outer_spill` outer MoE layers (from
/// `OUTER_SPILL_ORDER`) into pinned Host RAM for async SDMA weight streaming (`--weight-stream-layers`).
pub fn plan_with_spill(g: &Gguf, budget: usize, min_outer_spill: usize) -> Weights {
    let mut ts: Vec<Tensor> = g.tensors.values().map(|t| Tensor {
        name: t.name.clone(), file_off: t.file_off, bytes: t.nbytes, off: 0,
        tier: Tier::Device, expert: is_expert(&t.name),
    }).collect();
    ts.sort_by(|a, b| expert_tier_key(&a.name, a.expert).cmp(&expert_tier_key(&b.name, b.expert)));
    let forced: &[usize] = &OUTER_SPILL_ORDER[..min_outer_spill.min(OUTER_SPILL_ORDER.len())];
    let (mut dev, mut host) = (0usize, 0usize);
    for t in ts.iter_mut() {
        let n = ((t.bytes as usize) + 255) / 256 * 256;
        let force_host = t.expert && forced.contains(&(layer_of(&t.name) as usize));
        if is_host_always(&t.name) || force_host {
            t.tier = Tier::Host;
            t.off = host as u64;
            host += n;
        } else if dev + n <= budget || !t.expert {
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
    /// Count distinct outer MoE layers (`0..LOOP_START` or `LOOP_END..N_PHYS`) that have at least
    /// one expert tensor (`gu` or `dn`) placed in `Tier::Host`, and return `(n_layers, max_gu_bytes, max_dn_bytes)`.
    pub fn outer_host_moe_stats(&self) -> (usize, usize, usize) {
        let mut seen = [false; crate::engine::N_PHYS];
        let (mut max_gu, mut max_dn) = (0usize, 0usize);
        for t in &self.tensors {
            if !t.expert || t.tier != Tier::Host { continue; }
            let l = layer_of(&t.name) as usize;
            if l >= crate::engine::LOOP_START && l < crate::engine::LOOP_END { continue; }
            if l < seen.len() { seen[l] = true; }
            if t.name.contains("gate_up") { max_gu = max_gu.max(t.bytes as usize); }
            else if t.name.contains("down") { max_dn = max_dn.max(t.bytes as usize); }
        }
        (seen.iter().filter(|&&b| b).count(), max_gu, max_dn)
    }
}

/// hand the plan to `engine::qw` (replaces any prior Engine's placement so loading a second Engine
/// in the same process does not inherit freed device/host base addresses from the first Engine)
pub fn set_plan(w: Weights) { *PLACED.write().unwrap() = Some(w); }

/// address of a tensor as the kernels see it (`None` before the plan is installed: the tensor's
/// offset in the mapped file is used)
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

/// whether a tensor was placed in the pinned mapped host arena (`Engine::whost`)
pub fn is_host(name: &str) -> bool {
    let guard = PLACED.read().unwrap();
    let Some(w) = guard.as_ref() else { return false };
    w.by_name.get(name).is_some_and(|&i| w.tensors[i].tier == Tier::Host)
}

/// relative byte offset of a host-tiered tensor inside `Engine::whost`
pub fn host_offset_of(name: &str) -> Option<u64> {
    let guard = PLACED.read().unwrap();
    let w = guard.as_ref()?;
    let i = *w.by_name.get(name)?;
    let t = &w.tensors[i];
    (t.tier == Tier::Host).then_some(t.off)
}

pub fn stats() -> Option<(usize, usize, usize, usize)> {
    PLACED.read().unwrap().as_ref().map(|w| w.summary())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loop_core_experts_pin_ahead_of_stem_and_tail() {
        let mut names = vec![
            ("token_embd.weight", false),
            ("blk.0.ffn_gate_up_exps.weight", true),
            ("blk.4.ffn_down_exps.weight", true),
            ("blk.6.ffn_gate_up_exps.weight", true),
            ("blk.17.ffn_down_exps.weight", true),
            ("blk.18.ffn_gate_up_exps.weight", true),
            ("blk.21.ffn_down_exps.weight", true),
        ];
        names.sort_by(|a, b| expert_tier_key(a.0, a.1).cmp(&expert_tier_key(b.0, b.1)));
        let ordered: Vec<&str> = names.into_iter().map(|(n, _)| n).collect();
        // Non-expert first, then 3x loop core (17, 6), then outer layers in reverse OUTER_SPILL_ORDER
        // (L21/L4 stay resident longest; L0 spills 3rd behind L18/L5; L18 spills ahead of L0).
        assert_eq!(ordered[0], "token_embd.weight");
        assert_eq!(ordered[1], "blk.17.ffn_down_exps.weight");
        assert_eq!(ordered[2], "blk.6.ffn_gate_up_exps.weight");
        assert_eq!(ordered[3], "blk.21.ffn_down_exps.weight");
        assert_eq!(ordered[4], "blk.4.ffn_down_exps.weight");
        assert_eq!(ordered[5], "blk.0.ffn_gate_up_exps.weight");
        assert_eq!(ordered[6], "blk.18.ffn_gate_up_exps.weight");
        assert!(is_host_always("token_embd.weight"));
        assert!(!is_host_always("output.weight"));
    }
}
