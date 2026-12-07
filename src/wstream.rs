//! Asynchronous double-buffered outer-layer MoE weight streaming over HIP SDMA (`w_stream`).
//!
//! On `inkling2_loop`, the 12 loop-core layers (`6..18`) execute `N_PASS = 3` times per step
//! (36 VRAM-resident layer executions, ~45-65 ms of zero-PCIe compute at wide batch), while the
//! 12 outer stem (`0..6`) and tail (`18..24`) layers execute once per step. When high batch size
//! and long context (`B = 32..48, c = 32K`) require extra VRAM for SWA, Quest summaries, and the
//! hot-page cache, spilling 2..6 interleaved outer layers (`tier::OUTER_SPILL_ORDER`) to pinned
//! Host RAM and asynchronously staging them into a 1- or 2-slot VRAM ring over `Gpu::w_stream`
//! hides PCIe Gen4 DMA behind loop-core and outer-layer compute, keeping MoE kernels running at
//! full HBM bandwidth with 0.00e0 bit-exactness.

use std::cell::Cell;
use std::ffi::c_void;

use crate::engine::{LOOP_END, LOOP_START, N_PHYS};
use crate::metal::{Buf, Enc, Gpu, HipEvent};

#[derive(Clone, Copy, Debug)]
pub struct StreamLayerInfo {
    pub layer: usize,
    pub gu_host_ptr: Option<*const c_void>,
    pub gu_bytes: usize,
    pub dn_host_ptr: Option<*const c_void>,
    pub dn_bytes: usize,
}

// Pointers refer to the immutable pinned `Engine::whost` allocation that outlives `WeightStream`.
unsafe impl Send for StreamLayerInfo {}
unsafe impl Sync for StreamLayerInfo {}

pub struct WeightStreamSlot {
    pub gu_buf: Buf,
    pub dn_buf: Buf,
    pub ev_ready: HipEvent,
    pub ev_done: HipEvent,
    pub resident: Cell<Option<usize>>,
    pub used_once: Cell<bool>,
}

pub struct WeightStream {
    pub slots: Vec<WeightStreamSlot>,
    pub order: Vec<StreamLayerInfo>,
    by_layer: [Option<usize>; N_PHYS],
    next_slot: Cell<usize>,
    pub vram_bytes: usize,
    pub dma_bytes: Cell<u64>,
    pub dma_copies: Cell<u64>,
    pub cache_hits: Cell<u64>,
}

impl WeightStream {
    /// Recommended staging slot count for `n_offloaded` outer layers (`1` slot for 1..=4 spaced
    /// layers so we don't spend 526 MiB VRAM on a 2nd ring slot and cascade an extra layer spill;
    /// `2` slots for >= 5 layers where layers become adjacent; overridable via `INK_WEIGHT_STREAM_SLOTS`).
    pub fn choose_slots(n_offloaded: usize) -> usize {
        if n_offloaded == 0 {
            return 0;
        }
        if let Ok(v) = std::env::var("INK_WEIGHT_STREAM_SLOTS") {
            if let Ok(n) = v.parse::<usize>() {
                return n.clamp(1, 2);
            }
        }
        if n_offloaded >= 5 { 2 } else { 1 }
    }

    /// Build a weight-streaming staging ring for all host-tiered outer MoE layers (`order` sorted
    /// in ascending physical layer execution order `0..LOOP_START`, `LOOP_END..N_PHYS`).
    pub fn new(gpu: &Gpu, mut order: Vec<StreamLayerInfo>, n_slots: usize) -> Option<Self> {
        order.retain(|info| {
            (info.layer < LOOP_START || info.layer >= LOOP_END)
                && (info.gu_host_ptr.is_some() || info.dn_host_ptr.is_some())
        });
        if order.is_empty() || n_slots == 0 {
            return None;
        }
        order.sort_by_key(|info| info.layer);
        let max_gu = order.iter().map(|i| i.gu_bytes).max().unwrap_or(0);
        let max_dn = order.iter().map(|i| i.dn_bytes).max().unwrap_or(0);
        let n_slots = n_slots.clamp(1, 2);
        let mut slots = Vec::with_capacity(n_slots);
        let mut vram_bytes = 0usize;
        for _ in 0..n_slots {
            let gu_buf = gpu.buffer(max_gu.max(16));
            let dn_buf = gpu.buffer(max_dn.max(16));
            vram_bytes += gu_buf.length() + dn_buf.length();
            slots.push(WeightStreamSlot {
                gu_buf,
                dn_buf,
                ev_ready: gpu.new_event(),
                ev_done: gpu.new_event(),
                resident: Cell::new(None),
                used_once: Cell::new(false),
            });
        }
        let mut by_layer = [None; N_PHYS];
        for (idx, info) in order.iter().enumerate() {
            by_layer[info.layer] = Some(idx);
        }
        let layers_list: Vec<usize> = order.iter().map(|i| i.layer).collect();
        eprintln!(
            "[inkling] weight-stream: {} outer MoE layer(s) {:?} -> {}-slot VRAM ring ({:.1} MiB, async SDMA w_stream)",
            order.len(),
            layers_list,
            n_slots,
            vram_bytes as f64 / (1u64 << 20) as f64,
        );
        Some(Self {
            slots,
            order,
            by_layer,
            next_slot: Cell::new(0),
            vram_bytes,
            dma_bytes: Cell::new(0),
            dma_copies: Cell::new(0),
            cache_hits: Cell::new(0),
        })
    }

    #[inline]
    pub fn handles(&self, ip: usize) -> bool {
        ip < N_PHYS && self.by_layer[ip].is_some()
    }

    /// Clear slot residency (must be called if `.qualia` mutates host-tiered weights in-place).
    pub fn invalidate(&self) {
        for s in &self.slots {
            s.resident.set(None);
        }
    }

    /// Telemetry: `(dma_bytes, dma_copies, cache_hits)`.
    pub fn stats(&self) -> (u64, u64, u64) {
        (self.dma_bytes.get(), self.dma_copies.get(), self.cache_hits.get())
    }

    /// Enqueue async SDMA H2D copy of `order[ord_idx]` into staging slot `slot_idx`.
    fn prefetch_slot(&self, gpu: &Gpu, slot_idx: usize, ord_idx: usize) {
        let slot = &self.slots[slot_idx];
        if slot.used_once.get() {
            gpu.w_wait_event(&slot.ev_done);
        }
        let info = &self.order[ord_idx];
        let mut bytes = 0usize;
        if let Some(src) = info.gu_host_ptr {
            gpu.memcpy_h2d_async_w(slot.gu_buf.dev_ptr(), src, info.gu_bytes);
            bytes += info.gu_bytes;
        }
        if let Some(src) = info.dn_host_ptr {
            gpu.memcpy_h2d_async_w(slot.dn_buf.dev_ptr(), src, info.dn_bytes);
            bytes += info.dn_bytes;
        }
        gpu.w_record_event(&slot.ev_ready);
        slot.resident.set(Some(info.layer));
        self.dma_bytes.set(self.dma_bytes.get() + bytes as u64);
        self.dma_copies.set(self.dma_copies.get() + 1);
    }

    /// Prime the first `min(n_slots, order.len())` offloaded outer layers at the start of a step
    /// (zero work if already pre-staged by the previous step's wrap-around prefetch!).
    pub fn begin_step(&self, gpu: &Gpu) {
        let ns = self.slots.len();
        let prime = ns.min(self.order.len());
        for k in 0..prime {
            let target = self.order[k].layer;
            if self.slots.iter().any(|s| s.resident.get() == Some(target)) {
                continue;
            }
            // Pick a slot not holding any of the `0..prime` initial layers.
            let mut chosen = None;
            for (si, s) in self.slots.iter().enumerate() {
                let keep = s.resident.get().is_some_and(|r| {
                    self.order[..prime].iter().any(|info| info.layer == r)
                });
                if !keep {
                    chosen = Some(si);
                    break;
                }
            }
            let si = chosen.unwrap_or_else(|| {
                let c = self.next_slot.get() % ns;
                self.next_slot.set(c + 1);
                c
            });
            self.prefetch_slot(gpu, si, k);
        }
    }

    /// Wait (GPU-side, zero host sync) for layer `ip`'s staged VRAM buffers and return
    /// `(slot_idx, gu_dev_addr_override, dn_dev_addr_override)`.
    pub fn acquire_layer(&self, gpu: &Gpu, e: &Enc, ip: usize) -> Option<(usize, Option<u64>, Option<u64>)> {
        let ord_idx = *self.by_layer.get(ip)?.as_ref()?;
        let ns = self.slots.len();
        let slot_idx = match self.slots.iter().position(|s| s.resident.get() == Some(ip)) {
            Some(si) => {
                self.cache_hits.set(self.cache_hits.get() + 1);
                si
            }
            None => {
                let si = self.next_slot.get() % ns;
                self.next_slot.set(si + 1);
                self.prefetch_slot(gpu, si, ord_idx);
                si
            }
        };
        let slot = &self.slots[slot_idx];
        e.wait_event(&slot.ev_ready);
        let info = &self.order[ord_idx];
        let gu_ovr = info.gu_host_ptr.map(|_| slot.gu_buf.dev_ptr() as u64);
        let dn_ovr = info.dn_host_ptr.map(|_| slot.dn_buf.dev_ptr() as u64);
        Some((slot_idx, gu_ovr, dn_ovr))
    }

    /// Record compute completion on `slot_idx` and immediately kick off the async SDMA prefetch
    /// for the lookahead layer `ord_idx + n_slots` (wrapping to next step's first stem layer when
    /// `wrap_next_step` is true so Tail + lm_head overlap Step `t+1`'s Stem DMA!).
    pub fn release_layer(&self, gpu: &Gpu, e: &Enc, ip: usize, slot_idx: usize, wrap_next_step: bool) {
        let Some(ord_idx) = self.by_layer[ip] else { return };
        let slot = &self.slots[slot_idx];
        e.record_event(&slot.ev_done);
        slot.used_once.set(true);

        let ns = self.slots.len();
        let k = self.order.len();
        if k <= ns {
            // All offloaded layers fit permanently in the staging ring!
            return;
        }
        let next = ord_idx + ns;
        let target_idx = if next < k {
            Some(next)
        } else if wrap_next_step {
            Some(next % k)
        } else {
            None
        };
        if let Some(ti) = target_idx {
            let target_layer = self.order[ti].layer;
            if !self.slots.iter().any(|s| s.resident.get() == Some(target_layer)) {
                self.prefetch_slot(gpu, slot_idx, ti);
            }
        }
    }
}

/// Pure-CPU schedule simulator for unit testing lookahead/wrap-around ring slot assignments.
#[cfg(test)]
fn simulate_ring_schedule(order: &[usize], n_slots: usize, steps: usize) -> Vec<(usize, usize, bool)> {
    // Returns `(layer, slot_idx, was_pre_staged)` for every layer execution across `steps`.
    let k = order.len();
    let mut resident: Vec<Option<usize>> = vec![None; n_slots];
    let mut events = Vec::new();
    for _ in 0..steps {
        let prime = n_slots.min(k);
        for i in 0..prime {
            let tgt = order[i];
            if !resident.contains(&Some(tgt)) {
                let si = resident.iter().position(|r| !r.is_some_and(|x| order[..prime].contains(&x))).unwrap_or(0);
                resident[si] = Some(tgt);
            }
        }
        for (ord_idx, &ip) in order.iter().enumerate() {
            let (si, hit) = match resident.iter().position(|&r| r == Some(ip)) {
                Some(s) => (s, true),
                None => {
                    resident[0] = Some(ip);
                    (0, false)
                }
            };
            events.push((ip, si, hit));
            if k > n_slots {
                let next = (ord_idx + n_slots) % k;
                let tgt = order[next];
                if !resident.contains(&Some(tgt)) {
                    resident[si] = Some(tgt);
                }
            }
        }
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_interleaved_layers_hit_100pct_prestaged_on_two_slot_ring() {
        // Execution order of spilled `[18, 0, 21, 3]` is `[0, 3, 18, 21]`.
        let evs = simulate_ring_schedule(&[0, 3, 18, 21], 2, 4);
        assert_eq!(evs.len(), 16);
        assert!(evs.iter().all(|&(_, _, hit)| hit), "every layer execution must find its weights pre-staged");
        // Verify alternating slots 0, 1, 0, 1 across layers 0, 3, 18, 21
        assert_eq!(evs[0].1, 0);
        assert_eq!(evs[1].1, 1);
        assert_eq!(evs[2].1, 0);
        assert_eq!(evs[3].1, 1);
    }

    #[test]
    fn two_interleaved_layers_hit_100pct_prestaged_on_one_slot_ring() {
        // Execution order of spilled `[18, 0]` is `[0, 18]`.
        let evs = simulate_ring_schedule(&[0, 18], 1, 4);
        assert_eq!(evs.len(), 8);
        assert!(evs.iter().all(|&(_, _, hit)| hit));
    }

    #[test]
    fn choose_slots_scales_with_layer_count() {
        assert_eq!(WeightStream::choose_slots(0), 0);
        if std::env::var_os("INK_WEIGHT_STREAM_SLOTS").is_none() {
            assert_eq!(WeightStream::choose_slots(1), 1);
            assert_eq!(WeightStream::choose_slots(2), 1);
            assert_eq!(WeightStream::choose_slots(3), 1);
            assert_eq!(WeightStream::choose_slots(4), 1);
            assert_eq!(WeightStream::choose_slots(5), 2);
        }
    }
}
