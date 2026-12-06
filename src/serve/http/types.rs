//! Shared HTTP state and scheduler command envelopes.

use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;
use std::sync::{mpsc, Arc};
use crate::kv_native::Step;
use crate::specdec::SpecCfg;
use super::super::scheduler::ThinkingBudget;
use super::super::{KvServeOpts, ServeReq, ServeStats, SeqOutcome};

#[derive(Clone)]
pub struct ServeHttpCfg {
    pub port: u16,
    pub max_batch: usize,
    pub default_temp: f32,
    pub default_top_k: usize,
    pub default_top_p: f32,
    pub default_effort: String,
    pub default_system: String,
    pub base_seed: u64,
    pub prefix_sharing: bool,
    pub chunk_reuse: bool,
    pub chunk_swa_replay: usize,
    pub host_cache_mib: usize,
    pub ikv_paths: Vec<String>,
    pub cpu_offload: bool,
    pub spec: SpecCfg,
    pub model_id: String,
    pub vision: Option<Arc<crate::vision::VisionEncoder>>,
}

/// Typed command error carrying the HTTP status line so each route reports the exact failure class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CmdErr {
    pub status: &'static str,
    pub message: String,
}

impl CmdErr {
    pub fn bad(message: impl Into<String>) -> Self {
        Self { status: "400 Bad Request", message: message.into() }
    }
    pub fn not_found(message: impl Into<String>) -> Self {
        Self { status: "404 Not Found", message: message.into() }
    }
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self { status: "503 Service Unavailable", message: message.into() }
    }
}

pub enum ClientMsg {
    Token(u32),
    Done(SeqOutcome),
    /// The request was admitted but the scheduler could not serve it (insufficient KV capacity).
    /// Distinct from `Error` (a rejected request) because the caller may retry successfully later.
    Unavailable(String),
    Error(String),
}

pub struct IncomingReq {
    pub(super) req: ServeReq,
    pub(super) thinking_budget: Option<ThinkingBudget>,
    pub(super) embd_overrides: Vec<(usize, Vec<f32>)>,
    pub(super) tx: mpsc::Sender<ClientMsg>,
    pub(super) cancel_flag: Arc<AtomicBool>,
}

pub enum BusCmd {
    Publish {
        tokens: Vec<u32>,
        embd: Vec<(usize, Vec<f32>)>,
        encoder_fp: String,
        sender: String,
        summary: String,
        ttl: u64,
        mode: String,
        seam: bool,
        tx: mpsc::Sender<Result<String, CmdErr>>,
    },
    Release { id: u64, tx: mpsc::Sender<Result<String, CmdErr>> },
    Demote { id: u64, tier: crate::kv_native::Tier, tx: mpsc::Sender<Result<String, CmdErr>> },
    Info { id: u64, tx: mpsc::Sender<Result<String, CmdErr>> },
    List { tx: mpsc::Sender<Result<String, CmdErr>> },
}

pub enum KvCmd {
    Serve {
        steps: Vec<Step>,
        opts: KvServeOpts,
        tx: mpsc::Sender<ClientMsg>,
        cancel_flag: Arc<AtomicBool>,
    },
    Forget {
        id: u64,
        at: usize,
        remove: usize,
        tx: mpsc::Sender<Result<String, CmdErr>>,
    },
}

pub enum IkvCmd {
    Mount {
        path: String,
        start_tok: Option<usize>,
        end_tok: Option<usize>,
        tx: mpsc::Sender<Result<String, CmdErr>>,
    },
    Pack {
        text: String,
        label: String,
        bos_sink: usize,
        out_path: String,
        mount: bool,
        tx: mpsc::Sender<Result<String, CmdErr>>,
    },
}

pub struct HttpShared {
    pub(super) incoming: VecDeque<IncomingReq>,
    pub(super) ikv_cmds: VecDeque<IkvCmd>,
    pub(super) bus_cmds: VecDeque<BusCmd>,
    pub(super) kv_cmds: VecDeque<KvCmd>,
    pub(super) stats: ServeStats,
    pub(super) bus_stats: crate::shared_kv::KvStats,
    pub(super) max_ctx: usize,
    pub(super) max_full_toks: usize,
    pub(super) streams: usize,
    pub(super) kv8: bool,
    pub(super) kv4: bool,
    pub(super) kv4_swa: bool,
    pub(super) kv_fmt: &'static str,
    pub(super) kv_host: bool,
    pub(super) swa_window: usize,
    pub(super) loop_cd: f32,
}
