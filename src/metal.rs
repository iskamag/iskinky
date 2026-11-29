//! ROCm port: `metal` is now a thin alias for the HIP backend so the engine's `crate::metal::*`
//! imports keep working. The Metal implementation lives upstream (erisinky@4be5bed).

pub use crate::hip::*;
