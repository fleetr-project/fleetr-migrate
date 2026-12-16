//! Live migration of Pods: volume pre-copy, readiness-linked moves, checkpoint/restore PoC (Phase 2/3).
//!
//! This crate currently holds the sans-IO planners for migration stages 1
//! (volume pre-copy with a fenced cutover) and 2 (readiness-linked move);
//! see `docs/live-migration.md` for the design, failure semantics, and the
//! child-Issue breakdown. Stage 3 (checkpoint/restore) is Phase 3 and out
//! of scope here.

pub mod migration;

pub use migration::{
    AbortReason, Stage1Command, Stage1Config, Stage1Event, Stage1Migration, Stage1State,
    Stage2Command, Stage2Config, Stage2Event, Stage2Migration, Stage2State, Writer,
};
