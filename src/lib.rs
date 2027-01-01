//! Live migration of Pods: volume pre-copy, readiness-linked moves, checkpoint/restore PoC (Phase 2/3).
//!
//! This crate holds the sans-IO planners for migration stages 1
//! (volume pre-copy with a fenced cutover) and 2 (readiness-linked move),
//! the stage-1 copy executor adapter over fleetr-volume dirty tracking,
//! plus the checkpoint/restore orchestration that composes pre-copy,
//! checkpoint, transfer, restore, readiness-linked endpoint switch, and
//! source teardown with rollback before cutover. See
//! `docs/live-migration.md` for the design and failure semantics.

pub mod executor;
pub mod migration;
pub mod orchestration;

pub use executor::{
    BatchOutcome, BatchedCopy, CopyBatch, CopyDisposition, CopyError, CopyOutcome, CopyStep,
    ExecutorSnapshotError, PreparedCopy, Stage1CopyExecutor, DEFAULT_BATCH_EXTENTS,
    MAX_EXECUTOR_SNAPSHOT_BYTES, MAX_ONE_CALL_EXTENTS,
};
pub use migration::{
    AbortReason, Stage1Command, Stage1Config, Stage1Event, Stage1Migration, Stage1State,
    Stage2Command, Stage2Config, Stage2Event, Stage2Migration, Stage2State, Writer,
};
pub use orchestration::{
    precheck, Arch, MigrationOrchestration, NodeProfile, OrchestrationAbort, OrchestrationCommand,
    OrchestrationEvent, OrchestrationState, PrecheckError,
};
