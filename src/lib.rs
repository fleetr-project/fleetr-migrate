//! Live migration of Pods: volume pre-copy, readiness-linked moves, checkpoint/restore PoC (Phase 2/3).
//!
//! This crate holds the sans-IO planners for migration stages 1
//! (volume pre-copy with a fenced cutover) and 2 (readiness-linked move),
//! the stage-1 copy executor adapter over fleetr-volume dirty tracking,
//! the writer-epoch fencing gate that rejects stale-epoch writes after
//! a fence, the durable file store that persists the executor's dedupe
//! snapshot across restarts, the measurement tracker that derives
//! stage-1/stage-2 tuning from observed copy rounds and connection
//! lifetimes, the durable file store that persists its snapshot
//! across restarts, the drain adapter that feeds stage-2 connection
//! lifetimes into that tracker (with its own snapshot of open
//! connections and anomaly counters, so an interrupted drain
//! resumes after a restart),
//! plus the checkpoint/restore orchestration that composes pre-copy,
//! checkpoint, transfer, restore, readiness-linked endpoint switch, and
//! source teardown with rollback before cutover. See
//! `docs/live-migration.md` for the design and failure semantics.

pub mod drain;
pub mod epoch;
pub mod executor;
pub mod executor_store;
pub mod measurement;
pub mod measurement_store;
pub mod migration;
pub mod orchestration;

pub use drain::{
    ConnectionClosed, ConnectionOpened, DrainSnapshot, DrainSnapshotError, DrainTracker,
    MAX_DRAIN_SNAPSHOT_BYTES, MAX_DRAIN_SNAPSHOT_OPEN_CONNECTIONS,
};
pub use epoch::{EpochGateError, WriteRejection, WriterEpochGate, WriterEpochSnapshot};
pub use executor::{
    BatchOutcome, BatchedCopy, CopyBatch, CopyDisposition, CopyError, CopyOutcome, CopyStep,
    ExecutorSnapshotError, Stage1CopyExecutor, DEFAULT_BATCH_EXTENTS, MAX_EXECUTOR_SNAPSHOT_BYTES,
};
pub use executor_store::{ExecutorSnapshotStore, ExecutorStoreError};
pub use measurement::{
    CopyRoundSample, MeasurementSnapshotError, MeasurementTracker, MAX_MEASUREMENT_SNAPSHOT_BYTES,
};
pub use measurement_store::{MeasurementSnapshotStore, MeasurementStoreError};
pub use migration::{
    AbortReason, Stage1Command, Stage1Config, Stage1Event, Stage1Measurements, Stage1Migration,
    Stage2Command, Stage2Config, Stage2Event, Stage2Migration, Stage2State, Writer,
};
pub use orchestration::{
    precheck, Arch, MigrationOrchestration, NodeProfile, OrchestrationAbort, OrchestrationCommand,
    OrchestrationEvent, OrchestrationState, PrecheckError,
};
