//! Stage-1 copy executor adapter over fleetr-volume dirty tracking.
//!
//! The planner in [`crate::migration`] emits
//! [`Stage1Command::CopyDelta`] / [`Stage1Command::CopyFinalDelta`] and
//! consumes [`Stage1Event::DeltaCopied`] /
//! [`Stage1Event::FinalDeltaCopied`]. This adapter is the copy half of the
//! executor contract in `docs/live-migration.md`:
//!
//! - A copy step snapshots the source generation, copies exactly the
//!   extents `dirty_since(copied_generation)` reports at that snapshot, and
//!   reports how many extents were dirtied after the snapshot (what a next
//!   round would still have to copy) in the planner's event shape.
//! - Steps are deduped: re-executing an already-acknowledged round or the
//!   final delta acknowledges without copying, so a delayed duplicate
//!   cannot overwrite a live target. Any delta step delivered after the
//!   final delta is likewise acknowledged without copying.
//! - Copies apply in snapshot-generation order: a prepared copy whose
//!   snapshot generation is older than the generation already applied to
//!   the target is acknowledged without overwriting newer extents.
//! - A copy is never applied over a target whose generation has moved past
//!   the executor's copied generation (a live or otherwise diverged
//!   target); that is an error, not an overwrite.
//! - Failures (a corrupt source extent, an extent-size mismatch, a diverged
//!   target) surface as [`CopyError`], which the caller maps to
//!   `Stage1Event::TargetFailed`. A failed step changes neither the target
//!   nor the executor's copied generation and is not marked completed, so
//!   it can be retried.
//!
//! Copying is batched: [`Stage1CopyExecutor::prepare_batched`] records
//! the dirty extents, [`BatchedCopy::next_batch`] reads them out of the
//! source a batch at a time, and [`Stage1CopyExecutor::apply_batch`]
//! installs each batch into the target, so a caller shipping extents
//! between Nodes gets the dedupe and stale-snapshot checks at apply
//! time, where delayed or reordered deliveries land.
//! [`Stage1CopyExecutor::execute_batched`] is the in-process form for a
//! source and target in the same process. Batches hold at most a
//! configured number of extents, so at most one batch of payloads is
//! materialised at a time, however large the dirty set. The safety
//! properties above hold at these points:
//!
//! - Preparing a batched copy first reads (and discards) every dirty
//!   extent, so a corrupt source extent fails the step before any batch
//!   is handed out and before the target is touched — an all-or-nothing
//!   failure point, at the cost of reading each dirty extent twice.
//!   Only extent ids are retained between batches, never payloads.
//! - Intermediate batches install payloads without moving the target
//!   generation or size; only the final batch moves them to the snapshot
//!   generation and marks the step completed. A failure mid-step (for
//!   example a source extent corrupted after preparation) therefore
//!   leaves the copied generation unchanged and the step uncompleted,
//!   and retrying the whole step after
//!   [`Stage1CopyExecutor::reset_batched`] re-copies every batch and
//!   converges to the same target contents. Batches must be applied in
//!   order; a re-delivered batch is acknowledged without re-copying, and
//!   only one batched step may be in flight at a time. The first applied
//!   batch pins the step's batch geometry (batch size and total extents):
//!   a batch from a re-prepare of the same step with a different batch
//!   size partitions the extents differently, so it is refused rather
//!   than interleaved, and the final batch must account for every
//!   extent before the step completes.
//! - Duplicate and stale steps acknowledge without copying, and every
//!   batch of a live step re-checks extent size and target divergence
//!   before installing. A duplicate or stale acknowledgement never disturbs a
//!   batched copy in flight (which may be a newer delivery of the same
//!   step): it neither clears the in-flight position nor marks the
//!   step completed, so the live copy's remaining batches still
//!   install.
//!
//! Executor state (copied generation, completed steps, and the
//! attached measurement tracker if any) serializes to a versioned,
//! deterministic snapshot ([`Stage1CopyExecutor::snapshot_state`])
//! and restores all-or-nothing
//! ([`Stage1CopyExecutor::restore_state`]), so a restarted executor
//! resumes dedupe and measurement tuning instead of restarting
//! either. Format v1 snapshots, which predate the tracker section,
//! still restore with no tracker. An in-flight batched copy
//! is deliberately not snapshotted and does not survive a restore: the
//! step restarts from its first batch. Resuming mid-step would trust
//! that the target still holds the intermediate batches' payloads,
//! which the executor cannot verify (intermediate batches move neither
//! the target generation nor any checksum it can check), so a target
//! that lost them would complete with extents silently missing;
//! restarting re-copies every batch, which converges to the same
//! contents exactly as after [`Stage1CopyExecutor::reset_batched`],
//! and the duplicate, stale-snapshot and target-divergence checks
//! still guard every re-delivered batch.
//!
//! An executor may own a [`MeasurementTracker`] (see
//! [`Stage1CopyExecutor::with_tracker`]): the timed entry points
//! ([`Stage1CopyExecutor::execute_batched_timed`],
//! [`Stage1CopyExecutor::apply_batch_timed`]) record one copy-round
//! sample per completed pre-copy round from what the executor already
//! observed, timed by caller-supplied logical milliseconds, so the
//! derived next [`Stage1Config`](crate::Stage1Config) is reachable
//! without the caller hand-recording rounds. Only a round that actually
//! applied records: a failed, aborted (prepared but never completed),
//! duplicate, or stale step records nothing, and neither does the final
//! delta (it is not a pre-copy round). The untimed entry points record
//! nothing, since they carry no round times.
//!
//! shortcut: the snapshot bytes now have a durable file store
//! ([`crate::executor_store::ExecutorSnapshotStore`], fleetr-migrate#27),
//! but no integration wiring picks a path or a save cadence yet, or
//! restores before handling copy commands after a restart; until
//! that wiring lands, dedupe still restarts empty in the deployed
//! binary (the target-divergence check still refuses to overwrite a
//! target that has moved on).

use std::collections::BTreeSet;
use std::fmt;

use fleetr_volume::extent::{Backend, Error as VolumeError, ExtentId, ExtentStore};

use crate::measurement::{CopyRoundSample, MeasurementSnapshotError, MeasurementTracker};
use crate::migration::{Stage1Command, Stage1Config, Stage1Event};

/// One copy step of a stage-1 migration: a pre-copy round, or the final
/// delta copied after the source writer is fenced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CopyStep {
    /// Pre-copy round `round` (planner rounds start at 1).
    Delta { round: u32 },
    /// The final delta after fencing.
    FinalDelta,
}

impl CopyStep {
    /// The copy step a planner command asks for, or `None` for commands
    /// that are not copies (fence, verify, start, ...).
    pub fn from_command(command: Stage1Command) -> Option<Self> {
        match command {
            Stage1Command::CopyDelta { round } => Some(CopyStep::Delta { round }),
            Stage1Command::CopyFinalDelta => Some(CopyStep::FinalDelta),
            _ => None,
        }
    }

    fn event(self, dirty_extents: u64) -> Stage1Event {
        match self {
            CopyStep::Delta { round } => Stage1Event::DeltaCopied {
                round,
                dirty_extents,
            },
            CopyStep::FinalDelta => Stage1Event::FinalDeltaCopied,
        }
    }
}

/// Default number of extents per batch in the batched copy path. At the
/// default 1 MiB extent size this bounds materialised payloads to about
/// 16 MiB per batch.
pub const DEFAULT_BATCH_EXTENTS: usize = 16;

/// A batched copy step being pulled from the source, one batch at a time.
///
/// Created by [`Stage1CopyExecutor::prepare_batched`]; the caller pulls
/// batches with [`Self::next_batch`] and applies each to the target with
/// [`Stage1CopyExecutor::apply_batch`] before pulling the next, so at most
/// one batch of payloads exists at a time. Only the dirty extent ids are
/// retained here.
///
/// A duplicate or stale step prepares to a single empty batch flagged as
/// such, without reading the source payloads at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchedCopy {
    step: CopyStep,
    snapshot_generation: u64,
    dirty_extents: u64,
    extent_size: u32,
    size: u64,
    ids: Vec<ExtentId>,
    batch_extents: usize,
    cursor: usize,
    duplicate: bool,
    stale: bool,
    exhausted: bool,
}

impl BatchedCopy {
    pub fn step(&self) -> CopyStep {
        self.step
    }

    /// Source generation this copy snapshots.
    pub fn snapshot_generation(&self) -> u64 {
        self.snapshot_generation
    }

    /// Extents dirtied after the snapshot, as reported to the planner
    /// when the final batch applies.
    pub fn dirty_extents(&self) -> u64 {
        self.dirty_extents
    }

    /// Maximum extents per batch (at least 1).
    pub fn batch_extents(&self) -> usize {
        self.batch_extents
    }

    /// Total extent payloads this copy will carry across all batches.
    pub fn total_extents(&self) -> usize {
        self.ids.len()
    }

    /// Extent payloads not yet pulled into a batch.
    pub fn remaining_extents(&self) -> usize {
        self.ids.len() - self.cursor
    }

    /// Re-read how many extents were dirtied after this copy's snapshot.
    /// A caller that ships a copy between Nodes calls this on the source
    /// when the copy lands, so the reported dirty count includes writes
    /// that happened while the copy was in flight; without it the count
    /// is as of `prepare_batched`. Batches pulled after the refresh carry
    /// the new count; call it before pulling the final batch for the
    /// count to reach the planner event.
    pub fn refresh_dirty_extents<B: Backend>(&mut self, source: &ExtentStore<B>) {
        if !self.duplicate && !self.stale {
            self.dirty_extents = source.dirty_since(self.snapshot_generation).len() as u64;
        }
    }

    /// Pull the next batch of at most `batch_extents` payloads from
    /// `source`, or `None` once every batch has been pulled. The final
    /// batch is flagged [`CopyBatch::is_last`]; an empty dirty set (and a
    /// duplicate or stale step) yields a single empty final batch, so
    /// applying it still completes or acknowledges the step.
    ///
    /// A read failure leaves the cursor where it was, so the same batch
    /// can be pulled again once the source is repaired; alternatively the
    /// caller abandons this copy, calls
    /// [`Stage1CopyExecutor::reset_batched`], and retries the whole step.
    pub fn next_batch<B: Backend>(
        &mut self,
        source: &ExtentStore<B>,
    ) -> Result<Option<CopyBatch>, CopyError> {
        if self.exhausted {
            return Ok(None);
        }
        let index = self.cursor / self.batch_extents;
        let end = (self.cursor + self.batch_extents).min(self.ids.len());
        let mut extents = Vec::with_capacity(end - self.cursor);
        for &id in &self.ids[self.cursor..end] {
            // On error the cursor has not moved: the batch is retryable.
            extents.push((id, source.read_extent(id)?));
        }
        self.cursor = end;
        let last = self.cursor >= self.ids.len();
        if last {
            self.exhausted = true;
        }
        Ok(Some(CopyBatch {
            step: self.step,
            snapshot_generation: self.snapshot_generation,
            dirty_extents: self.dirty_extents,
            extent_size: self.extent_size,
            size: self.size,
            extents,
            batch_extents: self.batch_extents,
            total_extents: self.ids.len(),
            index,
            last,
            duplicate: self.duplicate,
            stale: self.stale,
        }))
    }
}

/// One batch of a batched copy step, ready to apply to the target with
/// [`Stage1CopyExecutor::apply_batch`]. Carries at most the configured
/// batch bound of extent payloads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyBatch {
    step: CopyStep,
    snapshot_generation: u64,
    dirty_extents: u64,
    extent_size: u32,
    size: u64,
    extents: Vec<(ExtentId, Vec<u8>)>,
    batch_extents: usize,
    total_extents: usize,
    index: usize,
    last: bool,
    duplicate: bool,
    stale: bool,
}

impl CopyBatch {
    pub fn step(&self) -> CopyStep {
        self.step
    }

    /// Source generation this batch's copy snapshots.
    pub fn snapshot_generation(&self) -> u64 {
        self.snapshot_generation
    }

    /// Extents dirtied after the snapshot, as reported to the planner
    /// when the final batch applies.
    pub fn dirty_extents(&self) -> u64 {
        self.dirty_extents
    }

    /// Number of extent payloads this batch carries.
    pub fn copied_extents(&self) -> usize {
        self.extents.len()
    }

    /// Maximum extents per batch in this batch's copy (its geometry,
    /// with [`Self::total_extents`]): batches of one step must all
    /// share it, so a re-prepare with a different batch size cannot
    /// interleave with batches already applied.
    pub fn batch_extents(&self) -> usize {
        self.batch_extents
    }

    /// Total extent payloads this batch's copy carries across all its
    /// batches.
    pub fn total_extents(&self) -> usize {
        self.total_extents
    }

    /// Position of this batch in its step, starting at 0. Batches apply
    /// in index order.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Whether this is the step's final batch: applying it moves the
    /// target to the snapshot generation and completes the step.
    pub fn is_last(&self) -> bool {
        self.last
    }

    /// Re-read how many extents were dirtied after this batch's snapshot,
    /// as in [`BatchedCopy::refresh_dirty_extents`].
    pub fn refresh_dirty_extents<B: Backend>(&mut self, source: &ExtentStore<B>) {
        if !self.duplicate && !self.stale {
            self.dirty_extents = source.dirty_since(self.snapshot_generation).len() as u64;
        }
    }
}

/// How an applied copy step was handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyDisposition {
    /// The extents were installed into the target.
    Applied,
    /// The step was already acknowledged (or superseded by the final
    /// delta); it was acknowledged again without copying.
    Duplicate,
    /// The snapshot generation is older than the generation already
    /// applied to the target; it was acknowledged without overwriting
    /// newer extents.
    Stale,
}

/// Result of one copy step, in the shape the planner consumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyOutcome {
    /// Event to report to the planner (`DeltaCopied` / `FinalDeltaCopied`).
    pub event: Stage1Event,
    /// Generation the target copy is now at.
    pub copied_generation: u64,
    /// Extents actually installed (0 for a duplicate or stale step).
    pub copied_extents: usize,
    pub disposition: CopyDisposition,
}

/// Result of applying one batch of a batched copy step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchOutcome {
    /// An intermediate batch was installed (or a re-delivered batch was
    /// acknowledged without re-copying, with `copied_extents` 0). The
    /// step is not completed and the copied generation has not moved;
    /// `next_index` is the batch index expected next.
    InProgress {
        copied_extents: usize,
        next_index: usize,
    },
    /// The final batch applied and the step completed.
    Completed(CopyOutcome),
    /// The step was already acknowledged; it was acknowledged again
    /// without copying.
    Duplicate(CopyOutcome),
    /// The snapshot generation is older than the generation already
    /// applied to the target; it was acknowledged without overwriting
    /// newer extents.
    Stale(CopyOutcome),
}

impl BatchOutcome {
    /// Extents actually installed by this batch (0 for a duplicate,
    /// stale, or re-delivered batch).
    pub fn copied_extents(&self) -> usize {
        match self {
            BatchOutcome::InProgress { copied_extents, .. } => *copied_extents,
            BatchOutcome::Completed(outcome)
            | BatchOutcome::Duplicate(outcome)
            | BatchOutcome::Stale(outcome) => outcome.copied_extents,
        }
    }

    /// The planner-facing outcome, once the step has completed or been
    /// acknowledged; `None` while batches are still in progress.
    pub fn outcome(&self) -> Option<&CopyOutcome> {
        match self {
            BatchOutcome::InProgress { .. } => None,
            BatchOutcome::Completed(outcome)
            | BatchOutcome::Duplicate(outcome)
            | BatchOutcome::Stale(outcome) => Some(outcome),
        }
    }

    /// Whether the step is finished (completed, duplicate, or stale) and
    /// no further batches should be applied for it.
    pub fn is_finished(&self) -> bool {
        self.outcome().is_some()
    }
}

/// A copy step that could not be performed. The caller maps this to
/// `Stage1Event::TargetFailed`; the target and the executor state are
/// unchanged, so the step may be retried.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CopyError {
    /// Reading the source or installing into the target failed in
    /// fleetr-volume (for example a corrupt extent).
    Volume(VolumeError),
    /// Source and target use different extent sizes, so payloads cannot be
    /// installed as-is.
    ExtentSizeMismatch { source: u32, target: u32 },
    /// The target generation is not the executor's copied generation: the
    /// target has written (or otherwise moved) since the last applied
    /// copy, and applying over it would destroy newer data.
    TargetDiverged {
        copied_generation: u64,
        target_generation: u64,
    },
    /// `execute` was given a planner command that is not a copy step.
    UnsupportedCommand(Stage1Command),
    /// A batch arrived out of order: batches of a step apply in index
    /// order, and `expected` is the next index the executor will accept.
    /// Nothing was installed; delivering the expected batch (or resetting
    /// with [`Stage1CopyExecutor::reset_batched`] and retrying the step)
    /// recovers.
    BatchOutOfOrder { expected: usize, got: usize },
    /// A batch's geometry (batch size / total extents) differs from the
    /// geometry the in-flight step started with: it came from a
    /// re-prepare of the same step with a different batch size, whose
    /// batches partition the extents differently, so interleaving it
    /// could skip extents silently. Nothing was installed; finish the
    /// in-flight step with its original geometry, or abandon it with
    /// [`Stage1CopyExecutor::reset_batched`] and retry the whole step
    /// at the new batch size.
    BatchGeometryMismatch {
        expected_batch_extents: usize,
        expected_total_extents: usize,
        got_batch_extents: usize,
        got_total_extents: usize,
    },
    /// The final batch would complete the step without accounting for
    /// every extent of the copy (applied plus this batch differs from
    /// the copy's total), so completing would silently skip or
    /// double-count extents. Nothing was installed.
    BatchTotalMismatch {
        expected_total_extents: usize,
        applied_extents: usize,
    },
    /// Another batched copy step is already in flight on this executor,
    /// so this step cannot start until it finishes or is abandoned with
    /// [`Stage1CopyExecutor::reset_batched`].
    BatchedCopyInFlight { step: CopyStep },
}

impl fmt::Display for CopyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CopyError::Volume(e) => write!(f, "volume copy failed: {e}"),
            CopyError::ExtentSizeMismatch { source, target } => write!(
                f,
                "extent size mismatch: source {source} bytes, target {target} bytes"
            ),
            CopyError::TargetDiverged {
                copied_generation,
                target_generation,
            } => write!(
                f,
                "target diverged: copied generation {copied_generation}, \
                 target generation {target_generation}"
            ),
            CopyError::UnsupportedCommand(command) => {
                write!(f, "not a copy command: {command:?}")
            }
            CopyError::BatchOutOfOrder { expected, got } => {
                write!(f, "copy batch out of order: expected {expected}, got {got}")
            }
            CopyError::BatchGeometryMismatch {
                expected_batch_extents,
                expected_total_extents,
                got_batch_extents,
                got_total_extents,
            } => write!(
                f,
                "copy batch geometry mismatch: in-flight step has batch size                  {expected_batch_extents} over {expected_total_extents} extents,                  got batch size {got_batch_extents} over {got_total_extents} extents"
            ),
            CopyError::BatchTotalMismatch {
                expected_total_extents,
                applied_extents,
            } => write!(
                f,
                "copy batch total mismatch: final batch accounts for                  {applied_extents} of {expected_total_extents} extents"
            ),
            CopyError::BatchedCopyInFlight { step } => {
                write!(f, "batched copy already in flight: {step:?}")
            }
        }
    }
}

impl std::error::Error for CopyError {}

impl From<VolumeError> for CopyError {
    fn from(e: VolumeError) -> Self {
        CopyError::Volume(e)
    }
}

/// Hard bound on the byte length of an executor state snapshot accepted
/// by [`Stage1CopyExecutor::restore_state`], mirroring fleetr-agent's
/// dedupe snapshot bound. A snapshot holds one 4-byte entry per
/// completed pre-copy round, so 1 MiB covers roughly 262k rounds — far
/// beyond any legitimate migration — while keeping a corrupt or hostile
/// input from forcing a large allocation.
pub const MAX_EXECUTOR_SNAPSHOT_BYTES: usize = 1024 * 1024;

/// Magic header of an executor state snapshot: "FLCE" (fleetr copy
/// executor).
const EXECUTOR_SNAPSHOT_MAGIC: &[u8; 4] = b"FLCE";
/// The snapshot format version this build writes. Restore also
/// accepts version 1 (no tracker section; see
/// [`Stage1CopyExecutor::restore_state`]).
const EXECUTOR_SNAPSHOT_VERSION: u8 = 2;
/// Header length: magic (4) + version (1) + flags (1) + copied
/// generation (8, big-endian) + completed-round count (4, big-endian).
const EXECUTOR_SNAPSHOT_HEADER_LEN: usize = 18;
/// Flags bit: the final delta has completed.
const EXECUTOR_SNAPSHOT_FLAG_FINAL_DELTA_DONE: u8 = 0b0000_0001;
/// Flags bit (format v2 only): a measurement tracker snapshot section
/// follows the completed-round entries. Clear means the snapshotted
/// executor had no tracker attached, recorded explicitly so a restore
/// never guesses. All other bits are reserved and must be zero.
const EXECUTOR_SNAPSHOT_FLAG_TRACKER_PRESENT: u8 = 0b0000_0010;

/// Why an executor state snapshot was rejected by
/// [`Stage1CopyExecutor::restore_state`]. On any of these, the
/// executor's state is unchanged: restore never partially applies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutorSnapshotError {
    /// Input longer than [`MAX_EXECUTOR_SNAPSHOT_BYTES`].
    TooLarge {
        /// Byte length of the rejected input.
        len: usize,
    },
    /// Input does not start with the snapshot magic header.
    BadMagic,
    /// Snapshot format version this build does not understand.
    UnsupportedVersion(u8),
    /// Input ends before the header or a declared round entry is
    /// complete.
    Truncated,
    /// Extra bytes after the last declared round entry.
    TrailingBytes,
    /// Reserved flag bits are set.
    InvalidFlags(u8),
    /// A completed-round entry is round 0 (planner rounds start at 1),
    /// duplicated, or out of increasing order; a snapshot this executor
    /// wrote never contains any of those.
    InvalidRound(u32),
    /// The measurement tracker section (format v2) is corrupt or of a
    /// version this build does not understand; the inner error says
    /// which. The whole snapshot is rejected rather than restoring
    /// dedupe state with a silently empty tracker.
    InvalidTrackerSection(MeasurementSnapshotError),
}

impl fmt::Display for ExecutorSnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExecutorSnapshotError::TooLarge { len } => write!(
                f,
                "executor snapshot of {len} bytes exceeds the \
                 {MAX_EXECUTOR_SNAPSHOT_BYTES}-byte bound"
            ),
            ExecutorSnapshotError::BadMagic => {
                write!(f, "executor snapshot has a bad magic header")
            }
            ExecutorSnapshotError::UnsupportedVersion(v) => {
                write!(f, "unsupported executor snapshot version {v}")
            }
            ExecutorSnapshotError::Truncated => {
                write!(f, "executor snapshot is truncated")
            }
            ExecutorSnapshotError::TrailingBytes => {
                write!(f, "executor snapshot has trailing bytes")
            }
            ExecutorSnapshotError::InvalidFlags(flags) => {
                write!(f, "executor snapshot has invalid flags {flags:#04x}")
            }
            ExecutorSnapshotError::InvalidRound(round) => {
                write!(f, "executor snapshot has invalid completed round {round}")
            }
            ExecutorSnapshotError::InvalidTrackerSection(inner) => {
                write!(f, "executor snapshot tracker section is invalid: {inner}")
            }
        }
    }
}

impl std::error::Error for ExecutorSnapshotError {}

/// Copy executor for one stage-1 migration: tracks the generation copied
/// to the target and which steps have been acknowledged.
/// A batched copy step whose intermediate batches have started applying:
/// the next batch index expected, and how many extents have been
/// installed so far (reported in the final outcome).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InFlightBatch {
    step: CopyStep,
    snapshot_generation: u64,
    batch_extents: usize,
    total_extents: usize,
    next_index: usize,
    applied_extents: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Stage1CopyExecutor {
    copied_generation: u64,
    completed_rounds: BTreeSet<u32>,
    final_delta_done: bool,
    in_flight: Option<InFlightBatch>,
    tracker: Option<MeasurementTracker>,
}

impl Stage1CopyExecutor {
    pub fn new() -> Self {
        Self::default()
    }

    /// An executor that feeds `tracker` one copy-round sample per
    /// completed pre-copy round driven through a timed entry point
    /// (see the module docs for the exact recording rule). Carry the
    /// tracker across migrations with [`Self::take_tracker`] so samples
    /// accumulate per Pod instead of restarting with each executor.
    pub fn with_tracker(tracker: MeasurementTracker) -> Self {
        Self {
            tracker: Some(tracker),
            ..Self::default()
        }
    }

    /// The attached measurement tracker, if any.
    pub fn tracker(&self) -> Option<&MeasurementTracker> {
        self.tracker.as_ref()
    }

    /// The attached measurement tracker, mutably (for example to record
    /// connection lifetimes or reset stale samples).
    pub fn tracker_mut(&mut self) -> Option<&mut MeasurementTracker> {
        self.tracker.as_mut()
    }

    /// Detach and return the measurement tracker, if any, leaving this
    /// executor untracked. Hand it to the next migration's executor via
    /// [`Self::with_tracker`].
    pub fn take_tracker(&mut self) -> Option<MeasurementTracker> {
        self.tracker.take()
    }

    /// Stage-1 config for the next migration derived from the attached
    /// tracker's samples (exactly the fixed default until enough rounds
    /// are recorded), or `None` when no tracker is attached.
    pub fn next_stage1_config(&self, target_downtime_budget_ms: u64) -> Option<Stage1Config> {
        self.tracker
            .as_ref()
            .map(|tracker| tracker.stage1_config(target_downtime_budget_ms))
    }

    /// Record one completed pre-copy round into the attached tracker.
    /// The rule, exactly: only an `Applied` pre-copy round records, with
    /// the extents it installed, the re-dirtied count its planner event
    /// reported, the copy's extent size, and the caller's logical round
    /// times. Duplicate and stale acknowledgements installed nothing and
    /// the final delta is not a pre-copy round, so neither records; a
    /// failed or aborted round never reaches this point. A zero or
    /// negative duration is rejected by the tracker itself.
    fn record_completed_round(
        &mut self,
        outcome: &CopyOutcome,
        extent_size: u32,
        started_ms: u64,
        finished_ms: u64,
    ) {
        if outcome.disposition != CopyDisposition::Applied {
            return;
        }
        let Stage1Event::DeltaCopied { dirty_extents, .. } = outcome.event else {
            return;
        };
        if let Some(tracker) = &mut self.tracker {
            tracker.record_copy_round(CopyRoundSample {
                copied_extents: outcome.copied_extents as u64,
                dirty_extents,
                extent_size_bytes: extent_size as u64,
                started_ms,
                finished_ms,
            });
        }
    }

    /// Generation the target copy is at (0 before any copy applies).
    pub fn copied_generation(&self) -> u64 {
        self.copied_generation
    }

    /// Serialize the executor state (copied generation, completed
    /// pre-copy rounds, final-delta completion, and the attached
    /// measurement tracker if any) to the versioned snapshot format.
    /// Deterministic: the same state always snapshots to the same
    /// bytes (completed rounds are written in increasing order), and
    /// restoring then re-snapshotting is byte-identical.
    ///
    /// The tracker travels with the dedupe state so a shell that
    /// persists this snapshot across a restart keeps both: restoring
    /// only the dedupe state would silently reset the measurement
    /// tuning to the fixed [`Stage1Config`](crate::Stage1Config)
    /// defaults. Absence is recorded explicitly (flags bit 1 clear),
    /// so a restore can tell "no tracker was attached" apart from a
    /// tracker that merely has no samples yet.
    ///
    /// An in-flight batched copy is not included: after a restore the
    /// step restarts from its first batch rather than resuming
    /// mid-step (see the module docs for why resuming is unsafe).
    ///
    /// Format v2: magic `FLCE`, version byte, flags byte (bit 0:
    /// final delta done; bit 1: tracker section present; other bits
    /// reserved, zero), copied generation (u64 big-endian),
    /// completed-round count (u32 big-endian), each completed round
    /// as a u32 big-endian in strictly increasing order, then — only
    /// when bit 1 is set — the tracker section: its byte length (u32
    /// big-endian) followed by the tracker's own snapshot bytes
    /// ([`MeasurementTracker::snapshot_state`]).
    pub fn snapshot_state(&self) -> Vec<u8> {
        let tracker_snapshot = self.tracker.as_ref().map(|t| t.snapshot_state());
        let tracker_len = tracker_snapshot.as_ref().map_or(0, |bytes| 4 + bytes.len());
        let mut out = Vec::with_capacity(
            EXECUTOR_SNAPSHOT_HEADER_LEN + self.completed_rounds.len() * 4 + tracker_len,
        );
        out.extend_from_slice(EXECUTOR_SNAPSHOT_MAGIC);
        out.push(EXECUTOR_SNAPSHOT_VERSION);
        let mut flags = 0;
        if self.final_delta_done {
            flags |= EXECUTOR_SNAPSHOT_FLAG_FINAL_DELTA_DONE;
        }
        if tracker_snapshot.is_some() {
            flags |= EXECUTOR_SNAPSHOT_FLAG_TRACKER_PRESENT;
        }
        out.push(flags);
        out.extend_from_slice(&self.copied_generation.to_be_bytes());
        out.extend_from_slice(&(self.completed_rounds.len() as u32).to_be_bytes());
        for round in &self.completed_rounds {
            out.extend_from_slice(&round.to_be_bytes());
        }
        if let Some(bytes) = tracker_snapshot {
            out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
            out.extend_from_slice(&bytes);
        }
        out
    }

    /// Replace the executor state with the state in a snapshot written
    /// by [`Self::snapshot_state`]. Intended for a fresh executor at
    /// startup, before any copy command is handled, so a restarted
    /// executor resumes dedupe: a re-delivered completed step
    /// acknowledges without copying, exactly as before the restart.
    ///
    /// Any in-flight batched copy is abandoned (the step restarts from
    /// its first batch when re-delivered; see the module docs). A
    /// batch from the abandoned step delivered out of order is refused
    /// with [`CopyError::BatchOutOfOrder`] expecting index 0, which
    /// prompts the caller to retry the whole step.
    ///
    /// The snapshot is the whole state, tracker included: a format v2
    /// snapshot with a tracker section attaches the restored tracker
    /// (replacing any already attached), and one recording the
    /// tracker's absence detaches it. Snapshots written by format v1
    /// (which had no tracker section) still restore, with no tracker:
    /// an upgrade must not lose dedupe state just because the old
    /// build could not record tuning samples, and the next snapshot
    /// this build writes is v2. A tracker section that is corrupt or
    /// of an unknown version rejects the whole snapshot
    /// ([`ExecutorSnapshotError::InvalidTrackerSection`]) rather than
    /// restoring dedupe state with a silently empty tracker.
    ///
    /// Restore is all-or-nothing: the snapshot is fully validated
    /// (magic, version, flags, exact length, strictly increasing
    /// non-zero rounds, tracker section, hard byte cap) before any
    /// state changes, so a corrupt, truncated or oversized snapshot
    /// leaves this executor unchanged and returns a typed
    /// [`ExecutorSnapshotError`].
    pub fn restore_state(&mut self, bytes: &[u8]) -> Result<(), ExecutorSnapshotError> {
        if bytes.len() > MAX_EXECUTOR_SNAPSHOT_BYTES {
            return Err(ExecutorSnapshotError::TooLarge { len: bytes.len() });
        }
        if bytes.len() < EXECUTOR_SNAPSHOT_HEADER_LEN {
            // Too short for a header; if it does not even start with
            // the magic it is not a snapshot at all.
            return Err(if bytes.starts_with(EXECUTOR_SNAPSHOT_MAGIC) {
                ExecutorSnapshotError::Truncated
            } else {
                ExecutorSnapshotError::BadMagic
            });
        }
        if &bytes[..4] != EXECUTOR_SNAPSHOT_MAGIC {
            return Err(ExecutorSnapshotError::BadMagic);
        }
        let version = bytes[4];
        if version != 1 && version != EXECUTOR_SNAPSHOT_VERSION {
            return Err(ExecutorSnapshotError::UnsupportedVersion(version));
        }
        let flags = bytes[5];
        // The tracker-present bit exists only in format v2; in a v1
        // snapshot it is a reserved bit like any other.
        let allowed_flags = if version == 1 {
            EXECUTOR_SNAPSHOT_FLAG_FINAL_DELTA_DONE
        } else {
            EXECUTOR_SNAPSHOT_FLAG_FINAL_DELTA_DONE | EXECUTOR_SNAPSHOT_FLAG_TRACKER_PRESENT
        };
        if flags & !allowed_flags != 0 {
            return Err(ExecutorSnapshotError::InvalidFlags(flags));
        }
        let copied_generation = u64::from_be_bytes(bytes[6..14].try_into().expect("8 bytes"));
        let count = u32::from_be_bytes(bytes[14..18].try_into().expect("4 bytes")) as usize;
        // The declared count must fit inside the input; it is not
        // trusted for allocation until the length check passes, so an
        // oversized count fails here without allocating. What follows
        // the round entries (nothing, or the tracker section) must
        // then account for the rest of the input exactly.
        let Some(rounds_end) = count
            .checked_mul(4)
            .and_then(|entries| EXECUTOR_SNAPSHOT_HEADER_LEN.checked_add(entries))
        else {
            // A count that overflows the length arithmetic declares
            // more entries than any capped input can hold.
            return Err(ExecutorSnapshotError::Truncated);
        };
        if bytes.len() < rounds_end {
            return Err(ExecutorSnapshotError::Truncated);
        }
        // Parse into fresh state first; assign only on full success so
        // a corrupt snapshot never partially applies.
        let mut completed_rounds = BTreeSet::new();
        let mut previous = 0u32;
        for chunk in bytes[EXECUTOR_SNAPSHOT_HEADER_LEN..rounds_end]
            .as_chunks::<4>()
            .0
        {
            let round = u32::from_be_bytes(*chunk);
            // Planner rounds start at 1 and the writer emits them in
            // strictly increasing (set) order, so round 0, a duplicate
            // or a decrease is corruption, not a state to resume.
            if round <= previous {
                return Err(ExecutorSnapshotError::InvalidRound(round));
            }
            previous = round;
            completed_rounds.insert(round);
        }
        let rest = &bytes[rounds_end..];
        let tracker = if flags & EXECUTOR_SNAPSHOT_FLAG_TRACKER_PRESENT != 0 {
            // Length-prefixed tracker snapshot; the declared length
            // must account for the remaining input exactly, and the
            // section itself must validate as a tracker snapshot.
            if rest.len() < 4 {
                return Err(ExecutorSnapshotError::Truncated);
            }
            let section_len = u32::from_be_bytes(rest[..4].try_into().expect("4 bytes")) as usize;
            if rest.len() - 4 < section_len {
                return Err(ExecutorSnapshotError::Truncated);
            }
            if rest.len() - 4 > section_len {
                return Err(ExecutorSnapshotError::TrailingBytes);
            }
            let mut tracker = MeasurementTracker::new();
            tracker
                .restore_state(&rest[4..4 + section_len])
                .map_err(ExecutorSnapshotError::InvalidTrackerSection)?;
            Some(tracker)
        } else {
            if !rest.is_empty() {
                return Err(ExecutorSnapshotError::TrailingBytes);
            }
            None
        };
        self.copied_generation = copied_generation;
        self.completed_rounds = completed_rounds;
        self.final_delta_done = flags & EXECUTOR_SNAPSHOT_FLAG_FINAL_DELTA_DONE != 0;
        self.in_flight = None;
        self.tracker = tracker;
        Ok(())
    }

    fn is_duplicate(&self, step: CopyStep) -> bool {
        match step {
            // A delta delivered after the final delta is a delayed
            // duplicate of an earlier step, whichever round it names.
            CopyStep::Delta { round } => {
                self.final_delta_done || self.completed_rounds.contains(&round)
            }
            CopyStep::FinalDelta => self.final_delta_done,
        }
    }

    /// Prepare one copy step for batched shipping with the default batch
    /// bound ([`DEFAULT_BATCH_EXTENTS`]); see
    /// [`Self::prepare_batched_with_batch_size`].
    pub fn prepare_batched<B: Backend>(
        &self,
        step: CopyStep,
        source: &ExtentStore<B>,
    ) -> Result<BatchedCopy, CopyError> {
        self.prepare_batched_with_batch_size(step, source, DEFAULT_BATCH_EXTENTS)
    }

    /// Prepare one copy step for batched shipping: snapshot the source
    /// generation and record exactly the extents dirtied since the copied
    /// generation, to be pulled in batches of at most `batch_extents`
    /// payloads (0 is clamped to 1) via [`BatchedCopy::next_batch`].
    ///
    /// Every dirty extent is read and discarded here first, so a corrupt
    /// source extent fails preparation before any batch is handed out
    /// and before the target is touched, keeping an all-or-nothing
    /// failure point; payloads are then re-read batch by batch, so at
    /// most one batch is materialised at a time.
    ///
    /// A duplicate step, and a step whose snapshot generation is already
    /// older than the copied generation, prepare to a single empty batch
    /// without reading payloads: acknowledging them must not depend on
    /// the source still holding the old snapshot.
    pub fn prepare_batched_with_batch_size<B: Backend>(
        &self,
        step: CopyStep,
        source: &ExtentStore<B>,
        batch_extents: usize,
    ) -> Result<BatchedCopy, CopyError> {
        let batch_extents = batch_extents.max(1);
        if self.is_duplicate(step) {
            return Ok(BatchedCopy {
                step,
                snapshot_generation: self.copied_generation,
                dirty_extents: 0,
                extent_size: source.extent_size(),
                size: source.size(),
                ids: Vec::new(),
                batch_extents,
                cursor: 0,
                duplicate: true,
                stale: false,
                exhausted: false,
            });
        }
        let snapshot_generation = source.generation();
        if snapshot_generation < self.copied_generation {
            return Ok(BatchedCopy {
                step,
                snapshot_generation,
                dirty_extents: 0,
                extent_size: source.extent_size(),
                size: source.size(),
                ids: Vec::new(),
                batch_extents,
                cursor: 0,
                duplicate: false,
                stale: true,
                exhausted: false,
            });
        }
        let ids = source.dirty_since(self.copied_generation);
        // Validation pass: prove every dirty extent is readable before
        // any batch can install, discarding each payload so memory stays
        // bounded by one extent here and one batch while shipping.
        for &id in &ids {
            source.read_extent(id)?;
        }
        let dirty_extents = source.dirty_since(snapshot_generation).len() as u64;
        Ok(BatchedCopy {
            step,
            snapshot_generation,
            dirty_extents,
            extent_size: source.extent_size(),
            size: source.size(),
            ids,
            batch_extents,
            cursor: 0,
            duplicate: false,
            stale: false,
            exhausted: false,
        })
    }

    /// Install one batch of a batched copy step into `target`.
    ///
    /// Batches apply in index order and only one batched step may be in
    /// flight: a batch for a different step than the in-flight one is
    /// [`CopyError::BatchedCopyInFlight`], a batch whose geometry
    /// (batch size / total extents) differs from the in-flight step's
    /// is [`CopyError::BatchGeometryMismatch`], a skipped index is
    /// [`CopyError::BatchOutOfOrder`], and a re-delivered batch (index
    /// already applied, same geometry) is acknowledged without
    /// re-copying. Duplicate and stale steps acknowledge without
    /// touching the target, and without clearing an in-flight batched
    /// copy or marking a step completed while one is in flight.
    ///
    /// Every batch of a live step re-checks the extent size and target
    /// divergence before installing. Intermediate batches install
    /// payloads without moving the target generation or size; the final
    /// batch moves them to the snapshot generation, marks the step
    /// completed, and returns the planner event. A failed batch installs
    /// nothing and does not advance the expected index, so it can be
    /// retried, or the whole step retried after
    /// [`Self::reset_batched`].
    pub fn apply_batch<B: Backend>(
        &mut self,
        batch: CopyBatch,
        target: &mut ExtentStore<B>,
    ) -> Result<BatchOutcome, CopyError> {
        let step = batch.step;
        // Duplicate and stale acknowledgements never mutate completion
        // or in-flight state while a batched copy is in flight: the
        // in-flight copy may be a newer delivery of this same step, and
        // clearing its position or marking the step completed would
        // make its remaining batches dedupe as duplicates and silently
        // lose their extents. A stale step is marked completed only
        // when nothing is in flight, so a redelivery dedupes.
        if batch.duplicate || self.is_duplicate(step) {
            return Ok(BatchOutcome::Duplicate(self.acknowledge(
                step,
                batch.dirty_extents,
                CopyDisposition::Duplicate,
            )));
        }
        if batch.stale || batch.snapshot_generation < self.copied_generation {
            if self.in_flight.is_none() {
                self.mark_completed(step);
            }
            return Ok(BatchOutcome::Stale(self.acknowledge(
                step,
                batch.dirty_extents,
                CopyDisposition::Stale,
            )));
        }
        if let Some(in_flight) = self.in_flight {
            if in_flight.step != step || in_flight.snapshot_generation != batch.snapshot_generation
            {
                return Err(CopyError::BatchedCopyInFlight {
                    step: in_flight.step,
                });
            }
            if in_flight.batch_extents != batch.batch_extents
                || in_flight.total_extents != batch.total_extents
            {
                // Same step and snapshot, but a different partition of
                // the extents (a re-prepare at another batch size):
                // its index does not mean the same extents, so
                // interleaving could complete with extents skipped.
                return Err(CopyError::BatchGeometryMismatch {
                    expected_batch_extents: in_flight.batch_extents,
                    expected_total_extents: in_flight.total_extents,
                    got_batch_extents: batch.batch_extents,
                    got_total_extents: batch.total_extents,
                });
            }
            if batch.index < in_flight.next_index {
                // Re-delivery of a batch already installed: acknowledge
                // without copying over whatever the target holds now.
                return Ok(BatchOutcome::InProgress {
                    copied_extents: 0,
                    next_index: in_flight.next_index,
                });
            }
            if batch.index > in_flight.next_index {
                return Err(CopyError::BatchOutOfOrder {
                    expected: in_flight.next_index,
                    got: batch.index,
                });
            }
        } else if batch.index != 0 {
            return Err(CopyError::BatchOutOfOrder {
                expected: 0,
                got: batch.index,
            });
        }
        if batch.extent_size != target.extent_size() {
            return Err(CopyError::ExtentSizeMismatch {
                source: batch.extent_size,
                target: target.extent_size(),
            });
        }
        if target.generation() != self.copied_generation {
            return Err(CopyError::TargetDiverged {
                copied_generation: self.copied_generation,
                target_generation: target.generation(),
            });
        }
        let copied_extents = batch.extents.len();
        if batch.last {
            let applied_before = self.in_flight.map_or(0, |f| f.applied_extents);
            if applied_before + copied_extents != batch.total_extents {
                // Completing now would move the copied generation past
                // extents that were never installed (or count some
                // twice); refuse before touching the target.
                return Err(CopyError::BatchTotalMismatch {
                    expected_total_extents: batch.total_extents,
                    applied_extents: applied_before + copied_extents,
                });
            }
            target.install(batch.snapshot_generation, batch.size, batch.extents)?;
            self.in_flight = None;
            self.copied_generation = batch.snapshot_generation;
            self.mark_completed(step);
            Ok(BatchOutcome::Completed(CopyOutcome {
                event: step.event(batch.dirty_extents),
                copied_generation: self.copied_generation,
                copied_extents: applied_before + copied_extents,
                disposition: CopyDisposition::Applied,
            }))
        } else {
            // Payloads only: the target generation and size move on the
            // final batch, so a mid-step failure leaves the copied
            // generation unchanged and the step retryable.
            target.install_repaired(batch.extents)?;
            let in_flight = self.in_flight.get_or_insert(InFlightBatch {
                step,
                snapshot_generation: batch.snapshot_generation,
                batch_extents: batch.batch_extents,
                total_extents: batch.total_extents,
                next_index: 0,
                applied_extents: 0,
            });
            in_flight.next_index = batch.index + 1;
            in_flight.applied_extents += copied_extents;
            Ok(BatchOutcome::InProgress {
                copied_extents,
                next_index: in_flight.next_index,
            })
        }
    }

    /// [`Self::apply_batch`], plus measurement: when the final batch
    /// completes a pre-copy round, record the whole round (every batch's
    /// extents, as the completed outcome reports) into the attached
    /// tracker (if any) with the caller-supplied logical round times.
    /// Intermediate, re-delivered, duplicate, and stale batches record
    /// nothing, so the times only matter on the final batch; passing the
    /// same round times on every batch is fine.
    pub fn apply_batch_timed<B: Backend>(
        &mut self,
        batch: CopyBatch,
        target: &mut ExtentStore<B>,
        started_ms: u64,
        finished_ms: u64,
    ) -> Result<BatchOutcome, CopyError> {
        let extent_size = batch.extent_size;
        let outcome = self.apply_batch(batch, target)?;
        if let BatchOutcome::Completed(completed) = &outcome {
            self.record_completed_round(completed, extent_size, started_ms, finished_ms);
        }
        Ok(outcome)
    }

    /// Abandon any in-flight batched copy step without completing it, so
    /// the step (or another) can be retried from its first batch.
    /// Payloads from batches already applied stay in the target, but the
    /// copied generation and completed steps are unchanged, and a retry
    /// re-copies every batch and converges to the same contents. A no-op
    /// when no batched step is in flight.
    pub fn reset_batched(&mut self) {
        self.in_flight = None;
    }

    /// Execute one planner copy command in batches with the default
    /// batch bound ([`DEFAULT_BATCH_EXTENTS`]); see
    /// [`Self::execute_batched_with_batch_size`].
    pub fn execute_batched<S: Backend, T: Backend>(
        &mut self,
        command: Stage1Command,
        source: &ExtentStore<S>,
        target: &mut ExtentStore<T>,
    ) -> Result<CopyOutcome, CopyError> {
        self.execute_batched_with_batch_size(command, source, target, DEFAULT_BATCH_EXTENTS)
    }

    /// [`Self::execute_batched`], plus measurement: a pre-copy round
    /// that actually applies is recorded into the attached tracker (if
    /// any) with the caller-supplied logical round times, exactly as in
    /// [`Self::apply_batch_timed`].
    pub fn execute_batched_timed<S: Backend, T: Backend>(
        &mut self,
        command: Stage1Command,
        source: &ExtentStore<S>,
        target: &mut ExtentStore<T>,
        started_ms: u64,
        finished_ms: u64,
    ) -> Result<CopyOutcome, CopyError> {
        self.execute_batched_inner(
            command,
            source,
            target,
            DEFAULT_BATCH_EXTENTS,
            Some((started_ms, finished_ms)),
        )
    }

    /// Execute one planner copy command against `source` and `target` in
    /// this process, pulling and applying batches of at most
    /// `batch_extents` payloads so peak payload memory is bounded by one
    /// batch instead of the whole dirty set, however large it is. On
    /// failure the in-flight batch position is reset, so the step can be
    /// retried whole.
    pub fn execute_batched_with_batch_size<S: Backend, T: Backend>(
        &mut self,
        command: Stage1Command,
        source: &ExtentStore<S>,
        target: &mut ExtentStore<T>,
        batch_extents: usize,
    ) -> Result<CopyOutcome, CopyError> {
        self.execute_batched_inner(command, source, target, batch_extents, None)
    }

    /// [`Self::execute_batched_with_batch_size`], plus measurement with
    /// the caller-supplied logical round times, as in
    /// [`Self::execute_batched_timed`].
    pub fn execute_batched_with_batch_size_timed<S: Backend, T: Backend>(
        &mut self,
        command: Stage1Command,
        source: &ExtentStore<S>,
        target: &mut ExtentStore<T>,
        batch_extents: usize,
        started_ms: u64,
        finished_ms: u64,
    ) -> Result<CopyOutcome, CopyError> {
        self.execute_batched_inner(
            command,
            source,
            target,
            batch_extents,
            Some((started_ms, finished_ms)),
        )
    }

    fn execute_batched_inner<S: Backend, T: Backend>(
        &mut self,
        command: Stage1Command,
        source: &ExtentStore<S>,
        target: &mut ExtentStore<T>,
        batch_extents: usize,
        round_times_ms: Option<(u64, u64)>,
    ) -> Result<CopyOutcome, CopyError> {
        let step = CopyStep::from_command(command).ok_or(CopyError::UnsupportedCommand(command))?;
        let mut batched = self.prepare_batched_with_batch_size(step, source, batch_extents)?;
        loop {
            let batch = match batched.next_batch(source) {
                Ok(Some(batch)) => batch,
                Ok(None) => {
                    // Unreachable: the final batch always finishes the
                    // step. Reset rather than leave a phantom in-flight.
                    self.reset_batched_step(step);
                    return Err(CopyError::BatchOutOfOrder {
                        expected: 0,
                        got: 0,
                    });
                }
                Err(e) => {
                    self.reset_batched_step(step);
                    return Err(e);
                }
            };
            // Untimed execution passes a zero duration, which the
            // tracker rejects, so it records nothing.
            let (started_ms, finished_ms) = round_times_ms.unwrap_or((0, 0));
            match self.apply_batch_timed(batch, target, started_ms, finished_ms) {
                Ok(outcome) => {
                    if let Some(outcome) = outcome.outcome() {
                        return Ok(*outcome);
                    }
                }
                Err(e) => {
                    self.reset_batched_step(step);
                    return Err(e);
                }
            }
        }
    }

    /// Clear the in-flight position only if it belongs to `step`, so a
    /// failed attempt never abandons a different step's progress.
    fn reset_batched_step(&mut self, step: CopyStep) {
        if self.in_flight.is_some_and(|f| f.step == step) {
            self.in_flight = None;
        }
    }

    fn mark_completed(&mut self, step: CopyStep) {
        match step {
            CopyStep::Delta { round } => {
                self.completed_rounds.insert(round);
            }
            CopyStep::FinalDelta => self.final_delta_done = true,
        }
    }

    fn acknowledge(
        &self,
        step: CopyStep,
        dirty_extents: u64,
        disposition: CopyDisposition,
    ) -> CopyOutcome {
        CopyOutcome {
            event: step.event(dirty_extents),
            copied_generation: self.copied_generation,
            copied_extents: 0,
            disposition,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::migration::{Stage1Config, Stage1Measurements, Stage1Migration};
    use fleetr_volume::extent::MemBackend;

    fn store() -> ExtentStore<MemBackend> {
        ExtentStore::with_extent_size(MemBackend::new(), 8).unwrap()
    }

    /// Ship a prepared batched copy to the target batch by batch and
    /// return the step's planner-facing outcome.
    fn apply_batched_copy(
        executor: &mut Stage1CopyExecutor,
        batched: &mut BatchedCopy,
        source: &ExtentStore<MemBackend>,
        target: &mut ExtentStore<MemBackend>,
    ) -> CopyOutcome {
        loop {
            let batch = batched.next_batch(source).unwrap().unwrap();
            if let Some(outcome) = executor.apply_batch(batch, target).unwrap().outcome() {
                return *outcome;
            }
        }
    }

    /// [`apply_batched_copy`] through the timed entry point, with the
    /// same round times on every batch.
    fn apply_batched_copy_timed(
        executor: &mut Stage1CopyExecutor,
        batched: &mut BatchedCopy,
        source: &ExtentStore<MemBackend>,
        target: &mut ExtentStore<MemBackend>,
        started_ms: u64,
        finished_ms: u64,
    ) -> CopyOutcome {
        loop {
            let batch = batched.next_batch(source).unwrap().unwrap();
            let outcome = executor
                .apply_batch_timed(batch, target, started_ms, finished_ms)
                .unwrap();
            if let Some(outcome) = outcome.outcome() {
                return *outcome;
            }
        }
    }

    #[test]
    fn copies_exactly_the_dirty_extents() {
        let mut source = store();
        source.write(8, &[2; 8]).unwrap(); // extent 1 only, generation 1
        let mut target = store();
        // A sentinel in the clean extent 0, installed at generation 0: if
        // the copy touched clean extents it would overwrite this with the
        // source's zeros.
        target
            .install(0, 16, vec![(ExtentId(0), vec![9; 8])])
            .unwrap();

        let mut executor = Stage1CopyExecutor::new();
        let outcome = executor
            .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap();
        assert_eq!(
            outcome.event,
            Stage1Event::DeltaCopied {
                round: 1,
                dirty_extents: 0
            }
        );
        assert_eq!(outcome.copied_extents, 1);
        assert_eq!(outcome.copied_generation, 1);
        assert_eq!(outcome.disposition, CopyDisposition::Applied);
        assert_eq!(target.read(0, 8).unwrap(), vec![9; 8]); // clean, untouched
        assert_eq!(target.read(8, 8).unwrap(), vec![2; 8]); // dirty, copied
        assert_eq!(target.generation(), 1);

        // Next round copies only what was dirtied since generation 1.
        source.write(0, &[3; 8]).unwrap(); // extent 0, generation 2
        let outcome = executor
            .execute_batched(Stage1Command::CopyDelta { round: 2 }, &source, &mut target)
            .unwrap();
        assert_eq!(outcome.copied_extents, 1);
        assert_eq!(outcome.copied_generation, 2);
        assert_eq!(
            target.read(0, 16).unwrap(),
            [vec![3; 8], vec![2; 8]].concat()
        );
    }

    #[test]
    fn duplicate_final_delta_over_mutated_target_acks_without_copying() {
        let mut source = store();
        source.write(0, &[1; 16]).unwrap();
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        executor
            .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap();
        source.write(0, &[2; 8]).unwrap(); // final delta content
        let outcome = executor
            .execute_batched(Stage1Command::CopyFinalDelta, &source, &mut target)
            .unwrap();
        assert_eq!(outcome.event, Stage1Event::FinalDeltaCopied);
        assert_eq!(target.read(0, 8).unwrap(), vec![2; 8]);

        // The target goes live and writes; then a delayed duplicate of the
        // final delta (and of round 1) is delivered. Both must ack without
        // re-copying over the live data.
        target.write(0, &[7; 8]).unwrap();
        let live_generation = target.generation();
        for command in [
            Stage1Command::CopyFinalDelta,
            Stage1Command::CopyDelta { round: 1 },
            // A round never executed, delivered after the final delta, is
            // still a delayed duplicate.
            Stage1Command::CopyDelta { round: 2 },
        ] {
            let outcome = executor
                .execute_batched(command, &source, &mut target)
                .unwrap();
            assert_eq!(outcome.disposition, CopyDisposition::Duplicate);
            assert_eq!(outcome.copied_extents, 0);
            assert_eq!(target.read(0, 8).unwrap(), vec![7; 8]);
            assert_eq!(target.generation(), live_generation);
        }
        assert_eq!(executor.copied_generation(), source.generation());
    }

    #[test]
    fn duplicate_batched_copy_applies_once() {
        let mut source = store();
        source.write(0, &[1; 8]).unwrap();
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        // The same step delivered twice before either applies.
        let mut first = executor
            .prepare_batched(CopyStep::Delta { round: 1 }, &source)
            .unwrap();
        let mut second = executor
            .prepare_batched(CopyStep::Delta { round: 1 }, &source)
            .unwrap();
        assert_eq!(
            apply_batched_copy(&mut executor, &mut first, &source, &mut target).disposition,
            CopyDisposition::Applied
        );
        target.write(0, &[7; 8]).unwrap(); // target moved on
        let outcome = apply_batched_copy(&mut executor, &mut second, &source, &mut target);
        assert_eq!(outcome.disposition, CopyDisposition::Duplicate);
        assert_eq!(target.read(0, 8).unwrap(), vec![7; 8]);
    }

    #[test]
    fn stale_snapshot_does_not_overwrite_newer_target() {
        let mut source = store();
        source.write(0, &[1; 8]).unwrap(); // generation 1
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        // Round 1 is prepared at generation 1 but its delivery is delayed.
        let mut stale = executor
            .prepare_batched(CopyStep::Delta { round: 1 }, &source)
            .unwrap();
        source.write(0, &[2; 8]).unwrap(); // generation 2
        let outcome = executor
            .execute_batched(Stage1Command::CopyDelta { round: 2 }, &source, &mut target)
            .unwrap();
        assert_eq!(outcome.copied_generation, 2);
        assert_eq!(target.read(0, 8).unwrap(), vec![2; 8]);

        // The delayed round-1 copy lands now: ack, but no overwrite.
        let outcome = apply_batched_copy(&mut executor, &mut stale, &source, &mut target);
        assert_eq!(outcome.disposition, CopyDisposition::Stale);
        assert_eq!(outcome.copied_extents, 0);
        assert_eq!(outcome.copied_generation, 2);
        assert_eq!(
            outcome.event,
            Stage1Event::DeltaCopied {
                round: 1,
                dirty_extents: 0
            }
        );
        assert_eq!(target.read(0, 8).unwrap(), vec![2; 8]);
        assert_eq!(target.generation(), 2);
    }

    #[test]
    fn failed_copy_leaves_target_and_executor_unchanged_and_retries() {
        let mut source = store();
        source.write(0, &[1; 16]).unwrap();
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        // Corrupt a dirty source extent: the copy must fail whole.
        source.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 0xFF;
        let err = executor
            .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap_err();
        assert_eq!(err, CopyError::Volume(VolumeError::Corrupt(ExtentId(1))));
        assert_eq!(target.generation(), 0);
        assert_eq!(target.size(), 0);
        assert_eq!(executor.copied_generation(), 0);

        // The step was not marked completed: repair and retry the same
        // round, and it applies.
        source.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 0xFF;
        let outcome = executor
            .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap();
        assert_eq!(outcome.disposition, CopyDisposition::Applied);
        assert_eq!(target.read(0, 16).unwrap(), vec![1; 16]);
    }

    #[test]
    fn diverged_target_and_mismatched_extent_size_are_errors() {
        let mut source = store();
        source.write(0, &[1; 8]).unwrap();
        let mut executor = Stage1CopyExecutor::new();

        // Target already wrote on its own: never copy over it.
        let mut diverged = store();
        diverged.write(0, &[7; 8]).unwrap();
        let err = executor
            .execute_batched(
                Stage1Command::CopyDelta { round: 1 },
                &source,
                &mut diverged,
            )
            .unwrap_err();
        assert_eq!(
            err,
            CopyError::TargetDiverged {
                copied_generation: 0,
                target_generation: 1
            }
        );
        assert_eq!(diverged.read(0, 8).unwrap(), vec![7; 8]);

        // Different extent size: payloads cannot install as-is.
        let mut mismatched = ExtentStore::with_extent_size(MemBackend::new(), 16).unwrap();
        let err = executor
            .execute_batched(
                Stage1Command::CopyDelta { round: 1 },
                &source,
                &mut mismatched,
            )
            .unwrap_err();
        assert_eq!(
            err,
            CopyError::ExtentSizeMismatch {
                source: 8,
                target: 16
            }
        );
        assert_eq!(mismatched.generation(), 0);
        assert_eq!(executor.copied_generation(), 0);
    }

    #[test]
    fn non_copy_commands_are_rejected() {
        let source = store();
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        for command in [
            Stage1Command::FenceSource,
            Stage1Command::VerifyTarget,
            Stage1Command::StartTarget,
            Stage1Command::StopSource,
            Stage1Command::ResumeSource,
            Stage1Command::DiscardTargetCopy,
        ] {
            assert_eq!(CopyStep::from_command(command), None);
            assert_eq!(
                executor.execute_batched(command, &source, &mut target),
                Err(CopyError::UnsupportedCommand(command))
            );
        }
    }

    #[test]
    fn refreshed_dirty_count_includes_writes_during_shipping() {
        let mut source = store();
        source.write(0, &[1; 8]).unwrap(); // generation 1
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let mut prepared = executor
            .prepare_batched(CopyStep::Delta { round: 1 }, &source)
            .unwrap();
        // Source keeps writing while the copy is in flight.
        source.write(8, &[2; 16]).unwrap(); // extents 1,2 at generation 2
        prepared.refresh_dirty_extents(&source);
        let outcome = apply_batched_copy(&mut executor, &mut prepared, &source, &mut target);
        assert_eq!(
            outcome.event,
            Stage1Event::DeltaCopied {
                round: 1,
                dirty_extents: 2
            }
        );
        assert_eq!(outcome.copied_generation, 1);
        // The next round copies exactly those two extents.
        let outcome = executor
            .execute_batched(Stage1Command::CopyDelta { round: 2 }, &source, &mut target)
            .unwrap();
        assert_eq!(outcome.copied_extents, 2);
        assert_eq!(target.read(0, 24).unwrap(), source.read(0, 24).unwrap());
    }

    #[test]
    fn drives_the_planner_through_fence_and_final_delta() {
        let mut source = store();
        source.write(0, &[1; 16]).unwrap();
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let (mut planner, commands) = Stage1Migration::start(Stage1Config::new(4, 2));
        assert_eq!(commands, vec![Stage1Command::CopyDelta { round: 1 }]);

        // Round 1: executor event feeds the planner, which fences because
        // nothing was dirtied after the snapshot.
        let outcome = executor
            .execute_batched(commands[0], &source, &mut target)
            .unwrap();
        let commands = planner.handle(outcome.event);
        assert_eq!(commands, vec![Stage1Command::FenceSource]);

        // Source writes once more before the fence lands, then stops.
        source.write(8, &[2; 8]).unwrap();
        let commands = planner.handle(Stage1Event::SourceFenced);
        assert_eq!(commands, vec![Stage1Command::CopyFinalDelta]);
        let outcome = executor
            .execute_batched(commands[0], &source, &mut target)
            .unwrap();
        assert_eq!(outcome.copied_extents, 1); // only the re-dirtied extent
        assert_eq!(outcome.copied_generation, source.generation());
        let commands = planner.handle(outcome.event);
        assert_eq!(commands, vec![Stage1Command::VerifyTarget]);
        assert_eq!(target.read(0, 16).unwrap(), source.read(0, 16).unwrap());
        assert_eq!(target.generation(), source.generation());
    }
    fn source_with_extents(n: usize) -> ExtentStore<MemBackend> {
        let mut source = store();
        for i in 0..n {
            source.write((i * 8) as u64, &[i as u8 + 1; 8]).unwrap();
        }
        source
    }

    #[test]
    fn batched_copy_respects_bound_and_copies_across_batches() {
        let source = source_with_extents(5);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let mut batched = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2)
            .unwrap();
        assert_eq!(batched.total_extents(), 5);
        assert_eq!(batched.batch_extents(), 2);

        let mut batch_sizes = Vec::new();
        let outcome = loop {
            let batch = batched.next_batch(&source).unwrap().unwrap();
            assert!(batch.copied_extents() <= 2, "batch exceeds the bound");
            batch_sizes.push(batch.copied_extents());
            let last = batch.is_last();
            match executor.apply_batch(batch, &mut target).unwrap() {
                BatchOutcome::InProgress { next_index, .. } => {
                    assert!(!last);
                    assert_eq!(next_index, batch_sizes.len());
                    // Intermediate batches move neither the target
                    // generation nor the executor's copied generation.
                    assert_eq!(target.generation(), 0);
                    assert_eq!(executor.copied_generation(), 0);
                }
                BatchOutcome::Completed(outcome) => {
                    assert!(last);
                    break outcome;
                }
                other => panic!("unexpected batch outcome: {other:?}"),
            }
        };
        assert_eq!(batch_sizes, vec![2, 2, 1]);
        assert!(batched.next_batch(&source).unwrap().is_none());
        assert_eq!(outcome.copied_extents, 5);
        assert_eq!(outcome.copied_generation, source.generation());
        assert_eq!(outcome.disposition, CopyDisposition::Applied);
        assert_eq!(
            outcome.event,
            Stage1Event::DeltaCopied {
                round: 1,
                dirty_extents: 0
            }
        );
        assert_eq!(target.read(0, 40).unwrap(), source.read(0, 40).unwrap());
        assert_eq!(target.generation(), source.generation());
    }

    #[test]
    fn batched_failure_mid_step_leaves_step_retryable_and_retry_converges() {
        let mut source = source_with_extents(5);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let mut batched = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2)
            .unwrap();
        let first = batched.next_batch(&source).unwrap().unwrap();
        assert!(matches!(
            executor.apply_batch(first, &mut target).unwrap(),
            BatchOutcome::InProgress { .. }
        ));

        // Corrupt an extent in a later batch after preparation: pulling
        // that batch fails, the step stays uncompleted, and neither the
        // copied generation nor the target generation has moved.
        source.backend_mut().blob_mut(ExtentId(3)).unwrap()[0] ^= 0xFF;
        assert_eq!(
            batched.next_batch(&source),
            Err(CopyError::Volume(VolumeError::Corrupt(ExtentId(3))))
        );
        assert_eq!(executor.copied_generation(), 0);
        assert_eq!(target.generation(), 0);

        // Repair, abandon the part-applied step, and retry it whole: the
        // target converges byte-identically to the source.
        source.backend_mut().blob_mut(ExtentId(3)).unwrap()[0] ^= 0xFF;
        executor.reset_batched();
        let outcome = executor
            .execute_batched_with_batch_size(
                Stage1Command::CopyDelta { round: 1 },
                &source,
                &mut target,
                2,
            )
            .unwrap();
        assert_eq!(outcome.disposition, CopyDisposition::Applied);
        assert_eq!(outcome.copied_extents, 5);
        assert_eq!(target.read(0, 40).unwrap(), source.read(0, 40).unwrap());
        assert_eq!(target.generation(), source.generation());
    }

    #[test]
    fn batched_prepare_validates_before_touching_target() {
        let mut source = source_with_extents(3);
        source.backend_mut().blob_mut(ExtentId(2)).unwrap()[0] ^= 0xFF;
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        // A corrupt dirty extent fails preparation itself, so no batch is
        // ever handed out and the target is untouched.
        assert_eq!(
            executor.prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2),
            Err(CopyError::Volume(VolumeError::Corrupt(ExtentId(2))))
        );
        assert_eq!(target.generation(), 0);
        assert_eq!(target.size(), 0);
        assert_eq!(executor.copied_generation(), 0);

        // The step was not marked completed or left in flight: repair and
        // retry without a reset.
        source.backend_mut().blob_mut(ExtentId(2)).unwrap()[0] ^= 0xFF;
        let outcome = executor
            .execute_batched_with_batch_size(
                Stage1Command::CopyDelta { round: 1 },
                &source,
                &mut target,
                2,
            )
            .unwrap();
        assert_eq!(outcome.disposition, CopyDisposition::Applied);
        assert_eq!(target.read(0, 24).unwrap(), source.read(0, 24).unwrap());
    }

    #[test]
    fn batched_diverged_target_and_mismatched_extent_size_are_refused() {
        let source = source_with_extents(3);
        let mut executor = Stage1CopyExecutor::new();

        let mut diverged = store();
        diverged.write(0, &[7; 8]).unwrap();
        let mut batched = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2)
            .unwrap();
        let first = batched.next_batch(&source).unwrap().unwrap();
        assert_eq!(
            executor.apply_batch(first, &mut diverged),
            Err(CopyError::TargetDiverged {
                copied_generation: 0,
                target_generation: 1
            })
        );
        assert_eq!(diverged.read(0, 8).unwrap(), vec![7; 8]);
        assert_eq!(executor.copied_generation(), 0);

        // The refusal left nothing in flight: the same step applies to a
        // sound target without a reset.
        let mut target = store();
        let outcome = executor
            .execute_batched_with_batch_size(
                Stage1Command::CopyDelta { round: 1 },
                &source,
                &mut target,
                2,
            )
            .unwrap();
        assert_eq!(outcome.disposition, CopyDisposition::Applied);

        // Extent-size mismatch is refused on the first batch too.
        let source = source_with_extents(3);
        let mut executor = Stage1CopyExecutor::new();
        let mut mismatched = ExtentStore::with_extent_size(MemBackend::new(), 16).unwrap();
        let mut batched = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2)
            .unwrap();
        let first = batched.next_batch(&source).unwrap().unwrap();
        assert_eq!(
            executor.apply_batch(first, &mut mismatched),
            Err(CopyError::ExtentSizeMismatch {
                source: 8,
                target: 16
            })
        );
        assert_eq!(mismatched.generation(), 0);
        assert_eq!(executor.copied_generation(), 0);
    }

    #[test]
    fn batched_duplicate_step_and_batch_copy_nothing() {
        let source = source_with_extents(3);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let mut batched = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2)
            .unwrap();
        let first = batched.next_batch(&source).unwrap().unwrap();
        executor.apply_batch(first.clone(), &mut target).unwrap();
        // A re-delivered batch is acknowledged without re-copying.
        assert_eq!(
            executor.apply_batch(first, &mut target).unwrap(),
            BatchOutcome::InProgress {
                copied_extents: 0,
                next_index: 1
            }
        );
        let last = batched.next_batch(&source).unwrap().unwrap();
        assert!(matches!(
            executor.apply_batch(last, &mut target).unwrap(),
            BatchOutcome::Completed(_)
        ));

        // The target goes live; a duplicate delivery of the completed
        // step prepares to one empty batch and copies nothing.
        target.write(0, &[7; 8]).unwrap();
        let live_generation = target.generation();
        let mut duplicate = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2)
            .unwrap();
        assert_eq!(duplicate.total_extents(), 0);
        let batch = duplicate.next_batch(&source).unwrap().unwrap();
        assert_eq!(batch.copied_extents(), 0);
        assert!(batch.is_last());
        match executor.apply_batch(batch, &mut target).unwrap() {
            BatchOutcome::Duplicate(outcome) => {
                assert_eq!(outcome.copied_extents, 0);
                assert_eq!(outcome.disposition, CopyDisposition::Duplicate);
            }
            other => panic!("unexpected batch outcome: {other:?}"),
        }
        assert_eq!(target.read(0, 8).unwrap(), vec![7; 8]);
        assert_eq!(target.generation(), live_generation);
    }

    #[test]
    fn batched_out_of_order_and_interleaved_steps_are_refused() {
        let mut source = source_with_extents(5);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let mut batched = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2)
            .unwrap();
        let first = batched.next_batch(&source).unwrap().unwrap();
        let second = batched.next_batch(&source).unwrap().unwrap();
        // Skipping the first batch installs nothing.
        assert_eq!(
            executor.apply_batch(second.clone(), &mut target),
            Err(CopyError::BatchOutOfOrder {
                expected: 0,
                got: 1
            })
        );
        executor.apply_batch(first, &mut target).unwrap();

        // While round 1 is in flight, another step's batch (and an
        // in-process batched copy) cannot interleave with it.
        source.write(40, &[9; 8]).unwrap();
        let mut other = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 2 }, &source, 2)
            .unwrap();
        let other_first = other.next_batch(&source).unwrap().unwrap();
        assert_eq!(
            executor.apply_batch(other_first, &mut target),
            Err(CopyError::BatchedCopyInFlight {
                step: CopyStep::Delta { round: 1 }
            })
        );
        assert_eq!(
            executor.execute_batched(Stage1Command::CopyDelta { round: 2 }, &source, &mut target),
            Err(CopyError::BatchedCopyInFlight {
                step: CopyStep::Delta { round: 1 }
            })
        );

        // The in-flight step still finishes normally afterwards.
        executor.apply_batch(second, &mut target).unwrap();
        let last = batched.next_batch(&source).unwrap().unwrap();
        assert!(matches!(
            executor.apply_batch(last, &mut target).unwrap(),
            BatchOutcome::Completed(_)
        ));
        assert_eq!(target.read(0, 40).unwrap(), source.read(0, 40).unwrap());
    }

    #[test]
    fn batched_mixed_batch_size_interleave_cannot_skip_extents() {
        // A step started with one batch size, then re-prepared (the
        // retry/re-delivery shape) with a different size: the second
        // prepare's batches partition the extents differently, so
        // applying one at the in-flight index must not complete the
        // step with an extent silently skipped.
        let source = source_with_extents(5);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let mut narrow = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2)
            .unwrap();
        let first = narrow.next_batch(&source).unwrap().unwrap();
        executor.apply_batch(first.clone(), &mut target).unwrap();
        // Same-geometry re-delivery still acknowledges without copying.
        assert_eq!(
            executor.apply_batch(first, &mut target).unwrap(),
            BatchOutcome::InProgress {
                copied_extents: 0,
                next_index: 1
            }
        );

        let mut wide = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 3)
            .unwrap();
        let _wide_first = wide.next_batch(&source).unwrap().unwrap();
        let wide_last = wide.next_batch(&source).unwrap().unwrap();
        assert!(wide_last.is_last());
        // Extents 3 and 4 at index 1: accepting this would complete
        // with extent 2 never installed.
        assert_eq!(
            executor.apply_batch(wide_last, &mut target),
            Err(CopyError::BatchGeometryMismatch {
                expected_batch_extents: 2,
                expected_total_extents: 5,
                got_batch_extents: 3,
                got_total_extents: 5,
            })
        );
        assert_eq!(executor.copied_generation(), 0);
        assert_eq!(target.generation(), 0);

        // Recovery: abandon the in-flight step and retry it whole at
        // the new batch size; the target converges byte-identically.
        executor.reset_batched();
        let outcome = executor
            .execute_batched_with_batch_size(
                Stage1Command::CopyDelta { round: 1 },
                &source,
                &mut target,
                3,
            )
            .unwrap();
        assert_eq!(outcome.copied_extents, 5);
        assert_eq!(target.read(0, 40).unwrap(), source.read(0, 40).unwrap());

        // The mirror interleave (wide first, then narrow) is refused
        // too, and the in-flight step still finishes normally after.
        let source = source_with_extents(5);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let mut wide = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 3)
            .unwrap();
        let wide_first = wide.next_batch(&source).unwrap().unwrap();
        executor.apply_batch(wide_first, &mut target).unwrap();
        let mut narrow = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2)
            .unwrap();
        let _narrow_first = narrow.next_batch(&source).unwrap().unwrap();
        let narrow_second = narrow.next_batch(&source).unwrap().unwrap();
        assert_eq!(
            executor.apply_batch(narrow_second, &mut target),
            Err(CopyError::BatchGeometryMismatch {
                expected_batch_extents: 3,
                expected_total_extents: 5,
                got_batch_extents: 2,
                got_total_extents: 5,
            })
        );
        assert_eq!(executor.copied_generation(), 0);

        let wide_last = wide.next_batch(&source).unwrap().unwrap();
        match executor.apply_batch(wide_last, &mut target).unwrap() {
            BatchOutcome::Completed(outcome) => assert_eq!(outcome.copied_extents, 5),
            other => panic!("unexpected batch outcome: {other:?}"),
        }
        assert_eq!(target.read(0, 40).unwrap(), source.read(0, 40).unwrap());
    }

    #[test]
    fn batched_stale_snapshot_does_not_overwrite_newer_target() {
        let mut source = store();
        source.write(0, &[1; 16]).unwrap(); // generation 1
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let mut stale = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 1)
            .unwrap();
        source.write(0, &[2; 8]).unwrap(); // generation 2
        executor
            .execute_batched(Stage1Command::CopyDelta { round: 2 }, &source, &mut target)
            .unwrap();
        assert_eq!(target.read(0, 8).unwrap(), vec![2; 8]);

        // The delayed batched round 1 lands now: ack stale, no overwrite.
        let batch = stale.next_batch(&source).unwrap().unwrap();
        match executor.apply_batch(batch, &mut target).unwrap() {
            BatchOutcome::Stale(outcome) => {
                assert_eq!(outcome.copied_extents, 0);
                assert_eq!(outcome.copied_generation, 2);
            }
            other => panic!("unexpected batch outcome: {other:?}"),
        }
        assert_eq!(target.read(0, 8).unwrap(), vec![2; 8]);
        assert_eq!(target.generation(), 2);
    }

    #[test]
    fn stale_final_delta_during_in_flight_final_delta_does_not_destroy_it() {
        // A final delta prepared at generation 1 is held back while delta
        // rounds advance the copied generation past it; a newer final
        // delta then starts applying in batches. Delivering the held
        // stale copy mid-flight must acknowledge it without clearing the
        // in-flight position or marking the final delta completed, or the
        // live copy's remaining batches would dedupe as duplicates and
        // their extents would never install.
        {
            let mut source = store();
            source.write(0, &[1; 8]).unwrap(); // generation 1
            let mut target = store();
            let mut executor = Stage1CopyExecutor::new();
            let mut held_batched = executor
                .prepare_batched_with_batch_size(CopyStep::FinalDelta, &source, 2)
                .unwrap();
            let held_batch = held_batched.next_batch(&source).unwrap().unwrap();

            // Advance the copied generation past the held snapshot.
            source.write(0, &[2; 8]).unwrap(); // generation 2
            executor
                .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
                .unwrap();
            assert_eq!(executor.copied_generation(), 2);

            // Five extents dirtied since then; the live final delta
            // starts applying in batches of two.
            for i in 0..5 {
                source.write((i * 8) as u64, &[i as u8 + 3; 8]).unwrap();
            }
            let mut live = executor
                .prepare_batched_with_batch_size(CopyStep::FinalDelta, &source, 2)
                .unwrap();
            assert_eq!(live.total_extents(), 5);
            let first = live.next_batch(&source).unwrap().unwrap();
            assert!(matches!(
                executor.apply_batch(first, &mut target).unwrap(),
                BatchOutcome::InProgress { .. }
            ));

            // The held stale copy lands now: ack stale, destroy nothing.
            match executor.apply_batch(held_batch, &mut target).unwrap() {
                BatchOutcome::Stale(outcome) => {
                    assert_eq!(outcome.copied_extents, 0);
                    assert_eq!(outcome.copied_generation, 2);
                }
                other => panic!("unexpected batch outcome: {other:?}"),
            }

            // The live final delta still completes with every extent.
            let outcome = loop {
                let batch = live.next_batch(&source).unwrap().unwrap();
                match executor.apply_batch(batch, &mut target).unwrap() {
                    BatchOutcome::InProgress { .. } => {}
                    BatchOutcome::Completed(outcome) => break outcome,
                    other => panic!("unexpected batch outcome: {other:?}"),
                }
            };
            assert_eq!(outcome.disposition, CopyDisposition::Applied);
            assert_eq!(outcome.copied_extents, 5);
            assert_eq!(outcome.event, Stage1Event::FinalDeltaCopied);
            assert_eq!(outcome.copied_generation, source.generation());
            assert_eq!(target.read(0, 40).unwrap(), source.read(0, 40).unwrap());
            assert_eq!(target.generation(), source.generation());
        }
    }

    #[test]
    fn execute_batched_default_bound_and_zero_batch_size() {
        // More extents than the default bound, copied in one call.
        let n = DEFAULT_BATCH_EXTENTS + 3;
        let source = source_with_extents(n);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let outcome = executor
            .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap();
        assert_eq!(outcome.copied_extents, n);
        assert_eq!(
            target.read(0, n * 8).unwrap(),
            source.read(0, n * 8).unwrap()
        );

        // A zero batch size is clamped to one extent per batch.
        let source = source_with_extents(3);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let mut batched = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 0)
            .unwrap();
        assert_eq!(batched.batch_extents(), 1);
        let mut sizes = Vec::new();
        while let Some(batch) = batched.next_batch(&source).unwrap() {
            sizes.push(batch.copied_extents());
            executor.apply_batch(batch, &mut target).unwrap();
        }
        assert_eq!(sizes, vec![1, 1, 1]);
        assert_eq!(target.read(0, 24).unwrap(), source.read(0, 24).unwrap());

        // An empty dirty set still completes the step and moves the
        // generation via a single empty final batch.
        let mut source = store();
        source.write(0, &[1; 8]).unwrap();
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        executor
            .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap();
        source.write(8, &[2; 8]).unwrap();
        // Round 2 copies the new extent; the final delta then has
        // nothing dirty but must still complete.
        executor
            .execute_batched(Stage1Command::CopyDelta { round: 2 }, &source, &mut target)
            .unwrap();
        let outcome = executor
            .execute_batched(Stage1Command::CopyFinalDelta, &source, &mut target)
            .unwrap();
        assert_eq!(outcome.event, Stage1Event::FinalDeltaCopied);
        assert_eq!(outcome.copied_extents, 0);
        assert_eq!(outcome.copied_generation, source.generation());
    }
    #[test]
    fn batched_refreshed_dirty_count_includes_writes_during_shipping() {
        let mut source = source_with_extents(3);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let mut batched = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2)
            .unwrap();
        let first = batched.next_batch(&source).unwrap().unwrap();
        executor.apply_batch(first, &mut target).unwrap();
        // Source writes a new extent while batches are in flight.
        source.write(24, &[9; 8]).unwrap();
        batched.refresh_dirty_extents(&source);
        let last = batched.next_batch(&source).unwrap().unwrap();
        match executor.apply_batch(last, &mut target).unwrap() {
            BatchOutcome::Completed(outcome) => {
                assert_eq!(
                    outcome.event,
                    Stage1Event::DeltaCopied {
                        round: 1,
                        dirty_extents: 1
                    }
                );
            }
            other => panic!("unexpected batch outcome: {other:?}"),
        }
        // The next round copies exactly that extent.
        let outcome = executor
            .execute_batched_with_batch_size(
                Stage1Command::CopyDelta { round: 2 },
                &source,
                &mut target,
                2,
            )
            .unwrap();
        assert_eq!(outcome.copied_extents, 1);
        assert_eq!(target.read(0, 32).unwrap(), source.read(0, 32).unwrap());
    }

    #[test]
    fn duplicate_step_with_large_dirty_set_still_acknowledges() {
        // Larger than the removed one-call form's cap
        // (4 * DEFAULT_BATCH_EXTENTS = 64 extents).
        let n = DEFAULT_BATCH_EXTENTS * 4 + 1;
        let mut source = source_with_extents(n);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        executor
            .execute_batched(Stage1Command::CopyFinalDelta, &source, &mut target)
            .unwrap();
        // Dirty a fresh large set after the final delta: a delayed
        // duplicate must still ack without depending on the source.
        for i in 0..n {
            source.write((i * 8) as u64, &[0xAB; 8]).unwrap();
        }
        let mut prepared = executor
            .prepare_batched(CopyStep::Delta { round: 1 }, &source)
            .unwrap();
        assert_eq!(prepared.total_extents(), 0);
        let outcome = apply_batched_copy(&mut executor, &mut prepared, &source, &mut target);
        assert_eq!(outcome.disposition, CopyDisposition::Duplicate);
        assert_eq!(outcome.copied_extents, 0);
    }

    #[test]
    fn batched_copy_larger_than_the_old_one_call_cap_copies_every_extent() {
        // Larger than the removed one-call form's cap
        // (4 * DEFAULT_BATCH_EXTENTS = 64 extents): the batched form
        // copies it whole, one batch at a time.
        let n = DEFAULT_BATCH_EXTENTS * 4 + 1;
        let source = source_with_extents(n);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let outcome = executor
            .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap();
        assert_eq!(outcome.disposition, CopyDisposition::Applied);
        assert_eq!(outcome.copied_extents, n);
        assert_eq!(outcome.copied_generation, source.generation());
        let bytes = n * 8;
        assert_eq!(
            target.read(0, bytes).unwrap(),
            source.read(0, bytes).unwrap()
        );
    }

    #[test]
    fn stale_step_with_large_dirty_set_acknowledges_without_reading() {
        // Advance the copied generation past a second source's snapshot,
        // whose dirty set is large and corrupt: preparing the stale step
        // must ack without reading payloads.
        let n = DEFAULT_BATCH_EXTENTS * 4 + 1;
        let mut source = source_with_extents(n);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let newer = source_with_extents(n + 1);
        executor
            .execute_batched(Stage1Command::CopyDelta { round: 2 }, &newer, &mut target)
            .unwrap();
        source.backend_mut().blob_mut(ExtentId(0)).unwrap()[0] ^= 0xFF;
        let mut prepared = executor
            .prepare_batched(CopyStep::Delta { round: 1 }, &source)
            .unwrap();
        assert_eq!(prepared.total_extents(), 0);
        let outcome = apply_batched_copy(&mut executor, &mut prepared, &source, &mut target);
        assert_eq!(outcome.disposition, CopyDisposition::Stale);
        assert_eq!(outcome.copied_extents, 0);
    }

    #[test]
    fn snapshot_restore_preserves_completed_step_dedupe() {
        let mut source = store();
        source.write(0, &[1; 8]).unwrap(); // generation 1
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        executor
            .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap();
        source.write(0, &[2; 8]).unwrap(); // generation 2
        executor
            .execute_batched(Stage1Command::CopyDelta { round: 2 }, &source, &mut target)
            .unwrap();

        // Deterministic: the same state snapshots to the same bytes.
        let snapshot = executor.snapshot_state();
        assert_eq!(snapshot, executor.snapshot_state());

        // A restarted executor restored from the snapshot resumes
        // dedupe: re-delivered completed rounds acknowledge without
        // copying, even over a target that has since gone live.
        let mut restarted = Stage1CopyExecutor::new();
        restarted.restore_state(&snapshot).unwrap();
        assert_eq!(restarted.copied_generation(), 2);
        assert_eq!(restarted.snapshot_state(), snapshot);
        target.write(0, &[7; 8]).unwrap();
        for round in [1, 2] {
            let outcome = restarted
                .execute_batched(Stage1Command::CopyDelta { round }, &source, &mut target)
                .unwrap();
            assert_eq!(outcome.disposition, CopyDisposition::Duplicate);
            assert_eq!(outcome.copied_extents, 0);
            assert_eq!(target.read(0, 8).unwrap(), vec![7; 8]);
        }

        // Final-delta completion survives too: after it, any delta is a
        // delayed duplicate.
        let mut source = store();
        source.write(0, &[1; 8]).unwrap();
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        executor
            .execute_batched(Stage1Command::CopyFinalDelta, &source, &mut target)
            .unwrap();
        let mut restarted = Stage1CopyExecutor::new();
        restarted.restore_state(&executor.snapshot_state()).unwrap();
        target.write(0, &[7; 8]).unwrap();
        for command in [
            Stage1Command::CopyFinalDelta,
            Stage1Command::CopyDelta { round: 9 },
        ] {
            let outcome = restarted
                .execute_batched(command, &source, &mut target)
                .unwrap();
            assert_eq!(outcome.disposition, CopyDisposition::Duplicate);
            assert_eq!(target.read(0, 8).unwrap(), vec![7; 8]);
        }

        // The empty state round-trips as well.
        let mut restarted = Stage1CopyExecutor::new();
        restarted
            .restore_state(&Stage1CopyExecutor::new().snapshot_state())
            .unwrap();
        assert_eq!(restarted.copied_generation(), 0);
    }

    #[test]
    fn corrupt_snapshots_are_rejected_without_mutating_state() {
        // A valid snapshot with two completed rounds to mutate.
        let mut source = store();
        source.write(0, &[1; 8]).unwrap();
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        executor
            .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap();
        source.write(0, &[2; 8]).unwrap();
        executor
            .execute_batched(Stage1Command::CopyDelta { round: 3 }, &source, &mut target)
            .unwrap();
        let valid = executor.snapshot_state();
        let header = EXECUTOR_SNAPSHOT_HEADER_LEN;

        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        let mut bad_version = valid.clone();
        bad_version[4] = EXECUTOR_SNAPSHOT_VERSION + 1;
        let mut bad_flags = valid.clone();
        bad_flags[5] = 0b1000_0000;
        let mut huge_count = valid.clone();
        huge_count[14..18].copy_from_slice(&u32::MAX.to_be_bytes());
        let mut round_zero = valid.clone();
        round_zero[header..header + 4].copy_from_slice(&0u32.to_be_bytes());
        let mut duplicate_round = valid.clone();
        duplicate_round[header + 4..header + 8].copy_from_slice(&valid[header..header + 4]);
        let mut out_of_order = valid.clone();
        out_of_order[header..header + 4].copy_from_slice(&valid[header + 4..header + 8]);
        out_of_order[header + 4..header + 8].copy_from_slice(&valid[header..header + 4]);
        let mut trailing = valid.clone();
        trailing.push(0);

        let cases: Vec<(Vec<u8>, ExecutorSnapshotError)> = vec![
            (
                vec![0; MAX_EXECUTOR_SNAPSHOT_BYTES + 1],
                ExecutorSnapshotError::TooLarge {
                    len: MAX_EXECUTOR_SNAPSHOT_BYTES + 1,
                },
            ),
            (Vec::new(), ExecutorSnapshotError::BadMagic),
            (bad_magic, ExecutorSnapshotError::BadMagic),
            (
                valid[..header - 1].to_vec(),
                ExecutorSnapshotError::Truncated,
            ),
            (
                valid[..valid.len() - 1].to_vec(),
                ExecutorSnapshotError::Truncated,
            ),
            (huge_count, ExecutorSnapshotError::Truncated),
            (trailing, ExecutorSnapshotError::TrailingBytes),
            (
                bad_version,
                ExecutorSnapshotError::UnsupportedVersion(EXECUTOR_SNAPSHOT_VERSION + 1),
            ),
            (bad_flags, ExecutorSnapshotError::InvalidFlags(0b1000_0000)),
            (round_zero, ExecutorSnapshotError::InvalidRound(0)),
            (duplicate_round, ExecutorSnapshotError::InvalidRound(1)),
            (out_of_order, ExecutorSnapshotError::InvalidRound(1)),
        ];

        // The victim holds different state (round 1 at generation 1);
        // no rejected snapshot may disturb it.
        let mut victim = Stage1CopyExecutor::new();
        let mut victim_target = store();
        let mut victim_source = store();
        victim_source.write(0, &[1; 8]).unwrap();
        victim
            .execute_batched(
                Stage1Command::CopyDelta { round: 1 },
                &victim_source,
                &mut victim_target,
            )
            .unwrap();
        let before = victim.snapshot_state();
        for (bytes, expected) in cases {
            assert_eq!(victim.restore_state(&bytes), Err(expected));
            assert_eq!(victim.snapshot_state(), before);
            assert_eq!(victim.copied_generation(), 1);
        }
    }

    /// An executor with round 1 completed and a tracker holding two
    /// recorded copy rounds and two connection lifetimes, so its
    /// derived config differs from the fixed default.
    fn executor_with_recorded_tracker() -> Stage1CopyExecutor {
        let mut source = store();
        source.write(0, &[1; 8]).unwrap();
        let mut target = store();
        let mut executor = Stage1CopyExecutor::with_tracker(MeasurementTracker::new());
        executor
            .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap();
        let tracker = executor.tracker_mut().unwrap();
        assert!(tracker.record_copy_round(CopyRoundSample {
            copied_extents: 60,
            dirty_extents: 30,
            extent_size_bytes: 8,
            started_ms: 0,
            finished_ms: 10,
        }));
        assert!(tracker.record_copy_round(CopyRoundSample {
            copied_extents: 30,
            dirty_extents: 15,
            extent_size_bytes: 8,
            started_ms: 10,
            finished_ms: 20,
        }));
        assert!(tracker.record_connection(0, 5_000));
        assert!(tracker.record_connection(1_000, 9_000));
        executor
    }

    #[test]
    fn snapshot_restore_preserves_attached_tracker() {
        let executor = executor_with_recorded_tracker();
        let derived = executor.next_stage1_config(100).unwrap();
        assert_ne!(derived, Stage1Config::default());
        let snapshot = executor.snapshot_state();
        assert_eq!(snapshot[4], EXECUTOR_SNAPSHOT_VERSION);
        assert_ne!(snapshot[5] & EXECUTOR_SNAPSHOT_FLAG_TRACKER_PRESENT, 0);

        // A restarted executor with no tracker of its own resumes both
        // dedupe and tuning from the snapshot alone.
        let mut restarted = Stage1CopyExecutor::new();
        restarted.restore_state(&snapshot).unwrap();
        assert_eq!(restarted.copied_generation(), 1);
        let tracker = restarted.tracker().expect("tracker restored");
        assert_eq!(tracker.copy_rounds(), 2);
        assert_eq!(tracker.connection_lifetimes_ms(), &[5_000, 8_000]);
        assert_eq!(restarted.next_stage1_config(100), Some(derived));
        // Restoring then re-snapshotting is byte-identical.
        assert_eq!(restarted.snapshot_state(), snapshot);

        // The snapshot's tracker replaces one already attached rather
        // than merging into it.
        let mut restarted = Stage1CopyExecutor::with_tracker(MeasurementTracker::new());
        restarted.restore_state(&snapshot).unwrap();
        assert_eq!(restarted.tracker().unwrap().copy_rounds(), 2);
        assert_eq!(restarted.snapshot_state(), snapshot);
    }

    #[test]
    fn snapshot_records_tracker_absence_explicitly() {
        // No tracker attached: the flag bit is clear and restoring
        // detaches a tracker the target executor had, so absence is
        // not mistaken for "keep whatever was there".
        let mut source = store();
        source.write(0, &[1; 8]).unwrap();
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        executor
            .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap();
        let snapshot = executor.snapshot_state();
        assert_eq!(snapshot[5] & EXECUTOR_SNAPSHOT_FLAG_TRACKER_PRESENT, 0);

        let mut restarted = executor_with_recorded_tracker();
        restarted.restore_state(&snapshot).unwrap();
        assert!(restarted.tracker().is_none());
        assert_eq!(restarted.next_stage1_config(100), None);
        assert_eq!(restarted.snapshot_state(), snapshot);

        // An attached but empty tracker is a different state from no
        // tracker, and the snapshot keeps them distinct.
        let empty_tracker = Stage1CopyExecutor::with_tracker(MeasurementTracker::new());
        let snapshot = empty_tracker.snapshot_state();
        assert_ne!(snapshot[5] & EXECUTOR_SNAPSHOT_FLAG_TRACKER_PRESENT, 0);
        let mut restarted = Stage1CopyExecutor::new();
        restarted.restore_state(&snapshot).unwrap();
        assert_eq!(restarted.tracker().unwrap().copy_rounds(), 0);
        assert_eq!(restarted.snapshot_state(), snapshot);
    }

    #[test]
    fn version1_snapshot_restores_with_no_tracker() {
        // Hand-built format v1 bytes (no tracker section existed):
        // final delta done, copied generation 7, rounds 1 and 3.
        let mut v1 = Vec::new();
        v1.extend_from_slice(b"FLCE");
        v1.push(1);
        v1.push(EXECUTOR_SNAPSHOT_FLAG_FINAL_DELTA_DONE);
        v1.extend_from_slice(&7u64.to_be_bytes());
        v1.extend_from_slice(&2u32.to_be_bytes());
        v1.extend_from_slice(&1u32.to_be_bytes());
        v1.extend_from_slice(&3u32.to_be_bytes());

        // An upgrade keeps the dedupe state; the tracker is absent,
        // detaching any the target executor had.
        let mut restarted = executor_with_recorded_tracker();
        restarted.restore_state(&v1).unwrap();
        assert_eq!(restarted.copied_generation(), 7);
        assert!(restarted.tracker().is_none());
        // The next snapshot is format v2 and round-trips.
        let snapshot = restarted.snapshot_state();
        assert_eq!(snapshot[4], EXECUTOR_SNAPSHOT_VERSION);
        let mut again = Stage1CopyExecutor::new();
        again.restore_state(&snapshot).unwrap();
        assert_eq!(again.snapshot_state(), snapshot);

        // Dedupe survived: after the final delta, any delta is a
        // delayed duplicate.
        let mut source = store();
        source.write(0, &[1; 8]).unwrap();
        let mut target = store();
        let outcome = restarted
            .execute_batched(Stage1Command::CopyDelta { round: 9 }, &source, &mut target)
            .unwrap();
        assert_eq!(outcome.disposition, CopyDisposition::Duplicate);

        // The tracker-present bit is reserved in v1, not a section
        // marker an old snapshot could carry.
        let mut v1_with_tracker_bit = v1;
        v1_with_tracker_bit[5] |= EXECUTOR_SNAPSHOT_FLAG_TRACKER_PRESENT;
        assert_eq!(
            Stage1CopyExecutor::new().restore_state(&v1_with_tracker_bit),
            Err(ExecutorSnapshotError::InvalidFlags(
                EXECUTOR_SNAPSHOT_FLAG_FINAL_DELTA_DONE | EXECUTOR_SNAPSHOT_FLAG_TRACKER_PRESENT
            ))
        );
    }

    #[test]
    fn corrupt_tracker_section_is_rejected_without_mutating_state() {
        let valid = executor_with_recorded_tracker().snapshot_state();
        // One completed round precedes the tracker section.
        let section = EXECUTOR_SNAPSHOT_HEADER_LEN + 4;
        let section_len =
            u32::from_be_bytes(valid[section..section + 4].try_into().unwrap()) as usize;
        assert_eq!(valid.len(), section + 4 + section_len);

        let mut bad_checksum = valid.clone();
        *bad_checksum.last_mut().unwrap() ^= 0xFF;
        let mut bad_tracker_version = valid.clone();
        bad_tracker_version[section + 4 + 4] = 99;
        let mut bad_tracker_magic = valid.clone();
        bad_tracker_magic[section + 4] = b'X';
        let mut length_too_long = valid.clone();
        length_too_long[section..section + 4]
            .copy_from_slice(&((section_len + 1) as u32).to_be_bytes());
        let mut length_too_short = valid.clone();
        length_too_short[section..section + 4]
            .copy_from_slice(&((section_len - 1) as u32).to_be_bytes());
        let mut trailing = valid.clone();
        trailing.push(0);
        // Tracker flag set on a snapshot with no section after the
        // round entries.
        let mut flag_without_section = Stage1CopyExecutor::new().snapshot_state();
        flag_without_section[5] |= EXECUTOR_SNAPSHOT_FLAG_TRACKER_PRESENT;

        let cases: Vec<(Vec<u8>, ExecutorSnapshotError)> = vec![
            (
                bad_checksum,
                ExecutorSnapshotError::InvalidTrackerSection(MeasurementSnapshotError::BadChecksum),
            ),
            (
                bad_tracker_version,
                ExecutorSnapshotError::InvalidTrackerSection(
                    MeasurementSnapshotError::UnsupportedVersion(99),
                ),
            ),
            (
                bad_tracker_magic,
                ExecutorSnapshotError::InvalidTrackerSection(MeasurementSnapshotError::BadMagic),
            ),
            (length_too_long, ExecutorSnapshotError::Truncated),
            (
                valid[..valid.len() - 1].to_vec(),
                ExecutorSnapshotError::Truncated,
            ),
            (flag_without_section, ExecutorSnapshotError::Truncated),
            (length_too_short, ExecutorSnapshotError::TrailingBytes),
            (trailing, ExecutorSnapshotError::TrailingBytes),
        ];

        // No rejected snapshot may disturb the victim's dedupe state
        // or its tracker: a corrupt tracker section never restores
        // dedupe with a silently empty tracker.
        let mut victim = executor_with_recorded_tracker();
        let before = victim.snapshot_state();
        for (bytes, expected) in cases {
            assert_eq!(victim.restore_state(&bytes), Err(expected));
            assert_eq!(victim.snapshot_state(), before);
            assert_eq!(victim.tracker().unwrap().copy_rounds(), 2);
        }
    }

    #[test]
    fn in_flight_batched_copy_restarts_from_first_batch_after_restore() {
        let source = source_with_extents(5);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let mut batched = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2)
            .unwrap();
        let first = batched.next_batch(&source).unwrap().unwrap();
        assert!(matches!(
            executor.apply_batch(first, &mut target).unwrap(),
            BatchOutcome::InProgress { next_index: 1, .. }
        ));
        let second = batched.next_batch(&source).unwrap().unwrap();

        // Snapshot mid-flight and restore into a restarted executor:
        // the in-flight position does not survive, so the next batch
        // of the old delivery is refused expecting index 0 rather than
        // resumed — resuming would trust the target still holds the
        // first batch's payloads, which cannot be verified.
        let snapshot = executor.snapshot_state();
        let mut restarted = Stage1CopyExecutor::new();
        restarted.restore_state(&snapshot).unwrap();
        assert_eq!(
            restarted.apply_batch(second, &mut target),
            Err(CopyError::BatchOutOfOrder {
                expected: 0,
                got: 1
            })
        );

        // Retrying the whole step re-copies every batch and converges,
        // even onto a target that lost the intermediate payloads
        // entirely (a fresh store), where a resumed position would
        // have completed with the first batch's extents missing.
        let mut fresh_target = store();
        let outcome = restarted
            .execute_batched_with_batch_size(
                Stage1Command::CopyDelta { round: 1 },
                &source,
                &mut fresh_target,
                2,
            )
            .unwrap();
        assert_eq!(outcome.disposition, CopyDisposition::Applied);
        assert_eq!(outcome.copied_extents, 5);
        assert_eq!(
            fresh_target.read(0, 40).unwrap(),
            source.read(0, 40).unwrap()
        );

        // Restoring over an executor with a batched copy in flight
        // abandons that position too.
        let mut executor = Stage1CopyExecutor::new();
        let mut target = store();
        let mut batched = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2)
            .unwrap();
        let first = batched.next_batch(&source).unwrap().unwrap();
        executor.apply_batch(first, &mut target).unwrap();
        let second = batched.next_batch(&source).unwrap().unwrap();
        executor.restore_state(&snapshot).unwrap();
        assert_eq!(
            executor.apply_batch(second, &mut target),
            Err(CopyError::BatchOutOfOrder {
                expected: 0,
                got: 1
            })
        );
    }

    #[test]
    fn timed_rounds_feed_the_tracker_and_derive_the_next_config() {
        // Round 1 copies 60 extents of 8 bytes in 10 ms while the source
        // re-dirties 30; round 2 copies those 30 in 10 ms while 15 are
        // re-dirtied. No hand-recording: the timed applies feed the
        // tracker from what the executor observed.
        let mut source = source_with_extents(60);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::with_tracker(MeasurementTracker::new());
        assert_eq!(
            executor.next_stage1_config(100),
            Some(Stage1Config::default())
        );

        let mut prepared = executor
            .prepare_batched(CopyStep::Delta { round: 1 }, &source)
            .unwrap();
        for i in 0..30 {
            source.write((i * 8) as u64, &[9; 8]).unwrap();
        }
        prepared.refresh_dirty_extents(&source);
        let outcome =
            apply_batched_copy_timed(&mut executor, &mut prepared, &source, &mut target, 0, 10);
        assert_eq!(outcome.copied_extents, 60);
        assert_eq!(executor.tracker().unwrap().copy_rounds(), 1);
        // One round is below the tracker's minimum: still the default.
        assert_eq!(
            executor.next_stage1_config(100),
            Some(Stage1Config::default())
        );

        let mut prepared = executor
            .prepare_batched(CopyStep::Delta { round: 2 }, &source)
            .unwrap();
        for i in 0..15 {
            source.write((i * 8) as u64, &[7; 8]).unwrap();
        }
        prepared.refresh_dirty_extents(&source);
        let outcome =
            apply_batched_copy_timed(&mut executor, &mut prepared, &source, &mut target, 10, 20);
        assert_eq!(outcome.copied_extents, 30);

        // Copied 720 bytes and re-dirtied 360 bytes over 20 ms total.
        let tracker = executor.tracker().unwrap();
        assert_eq!(tracker.copy_rounds(), 2);
        assert_eq!(
            tracker.stage1_measurements(100),
            Some(Stage1Measurements {
                initial_dirty_extents: 60,
                dirty_bytes_per_sec: 18_000,
                extent_size_bytes: 8,
                copy_bandwidth_bytes_per_sec: 36_000,
                downtime_budget_ms: 100,
            })
        );
        // A fast link buys a far larger cutover threshold than the fixed
        // default's 16 extents: floor(36_000 * 0.1 / 8) = 450.
        let derived = executor.next_stage1_config(100).unwrap();
        assert_eq!(derived.cutover_threshold_extents(), 450);
        assert!(
            derived.cutover_threshold_extents()
                > Stage1Config::default().cutover_threshold_extents()
        );
        assert_eq!(derived.max_rounds(), 1);

        // The tracker carries into the next migration's executor.
        let carried = executor.take_tracker().unwrap();
        assert!(executor.tracker().is_none());
        assert_eq!(executor.next_stage1_config(100), None);
        let next = Stage1CopyExecutor::with_tracker(carried);
        assert_eq!(next.next_stage1_config(100), Some(derived));
    }

    #[test]
    fn failed_duplicate_final_and_badly_timed_rounds_record_nothing() {
        let mut source = store();
        source.write(0, &[1; 16]).unwrap();
        let mut target = store();
        let mut executor = Stage1CopyExecutor::with_tracker(MeasurementTracker::new());
        let rounds = |e: &Stage1CopyExecutor| e.tracker().unwrap().copy_rounds();

        // A failed round records nothing.
        source.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 0xFF;
        assert!(executor
            .execute_batched_timed(
                Stage1Command::CopyDelta { round: 1 },
                &source,
                &mut target,
                0,
                10
            )
            .is_err());
        assert_eq!(rounds(&executor), 0);
        source.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 0xFF;

        // Zero and negative durations apply but record nothing (the
        // tracker's inherited rule).
        executor
            .execute_batched_timed(
                Stage1Command::CopyDelta { round: 1 },
                &source,
                &mut target,
                100,
                100,
            )
            .unwrap();
        source.write(0, &[2; 8]).unwrap();
        executor
            .execute_batched_timed(
                Stage1Command::CopyDelta { round: 2 },
                &source,
                &mut target,
                200,
                100,
            )
            .unwrap();
        assert_eq!(rounds(&executor), 0);

        // A duplicate acknowledgement and the final delta record nothing.
        let outcome = executor
            .execute_batched_timed(
                Stage1Command::CopyDelta { round: 2 },
                &source,
                &mut target,
                300,
                400,
            )
            .unwrap();
        assert_eq!(outcome.disposition, CopyDisposition::Duplicate);
        source.write(8, &[3; 8]).unwrap();
        executor
            .execute_batched_timed(
                Stage1Command::CopyFinalDelta,
                &source,
                &mut target,
                400,
                500,
            )
            .unwrap();
        assert_eq!(rounds(&executor), 0);
        assert_eq!(
            executor.next_stage1_config(100),
            Some(Stage1Config::default())
        );
    }

    #[test]
    fn aborted_batched_round_records_nothing_until_it_completes() {
        let mut source = source_with_extents(5);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::with_tracker(MeasurementTracker::new());

        // Apply one batch, then abort the round: no sample.
        let mut batched = executor
            .prepare_batched_with_batch_size(CopyStep::Delta { round: 1 }, &source, 2)
            .unwrap();
        let first = batched.next_batch(&source).unwrap().unwrap();
        executor
            .apply_batch_timed(first, &mut target, 0, 10)
            .unwrap();
        executor.reset_batched();
        assert_eq!(executor.tracker().unwrap().copy_rounds(), 0);

        // Retrying the whole round batched records exactly one sample
        // covering all 5 extents, not one per batch.
        let outcome = executor
            .execute_batched_with_batch_size_timed(
                Stage1Command::CopyDelta { round: 1 },
                &source,
                &mut target,
                2,
                10,
                20,
            )
            .unwrap();
        assert_eq!(outcome.copied_extents, 5);
        assert_eq!(executor.tracker().unwrap().copy_rounds(), 1);

        // A second batched round makes the rate observable: 10 extents
        // of 8 bytes over 20 ms of round time is 4_000 bytes/s. A
        // per-batch sample would count 6 rounds and a different rate.
        for i in 0..5 {
            source.write((i * 8) as u64, &[9; 8]).unwrap();
        }
        executor
            .execute_batched_timed(
                Stage1Command::CopyDelta { round: 2 },
                &source,
                &mut target,
                20,
                30,
            )
            .unwrap();
        let tracker = executor.tracker().unwrap();
        assert_eq!(tracker.copy_rounds(), 2);
        assert_eq!(tracker.copy_bandwidth_bytes_per_sec(), Some(4_000));

        // An untimed round records nothing even with a tracker attached,
        // and restore leaves the tracker untouched.
        let snapshot = executor.snapshot_state();
        executor.restore_state(&snapshot).unwrap();
        assert_eq!(executor.tracker().unwrap().copy_rounds(), 2);
    }

    #[test]
    fn untracked_executor_timed_entry_points_still_copy() {
        let source = source_with_extents(3);
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let outcome = executor
            .execute_batched_timed(
                Stage1Command::CopyDelta { round: 1 },
                &source,
                &mut target,
                0,
                10,
            )
            .unwrap();
        assert_eq!(outcome.copied_extents, 3);
        assert!(executor.tracker().is_none());
        assert_eq!(executor.next_stage1_config(100), None);
    }
}
