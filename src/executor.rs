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
//! Copying is split into [`Stage1CopyExecutor::prepare`] (read the dirty
//! extents out of the source) and [`Stage1CopyExecutor::apply`] (install
//! them into the target) so a caller shipping extents between Nodes gets
//! the dedupe and stale-snapshot checks at apply time, where delayed or
//! reordered deliveries land. [`Stage1CopyExecutor::execute`] is the
//! one-call form for a source and target in the same process.
//!
//! shortcut: a prepared copy materialises every dirty extent payload in
//! memory; revisit with a streaming ship/apply path when volume sizes make
//! that allocation matter. Executor state (copied generation, completed
//! steps) is likewise in-memory only; revisit when the controller persists
//! migration state, since a restarted executor must resume dedupe rather
//! than restart it (the target-divergence check still refuses to overwrite
//! a target that has moved on).

use std::collections::BTreeSet;
use std::fmt;

use fleetr_volume::extent::{Backend, Error as VolumeError, ExtentId, ExtentStore};

use crate::migration::{Stage1Command, Stage1Event};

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

/// A copy step read out of the source, ready to apply to the target.
///
/// A duplicate step (already acknowledged, or a delta after the final
/// delta) prepares to an empty copy flagged `duplicate`, without reading
/// the source at all: acknowledging it must not depend on the source still
/// holding the old snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedCopy {
    step: CopyStep,
    snapshot_generation: u64,
    dirty_extents: u64,
    extent_size: u32,
    size: u64,
    extents: Vec<(ExtentId, Vec<u8>)>,
    duplicate: bool,
}

impl PreparedCopy {
    pub fn step(&self) -> CopyStep {
        self.step
    }

    /// Source generation this copy snapshots.
    pub fn snapshot_generation(&self) -> u64 {
        self.snapshot_generation
    }

    /// Extents dirtied after the snapshot, as reported to the planner.
    pub fn dirty_extents(&self) -> u64 {
        self.dirty_extents
    }

    /// Number of extent payloads this copy carries.
    pub fn copied_extents(&self) -> usize {
        self.extents.len()
    }

    /// Re-read how many extents were dirtied after this copy's snapshot.
    /// A caller that ships a prepared copy between Nodes calls this on the
    /// source when the copy lands, so the reported dirty count includes
    /// writes that happened while the copy was in flight; without it the
    /// count is as of `prepare`.
    pub fn refresh_dirty_extents<B: Backend>(&mut self, source: &ExtentStore<B>) {
        if !self.duplicate {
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
        }
    }
}

impl std::error::Error for CopyError {}

impl From<VolumeError> for CopyError {
    fn from(e: VolumeError) -> Self {
        CopyError::Volume(e)
    }
}

/// Copy executor for one stage-1 migration: tracks the generation copied
/// to the target and which steps have been acknowledged.
#[derive(Debug, Clone, Default)]
pub struct Stage1CopyExecutor {
    copied_generation: u64,
    completed_rounds: BTreeSet<u32>,
    final_delta_done: bool,
}

impl Stage1CopyExecutor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Generation the target copy is at (0 before any copy applies).
    pub fn copied_generation(&self) -> u64 {
        self.copied_generation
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

    /// Read one copy step out of `source`: snapshot its generation and
    /// collect exactly the extents dirtied since the copied generation.
    ///
    /// A duplicate step reads nothing and prepares an empty copy. A read
    /// failure (for example a corrupt dirty extent) is an error and
    /// prepares nothing, so the target is never partially updated.
    pub fn prepare<B: Backend>(
        &self,
        step: CopyStep,
        source: &ExtentStore<B>,
    ) -> Result<PreparedCopy, CopyError> {
        if self.is_duplicate(step) {
            return Ok(PreparedCopy {
                step,
                snapshot_generation: self.copied_generation,
                dirty_extents: 0,
                extent_size: source.extent_size(),
                size: source.size(),
                extents: Vec::new(),
                duplicate: true,
            });
        }
        let snapshot_generation = source.generation();
        let mut extents = Vec::new();
        for id in source.dirty_since(self.copied_generation) {
            extents.push((id, source.read_extent(id)?));
        }
        // Extents dirtied after the snapshot are what a next round would
        // still have to copy. In-process this is normally 0 (or a crashed
        // write's intent entries above the generation); a caller shipping
        // extents between Nodes calls `refresh_dirty_extents` when it
        // reports, so writes during shipping count toward convergence.
        let dirty_extents = source.dirty_since(snapshot_generation).len() as u64;
        Ok(PreparedCopy {
            step,
            snapshot_generation,
            dirty_extents,
            extent_size: source.extent_size(),
            size: source.size(),
            extents,
            duplicate: false,
        })
    }

    /// Install a prepared copy into `target` and report the planner event.
    ///
    /// Duplicate and stale steps acknowledge without touching the target,
    /// even if the target has since become live. Any other step refuses a
    /// diverged target and an extent-size mismatch before installing, and
    /// a failed install leaves the target and this executor unchanged.
    pub fn apply<B: Backend>(
        &mut self,
        prepared: PreparedCopy,
        target: &mut ExtentStore<B>,
    ) -> Result<CopyOutcome, CopyError> {
        let step = prepared.step;
        if prepared.duplicate || self.is_duplicate(step) {
            return Ok(self.acknowledge(step, prepared.dirty_extents, CopyDisposition::Duplicate));
        }
        if prepared.snapshot_generation < self.copied_generation {
            // A newer snapshot already landed; this copy's extents are a
            // subset of what the target holds. Mark the step completed so
            // a redelivery dedupes, but never overwrite newer data.
            self.mark_completed(step);
            return Ok(self.acknowledge(step, prepared.dirty_extents, CopyDisposition::Stale));
        }
        if prepared.extent_size != target.extent_size() {
            return Err(CopyError::ExtentSizeMismatch {
                source: prepared.extent_size,
                target: target.extent_size(),
            });
        }
        if target.generation() != self.copied_generation {
            return Err(CopyError::TargetDiverged {
                copied_generation: self.copied_generation,
                target_generation: target.generation(),
            });
        }
        let copied_extents = prepared.extents.len();
        target.install(
            prepared.snapshot_generation,
            prepared.size,
            prepared.extents,
        )?;
        self.copied_generation = prepared.snapshot_generation;
        self.mark_completed(step);
        Ok(CopyOutcome {
            event: step.event(prepared.dirty_extents),
            copied_generation: self.copied_generation,
            copied_extents,
            disposition: CopyDisposition::Applied,
        })
    }

    /// Execute one planner copy command against `source` and `target` in
    /// this process: [`Self::prepare`] then [`Self::apply`]. Non-copy
    /// commands are [`CopyError::UnsupportedCommand`].
    pub fn execute<S: Backend, T: Backend>(
        &mut self,
        command: Stage1Command,
        source: &ExtentStore<S>,
        target: &mut ExtentStore<T>,
    ) -> Result<CopyOutcome, CopyError> {
        let step = CopyStep::from_command(command).ok_or(CopyError::UnsupportedCommand(command))?;
        let prepared = self.prepare(step, source)?;
        self.apply(prepared, target)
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
    use crate::migration::{Stage1Config, Stage1Migration};
    use fleetr_volume::extent::MemBackend;

    fn store() -> ExtentStore<MemBackend> {
        ExtentStore::with_extent_size(MemBackend::new(), 8).unwrap()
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
            .execute(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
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
            .execute(Stage1Command::CopyDelta { round: 2 }, &source, &mut target)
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
            .execute(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap();
        source.write(0, &[2; 8]).unwrap(); // final delta content
        let outcome = executor
            .execute(Stage1Command::CopyFinalDelta, &source, &mut target)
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
            let outcome = executor.execute(command, &source, &mut target).unwrap();
            assert_eq!(outcome.disposition, CopyDisposition::Duplicate);
            assert_eq!(outcome.copied_extents, 0);
            assert_eq!(target.read(0, 8).unwrap(), vec![7; 8]);
            assert_eq!(target.generation(), live_generation);
        }
        assert_eq!(executor.copied_generation(), source.generation());
    }

    #[test]
    fn duplicate_prepared_copy_applies_once() {
        let mut source = store();
        source.write(0, &[1; 8]).unwrap();
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        // The same step delivered twice before either applies.
        let first = executor
            .prepare(CopyStep::Delta { round: 1 }, &source)
            .unwrap();
        let second = executor
            .prepare(CopyStep::Delta { round: 1 }, &source)
            .unwrap();
        assert_eq!(
            executor.apply(first, &mut target).unwrap().disposition,
            CopyDisposition::Applied
        );
        target.write(0, &[7; 8]).unwrap(); // target moved on
        let outcome = executor.apply(second, &mut target).unwrap();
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
        let stale = executor
            .prepare(CopyStep::Delta { round: 1 }, &source)
            .unwrap();
        source.write(0, &[2; 8]).unwrap(); // generation 2
        let outcome = executor
            .execute(Stage1Command::CopyDelta { round: 2 }, &source, &mut target)
            .unwrap();
        assert_eq!(outcome.copied_generation, 2);
        assert_eq!(target.read(0, 8).unwrap(), vec![2; 8]);

        // The delayed round-1 copy lands now: ack, but no overwrite.
        let outcome = executor.apply(stale, &mut target).unwrap();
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
            .execute(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap_err();
        assert_eq!(err, CopyError::Volume(VolumeError::Corrupt(ExtentId(1))));
        assert_eq!(target.generation(), 0);
        assert_eq!(target.size(), 0);
        assert_eq!(executor.copied_generation(), 0);

        // The step was not marked completed: repair and retry the same
        // round, and it applies.
        source.backend_mut().blob_mut(ExtentId(1)).unwrap()[0] ^= 0xFF;
        let outcome = executor
            .execute(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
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
            .execute(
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
            .execute(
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
                executor.execute(command, &source, &mut target),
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
            .prepare(CopyStep::Delta { round: 1 }, &source)
            .unwrap();
        // Source keeps writing while the copy is in flight.
        source.write(8, &[2; 16]).unwrap(); // extents 1,2 at generation 2
        prepared.refresh_dirty_extents(&source);
        let outcome = executor.apply(prepared, &mut target).unwrap();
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
            .execute(Stage1Command::CopyDelta { round: 2 }, &source, &mut target)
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
        let outcome = executor.execute(commands[0], &source, &mut target).unwrap();
        let commands = planner.handle(outcome.event);
        assert_eq!(commands, vec![Stage1Command::FenceSource]);

        // Source writes once more before the fence lands, then stops.
        source.write(8, &[2; 8]).unwrap();
        let commands = planner.handle(Stage1Event::SourceFenced);
        assert_eq!(commands, vec![Stage1Command::CopyFinalDelta]);
        let outcome = executor.execute(commands[0], &source, &mut target).unwrap();
        assert_eq!(outcome.copied_extents, 1); // only the re-dirtied extent
        assert_eq!(outcome.copied_generation, source.generation());
        let commands = planner.handle(outcome.event);
        assert_eq!(commands, vec![Stage1Command::VerifyTarget]);
        assert_eq!(target.read(0, 16).unwrap(), source.read(0, 16).unwrap());
        assert_eq!(target.generation(), source.generation());
    }
}
