//! Sans-IO writer-epoch fencing gate for stage-1 migration.
//!
//! Agent self-fencing stops a partitioned old writer from *issuing* writes,
//! but a write already in flight (or queued by a writer that never learned
//! it was fenced) can still land after cutover. Tagging every volume write
//! with a writer epoch closes that hole at the volume layer: the gate holds
//! the one `(writer, epoch)` pair currently allowed to write, and a write
//! presenting any other pair is rejected by epoch, not by trusting the old
//! writer to have stopped.
//!
//! This module is only the decision core. Enforcing the epoch inside
//! `fleetr-volume` writes and wiring it through the agent/transport are
//! later companions; nothing here does I/O, reads a clock, or changes the
//! stage-1 planner's command/event shapes.
//!
//! # How the stage-1 transitions drive the gate
//!
//! - [`Stage1Command::FenceSource`](crate::Stage1Command::FenceSource)
//!   issued: call [`WriterEpochGate::fence`]. Bumping the epoch at fence
//!   *decision* time (not when `SourceFenced` is acknowledged) is the point:
//!   writes the partitioned source issues after the decision, but before it
//!   learns it was fenced, already carry a stale epoch.
//! - [`Stage1Command::StartTarget`](crate::Stage1Command::StartTarget):
//!   call [`WriterEpochGate::install_writer`] with the target, which takes
//!   over at the epoch the fence opened. Until then the gate has no writer
//!   and rejects every write, from either side.
//! - [`Stage1Command::ResumeSource`](crate::Stage1Command::ResumeSource)
//!   after an aborted migration: call
//!   [`WriterEpochGate::resume_writer`] with the source. It is installed at
//!   a *fresh* epoch, past the fence epoch, so writes queued under any
//!   pre-fence epoch stay rejected forever rather than becoming valid again
//!   because the same writer came back.
//!
//! Epochs are monotonic and never reused, including across a
//! snapshot/restore: [`WriterEpochGate::restore`] advances past the
//! snapshot's epoch and installs no writer, so a restored gate rejects
//! every write at or below the snapshot epoch until a writer is installed
//! at the new epoch. The executor persists the plain-data
//! [`WriterEpochSnapshot`] alongside its other dedupe state and restores it
//! before accepting writes after a restart; losing the snapshot and
//! starting a fresh gate would reuse low epochs and re-admit stale writes,
//! so a missing snapshot after writes were accepted must be treated as
//! fatal by the caller, not as a fresh start.

use crate::migration::Writer;

/// Why a write was rejected by the gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteRejection {
    /// The gate has no writer installed (fenced, or restored and not yet
    /// re-installed): nobody may write, whatever epoch they present.
    Fenced,
    /// The presented epoch is not the gate's current epoch: the write was
    /// issued under an older (or otherwise not current) fencing epoch.
    StaleEpoch {
        /// Epoch the write presented.
        presented: u64,
        /// Epoch the gate currently accepts.
        current: u64,
    },
    /// The epoch is current but the writer is not the installed writer.
    WrongWriter,
}

/// Why a gate transition could not be applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpochGateError {
    /// A writer is already installed; fence it before installing another.
    WriterAlreadyInstalled,
    /// The current epoch was already issued to a previous writer (for
    /// example the source resumed past it); installing at it would reuse
    /// an epoch. Fence or resume to open a fresh epoch instead.
    EpochAlreadyIssued,
    /// The epoch counter is exhausted (`u64::MAX` reached). The gate is
    /// left fenced: no writer is installed and no write is accepted.
    EpochExhausted,
    /// The snapshot is not a state this gate could have produced (epoch 0
    /// is never issued).
    InvalidSnapshot,
}

/// Plain-data snapshot of a [`WriterEpochGate`], for the executor to
/// persist with its other dedupe state. Contains no handles or I/O state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriterEpochSnapshot<W> {
    /// Epoch current when the snapshot was taken.
    pub epoch: u64,
    /// Writer installed at `epoch`, or `None` if the gate was fenced.
    pub writer: Option<W>,
}

/// Decision core for writer-epoch fencing: holds the current epoch and the
/// one writer allowed to write at it.
///
/// `W` is the writer identity writes present alongside their epoch (for
/// stage-1, [`Writer::Source`] / [`Writer::Target`]; a volume-layer
/// companion may use a Pod incarnation id instead).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriterEpochGate<W> {
    epoch: u64,
    writer: Option<W>,
    // Whether `epoch` has ever been issued to a writer. A fence opens a
    // fresh, unissued epoch the next writer takes over; once issued, that
    // epoch must never be handed to a different writer.
    epoch_issued: bool,
}

impl<W: PartialEq> WriterEpochGate<W> {
    /// A gate whose first writer is `writer`, at epoch 1. Epoch 0 is never
    /// issued, so a write presenting it (an untagged/legacy write) is
    /// always stale.
    pub fn new(writer: W) -> Self {
        Self {
            epoch: 1,
            writer: Some(writer),
            epoch_issued: true,
        }
    }

    /// The gate's current epoch: the only epoch a write may present.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The installed writer, or `None` while fenced.
    pub fn writer(&self) -> Option<&W> {
        self.writer.as_ref()
    }

    /// Decide whether a write presenting `(writer, epoch)` may proceed.
    /// Accepted only if it exactly matches the installed pair.
    pub fn check_write(&self, writer: &W, epoch: u64) -> Result<(), WriteRejection> {
        let Some(installed) = &self.writer else {
            return Err(WriteRejection::Fenced);
        };
        if epoch != self.epoch {
            return Err(WriteRejection::StaleEpoch {
                presented: epoch,
                current: self.epoch,
            });
        }
        if writer != installed {
            return Err(WriteRejection::WrongWriter);
        }
        Ok(())
    }

    /// Fence the current writer: bump the epoch and clear the writer, so no
    /// write is accepted until [`Self::install_writer`] installs the target
    /// at the new epoch. Returns the new epoch.
    ///
    /// Fencing an already-fenced gate bumps the epoch again; that is safe
    /// (epochs are never reused) and keeps duplicate `FenceSource`
    /// deliveries harmless, at the cost of skipping epoch values.
    pub fn fence(&mut self) -> Result<u64, EpochGateError> {
        // Clear the writer first: even if the epoch cannot advance, the
        // old writer must not keep writing.
        self.writer = None;
        self.epoch = self.epoch.checked_add(1).ok_or_else(|| {
            self.epoch_issued = true;
            EpochGateError::EpochExhausted
        })?;
        self.epoch_issued = false;
        Ok(self.epoch)
    }

    /// Install `writer` at the epoch the last fence (or restore) opened.
    /// Fails if a writer is already installed, or if the current epoch was
    /// already issued to a previous writer.
    pub fn install_writer(&mut self, writer: W) -> Result<u64, EpochGateError> {
        if self.writer.is_some() {
            return Err(EpochGateError::WriterAlreadyInstalled);
        }
        if self.epoch_issued {
            return Err(EpochGateError::EpochAlreadyIssued);
        }
        self.writer = Some(writer);
        self.epoch_issued = true;
        Ok(self.epoch)
    }

    /// Resume `writer` after an aborted migration, at a fresh epoch past
    /// the fence epoch, so writes queued under any earlier epoch stay
    /// rejected. Fails if a writer is already installed (fence it first);
    /// on epoch exhaustion the gate is left fenced.
    pub fn resume_writer(&mut self, writer: W) -> Result<u64, EpochGateError> {
        if self.writer.is_some() {
            return Err(EpochGateError::WriterAlreadyInstalled);
        }
        self.epoch = self.epoch.checked_add(1).ok_or_else(|| {
            self.epoch_issued = true;
            EpochGateError::EpochExhausted
        })?;
        self.writer = Some(writer);
        self.epoch_issued = true;
        Ok(self.epoch)
    }

    /// Plain-data snapshot for the executor to persist.
    pub fn snapshot(&self) -> WriterEpochSnapshot<W>
    where
        W: Clone,
    {
        WriterEpochSnapshot {
            epoch: self.epoch,
            writer: self.writer.clone(),
        }
    }

    /// Restore a gate from a persisted snapshot.
    ///
    /// The restored gate has no writer and sits one epoch past the
    /// snapshot's, so it rejects every write at or below the snapshot
    /// epoch — including writes from the snapshot's own writer at the
    /// snapshot epoch, which may have been issued before the restart and
    /// replayed after it. Install the surviving writer with
    /// [`Self::install_writer`] to resume accepting writes at the new
    /// epoch.
    pub fn restore(snapshot: WriterEpochSnapshot<W>) -> Result<Self, EpochGateError> {
        if snapshot.epoch == 0 {
            return Err(EpochGateError::InvalidSnapshot);
        }
        let epoch = snapshot
            .epoch
            .checked_add(1)
            .ok_or(EpochGateError::EpochExhausted)?;
        Ok(Self {
            epoch,
            writer: None,
            epoch_issued: false,
        })
    }
}

impl WriterEpochGate<Writer> {
    /// Drive the gate for the stage-1 `FenceSource` transition: fence the
    /// source writer. See the module docs for when to call this.
    pub fn on_fence_source(&mut self) -> Result<u64, EpochGateError> {
        self.fence()
    }

    /// Drive the gate for the stage-1 `StartTarget` transition: install
    /// the target as writer at the fence epoch.
    pub fn on_start_target(&mut self) -> Result<u64, EpochGateError> {
        self.install_writer(Writer::Target)
    }

    /// Drive the gate for the stage-1 `ResumeSource` transition: resume
    /// the source as writer at a fresh epoch.
    pub fn on_resume_source(&mut self) -> Result<u64, EpochGateError> {
        self.resume_writer(Writer::Source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate() -> WriterEpochGate<Writer> {
        WriterEpochGate::new(Writer::Source)
    }

    #[test]
    fn current_epoch_writes_pass_and_others_do_not() {
        let g = gate();
        assert_eq!(g.check_write(&Writer::Source, 1), Ok(()));
        // Untagged (epoch 0) and future epochs are not the current epoch.
        assert_eq!(
            g.check_write(&Writer::Source, 0),
            Err(WriteRejection::StaleEpoch {
                presented: 0,
                current: 1
            })
        );
        assert!(g.check_write(&Writer::Source, 2).is_err());
        // Right epoch, wrong writer.
        assert_eq!(
            g.check_write(&Writer::Target, 1),
            Err(WriteRejection::WrongWriter)
        );
    }

    #[test]
    fn fenced_window_rejects_both_sides_then_target_takes_fence_epoch() {
        let mut g = gate();
        let fence_epoch = g.on_fence_source().unwrap();
        assert_eq!(fence_epoch, 2);
        assert_eq!(g.writer(), None);
        // During the fenced window nobody writes: not the source at its
        // old epoch, not the source at the fence epoch, not the target at
        // the fence epoch before it is installed.
        for (w, e) in [
            (Writer::Source, 1),
            (Writer::Source, 2),
            (Writer::Target, 1),
            (Writer::Target, 2),
        ] {
            assert_eq!(g.check_write(&w, e), Err(WriteRejection::Fenced));
        }
        assert_eq!(g.on_start_target(), Ok(2));
        assert_eq!(g.check_write(&Writer::Target, 2), Ok(()));
        // Pre-fence source writes stay rejected after target install, and
        // the source cannot write even by presenting the current epoch.
        assert!(g.check_write(&Writer::Source, 1).is_err());
        assert_eq!(
            g.check_write(&Writer::Source, 2),
            Err(WriteRejection::WrongWriter)
        );
    }

    #[test]
    fn resume_installs_source_at_fresh_epoch() {
        let mut g = gate();
        g.on_fence_source().unwrap();
        let resumed = g.on_resume_source().unwrap();
        // Fresh epoch past the fence epoch, not the pre-fence epoch and
        // not the fence epoch itself.
        assert_eq!(resumed, 3);
        assert_eq!(g.check_write(&Writer::Source, 3), Ok(()));
        // Writes queued under the pre-fence epoch stay rejected forever,
        // even though the same writer is back.
        assert!(g.check_write(&Writer::Source, 1).is_err());
        assert!(g.check_write(&Writer::Source, 2).is_err());
    }

    #[test]
    fn epochs_are_monotonic_across_repeated_migrations() {
        let mut g = gate();
        let mut last = g.epoch();
        // Two full cutovers and a rollback: every transition that installs
        // a writer uses a strictly larger epoch than any before it.
        for _ in 0..2 {
            let fenced = g.fence().unwrap();
            assert!(fenced > last);
            let installed = g.install_writer(Writer::Target).unwrap();
            assert_eq!(installed, fenced);
            last = installed;
            g.fence().unwrap();
            let resumed = g.resume_writer(Writer::Source).unwrap();
            assert!(resumed > last);
            last = resumed;
        }
        // Every epoch issued along the way is now stale for both writers.
        for e in 1..last {
            assert!(g.check_write(&Writer::Source, e).is_err());
            assert!(g.check_write(&Writer::Target, e).is_err());
        }
    }

    #[test]
    fn install_requires_fence_and_never_reuses_an_issued_epoch() {
        let mut g = gate();
        // Cannot install over a live writer.
        assert_eq!(
            g.install_writer(Writer::Target),
            Err(EpochGateError::WriterAlreadyInstalled)
        );
        assert_eq!(
            g.resume_writer(Writer::Target),
            Err(EpochGateError::WriterAlreadyInstalled)
        );
        // The failed installs changed nothing.
        assert_eq!(g.check_write(&Writer::Source, 1), Ok(()));
    }

    #[test]
    fn restored_gate_rejects_every_epoch_at_or_below_snapshot() {
        let mut g = gate();
        g.on_fence_source().unwrap();
        g.on_start_target().unwrap();
        let snap = g.snapshot();
        assert_eq!(snap.epoch, 2);
        assert_eq!(snap.writer, Some(Writer::Target));

        let mut restored = WriterEpochGate::restore(snap).unwrap();
        assert_eq!(restored.writer(), None);
        for e in 0..=2 {
            assert!(restored.check_write(&Writer::Target, e).is_err());
            assert!(restored.check_write(&Writer::Source, e).is_err());
        }
        // Installing the surviving writer opens the next epoch; the
        // snapshot epoch stays rejected afterwards too.
        assert_eq!(restored.install_writer(Writer::Target), Ok(3));
        assert_eq!(restored.check_write(&Writer::Target, 3), Ok(()));
        assert!(restored.check_write(&Writer::Target, 2).is_err());
    }

    #[test]
    fn restored_fenced_gate_still_advances_past_snapshot_epoch() {
        let mut g = gate();
        g.on_fence_source().unwrap();
        let snap = g.snapshot();
        assert_eq!(snap.writer, None);
        let mut restored = WriterEpochGate::restore(snap).unwrap();
        // The fence epoch (2) was never issued, but restore must not hand
        // it out after a restart: a target installed pre-restart at epoch
        // 2 could still present writes under it.
        assert_eq!(restored.install_writer(Writer::Target), Ok(3));
        assert!(restored.check_write(&Writer::Target, 2).is_err());
    }

    #[test]
    fn invalid_and_exhausted_snapshots_are_rejected() {
        assert_eq!(
            WriterEpochGate::<Writer>::restore(WriterEpochSnapshot {
                epoch: 0,
                writer: Some(Writer::Source),
            }),
            Err(EpochGateError::InvalidSnapshot)
        );
        assert_eq!(
            WriterEpochGate::<Writer>::restore(WriterEpochSnapshot {
                epoch: u64::MAX,
                writer: None,
            }),
            Err(EpochGateError::EpochExhausted)
        );
    }

    #[test]
    fn epoch_exhaustion_leaves_gate_fenced() {
        let mut g = WriterEpochGate {
            epoch: u64::MAX,
            writer: Some(Writer::Source),
            epoch_issued: true,
        };
        assert_eq!(g.fence(), Err(EpochGateError::EpochExhausted));
        // The old writer was cleared even though the epoch could not move.
        assert_eq!(g.writer(), None);
        assert_eq!(
            g.check_write(&Writer::Source, u64::MAX),
            Err(WriteRejection::Fenced)
        );
        // And the exhausted epoch cannot be re-issued to a new writer.
        assert_eq!(
            g.install_writer(Writer::Target),
            Err(EpochGateError::EpochAlreadyIssued)
        );
        assert_eq!(
            g.resume_writer(Writer::Source),
            Err(EpochGateError::EpochExhausted)
        );
    }
}
