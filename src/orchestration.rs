//! Sans-IO orchestration of a checkpoint/restore Pod move (fleetr-migrate#3).
//!
//! This composes the pieces the earlier stages built separately — volume
//! pre-copy (stage 1), readiness-linked endpoint switching (stage 2), and
//! the CRIU checkpoint/restore PoC (fleetr-runtime#40) — into one ordered
//! move: pre-copy the volume, checkpoint the source, transfer the
//! checkpoint, restore on the target, wait for readiness, switch
//! endpoints, tear down the source.
//!
//! Like the stage planners this is a pure transition function: executors
//! report [`OrchestrationEvent`]s and carry out the
//! [`OrchestrationCommand`]s returned. It does no I/O and reads no clock.
//!
//! # Downtime bound
//!
//! Unlike stage 2, a checkpointed process cannot keep serving while it is
//! transferred: the source stops serving when checkpointing starts, and
//! service resumes only when the restored target is Ready and endpoints
//! have switched. Downtime is therefore bounded by
//! checkpoint + transfer + restore + readiness + endpoint switch, and the
//! pre-copy exists to keep the transfer part of that window small (only
//! the checkpoint image and the final volume delta cross after the
//! source stops). Endpoints never point at a target that has not passed
//! readiness, and the source is torn down only after the switch is
//! acknowledged.
//!
//! # Cutover and rollback
//!
//! The point of no return is the `EndpointsSwitched` acknowledgement.
//! Any failure or abort before it rolls back to the source:
//!
//! - Before checkpointing, the source never stopped serving, so rollback
//!   is just discarding the target copy.
//! - After checkpointing but before restore, the target is not running,
//!   so the source resumes directly from its checkpoint.
//! - Once restore has started the target may be running, so rollback
//!   stops and discards the target first and resumes the source only
//!   after the target is confirmed stopped — never two writers.
//!
//! After cutover there is no rollback: a teardown failure is retried,
//! because endpoints already serve from the target.
//!
//! Executor contract (same as `migration.rs`): commands are idempotent
//! and executed serially per Pod, the outstanding command is re-emitted
//! on [`OrchestrationEvent::Tick`], stale or duplicated acknowledgements
//! are ignored, `TargetStopped` means the target process is confirmed
//! not running, and the endpoint switch is one atomic update, so a
//! failed switch leaves endpoints pointing at the source.

use std::collections::BTreeSet;
use std::fmt;

/// CPU architecture of a Node, for the migration precheck. Checkpoint
/// images are architecture-specific; cross-arch migration is out of
/// scope (fleetr-migrate#3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    X86_64,
    Aarch64,
    Aarch32,
    Riscv64,
}

/// What the precheck needs to know about a Node. `cpu_features` on the
/// source is the set the checkpointed process may have used (e.g.
/// `avx2`); on the target it is the set the Node offers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeProfile {
    pub arch: Arch,
    pub cpu_features: BTreeSet<String>,
    pub page_size_bytes: u64,
}

impl NodeProfile {
    pub fn new(
        arch: Arch,
        cpu_features: impl IntoIterator<Item = impl Into<String>>,
        page_size_bytes: u64,
    ) -> Self {
        Self {
            arch,
            cpu_features: cpu_features.into_iter().map(Into::into).collect(),
            page_size_bytes,
        }
    }
}

/// Why a target Node cannot accept a checkpoint from the source. Every
/// variant is detected before any command is emitted, so a rejected
/// migration never disturbs the running source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrecheckError {
    ArchMismatch { source: Arch, target: Arch },
    MissingCpuFeatures { missing: Vec<String> },
    PageSizeMismatch { source: u64, target: u64 },
}

impl fmt::Display for PrecheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArchMismatch { source, target } => write!(
                f,
                "incompatible target: checkpoint is {source:?} but target Node is {target:?} \
                 (cross-arch live migration is not supported)"
            ),
            Self::MissingCpuFeatures { missing } => write!(
                f,
                "incompatible target: target Node lacks CPU features the source may have used: {}",
                missing.join(", ")
            ),
            Self::PageSizeMismatch { source, target } => write!(
                f,
                "incompatible target: source page size {source} bytes, target {target} bytes"
            ),
        }
    }
}

impl std::error::Error for PrecheckError {}

/// Check that `target` can restore a checkpoint taken on `source`.
pub fn precheck(source: &NodeProfile, target: &NodeProfile) -> Result<(), PrecheckError> {
    if source.arch != target.arch {
        return Err(PrecheckError::ArchMismatch {
            source: source.arch,
            target: target.arch,
        });
    }
    if source.page_size_bytes != target.page_size_bytes {
        return Err(PrecheckError::PageSizeMismatch {
            source: source.page_size_bytes,
            target: target.page_size_bytes,
        });
    }
    let missing: Vec<String> = source
        .cpu_features
        .difference(&target.cpu_features)
        .cloned()
        .collect();
    if !missing.is_empty() {
        return Err(PrecheckError::MissingCpuFeatures { missing });
    }
    Ok(())
}

/// Why an orchestrated move ended without moving the Pod.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrchestrationAbort {
    /// A stage reported failure before cutover; see the state the
    /// failure arrived in for which stage.
    StageFailed,
    /// The caller asked to abort before cutover.
    Requested,
    /// The source failed and rollback to it is impossible.
    SourceFailed,
    /// The target failed (confirmed not running) before cutover.
    TargetFailed,
}

/// Orchestration state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrchestrationState {
    /// Copying the volume while the source keeps serving.
    PreCopyingVolume,
    /// Checkpointing the source; it stops serving here (downtime starts).
    Checkpointing,
    /// Moving the checkpoint image to the target.
    TransferringCheckpoint,
    /// Restoring the process on the target.
    RestoringTarget,
    /// Restored; waiting for the target to pass readiness. Endpoints
    /// still point at the (stopped) source.
    WaitingTargetReady,
    /// Target Ready; switching endpoints to it.
    SwitchingEndpoints,
    /// Cutover done; removing the source Pod and its checkpoint.
    TearingDownSource,
    /// Rolling back before cutover. `stopping_target` is true while
    /// waiting for the target to be confirmed stopped, before the
    /// source may resume.
    RollingBack {
        reason: OrchestrationAbort,
        stopping_target: bool,
    },
    /// The Pod now runs and serves on the target; source torn down.
    Done,
    /// The Pod did not move. Unless the reason is `SourceFailed`, the
    /// source is serving again (or never stopped).
    Aborted { reason: OrchestrationAbort },
}

/// Events reported by executors / the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrchestrationEvent {
    VolumePreCopied,
    Checkpointed,
    CheckpointTransferred,
    TargetRestored,
    TargetReady,
    EndpointsSwitched,
    SourceTornDown,
    /// The outstanding stage failed (pre-copy, checkpoint, transfer,
    /// restore, readiness timeout, endpoint switch, or teardown).
    /// Before cutover this rolls back; during teardown it retries.
    StageFailed,
    /// The source Node/process failed. Before the checkpoint is safely
    /// on the target this aborts (the copy is retained for recovery);
    /// after transfer it only removes the rollback option.
    SourceFailed,
    /// The target failed and is confirmed not running.
    TargetFailed,
    /// Rollback: the target is confirmed stopped and discarded.
    TargetStopped,
    /// Rollback: the source resumed serving from its checkpoint.
    SourceResumed,
    AbortRequested,
    /// Periodic wakeup: re-emit the outstanding command (idempotent).
    Tick,
}

/// Commands the caller must execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrchestrationCommand {
    PreCopyVolume,
    /// Checkpoint the source process. It stops serving; downtime starts.
    CheckpointSource,
    TransferCheckpoint,
    RestoreTarget,
    /// Probe the restored target until Ready (or report `StageFailed`
    /// on readiness timeout).
    WaitTargetReady,
    /// Atomically point Service/Ingress endpoints at the target. Only
    /// emitted after `TargetReady`.
    SwitchEndpoints,
    /// Remove the source Pod and checkpoint. Only after cutover.
    TeardownSource,
    /// Rollback: stop and discard the (possibly running) target.
    StopTarget,
    /// Rollback: throw away the target volume copy / checkpoint.
    DiscardTarget,
    /// Rollback: resume the source from its checkpoint. Emitted only
    /// when the target is confirmed not running.
    ResumeSource,
}

/// One orchestrated checkpoint/restore move.
#[derive(Debug, Clone)]
pub struct MigrationOrchestration {
    state: OrchestrationState,
    /// The checkpoint image is acknowledged on the target, so a source
    /// failure no longer aborts the move — but rollback is gone.
    checkpoint_on_target: bool,
    source_failed: bool,
}

impl MigrationOrchestration {
    /// Run the precheck, then begin with volume pre-copy. On precheck
    /// failure no command is emitted and the source is untouched.
    pub fn start(
        source: &NodeProfile,
        target: &NodeProfile,
    ) -> Result<(Self, Vec<OrchestrationCommand>), PrecheckError> {
        precheck(source, target)?;
        Ok((
            Self {
                state: OrchestrationState::PreCopyingVolume,
                checkpoint_on_target: false,
                source_failed: false,
            },
            vec![OrchestrationCommand::PreCopyVolume],
        ))
    }

    pub fn state(&self) -> OrchestrationState {
        self.state
    }

    /// True once the checkpoint image is acknowledged on the target.
    pub fn checkpoint_on_target(&self) -> bool {
        self.checkpoint_on_target
    }

    pub fn is_terminal(&self) -> bool {
        matches!(
            self.state,
            OrchestrationState::Done | OrchestrationState::Aborted { .. }
        )
    }

    /// True once endpoints serve from the target; rollback is impossible.
    pub fn cut_over(&self) -> bool {
        matches!(
            self.state,
            OrchestrationState::TearingDownSource | OrchestrationState::Done
        )
    }

    fn abort(&mut self, reason: OrchestrationAbort) -> Vec<OrchestrationCommand> {
        self.state = OrchestrationState::Aborted { reason };
        Vec::new()
    }

    /// Roll back before cutover. `target_may_run` decides whether the
    /// target must be confirmed stopped before the source resumes;
    /// `source_stopped` decides whether the source needs resuming at all.
    fn roll_back(
        &mut self,
        reason: OrchestrationAbort,
        target_may_run: bool,
        source_stopped: bool,
    ) -> Vec<OrchestrationCommand> {
        use OrchestrationCommand as C;
        if self.source_failed {
            // Nothing to roll back to. Keep the target copy/checkpoint:
            // it may hold the only remaining state for recovery.
            return self.abort(OrchestrationAbort::SourceFailed);
        }
        if target_may_run {
            self.state = OrchestrationState::RollingBack {
                reason,
                stopping_target: true,
            };
            vec![C::StopTarget]
        } else if source_stopped {
            self.state = OrchestrationState::RollingBack {
                reason,
                stopping_target: false,
            };
            vec![C::DiscardTarget, C::ResumeSource]
        } else {
            let mut cmds = self.abort(reason);
            cmds.push(C::DiscardTarget);
            cmds
        }
    }

    /// Feed one event; returns the commands to execute next (often empty).
    pub fn handle(&mut self, event: OrchestrationEvent) -> Vec<OrchestrationCommand> {
        use OrchestrationAbort as A;
        use OrchestrationCommand as C;
        use OrchestrationEvent as E;
        use OrchestrationState as S;
        match (self.state, event) {
            (S::PreCopyingVolume, E::VolumePreCopied) => {
                self.state = S::Checkpointing;
                vec![C::CheckpointSource]
            }
            (S::PreCopyingVolume, E::StageFailed) => self.roll_back(A::StageFailed, false, false),
            (S::PreCopyingVolume, E::AbortRequested) => self.roll_back(A::Requested, false, false),
            (S::PreCopyingVolume, E::TargetFailed) => self.roll_back(A::TargetFailed, false, false),
            (S::PreCopyingVolume, E::SourceFailed) => {
                // Pre-copy is incomplete; the target copy must not start.
                // Retain it for recovery instead of discarding.
                self.abort(A::SourceFailed)
            }
            (S::PreCopyingVolume, E::Tick) => vec![C::PreCopyVolume],

            (S::Checkpointing, E::Checkpointed) => {
                self.state = S::TransferringCheckpoint;
                vec![C::TransferCheckpoint]
            }
            (S::Checkpointing, E::StageFailed) => self.roll_back(A::StageFailed, false, true),
            (S::Checkpointing, E::AbortRequested) => self.roll_back(A::Requested, false, true),
            (S::Checkpointing, E::TargetFailed) => self.roll_back(A::TargetFailed, false, true),
            (S::Checkpointing, E::SourceFailed) => self.abort(A::SourceFailed),
            (S::Checkpointing, E::Tick) => vec![C::CheckpointSource],

            (S::TransferringCheckpoint, E::CheckpointTransferred) => {
                self.checkpoint_on_target = true;
                self.state = S::RestoringTarget;
                vec![C::RestoreTarget]
            }
            (S::TransferringCheckpoint, E::StageFailed) => {
                self.roll_back(A::StageFailed, false, true)
            }
            (S::TransferringCheckpoint, E::AbortRequested) => {
                self.roll_back(A::Requested, false, true)
            }
            (S::TransferringCheckpoint, E::TargetFailed) => {
                self.roll_back(A::TargetFailed, false, true)
            }
            (S::TransferringCheckpoint, E::SourceFailed) => self.abort(A::SourceFailed),
            (S::TransferringCheckpoint, E::Tick) => vec![C::TransferCheckpoint],

            (S::RestoringTarget, E::TargetRestored) => {
                self.state = S::WaitingTargetReady;
                vec![C::WaitTargetReady]
            }
            (S::RestoringTarget, E::StageFailed) => self.roll_back(A::StageFailed, true, true),
            (S::RestoringTarget, E::AbortRequested) => self.roll_back(A::Requested, true, true),
            (S::RestoringTarget, E::TargetFailed) => {
                // Confirmed not running, so the source may resume at once.
                self.roll_back(A::TargetFailed, false, true)
            }
            (S::RestoringTarget, E::SourceFailed) => {
                // Checkpoint is on the target; proceed, but rollback is
                // gone if the target later fails.
                self.source_failed = true;
                Vec::new()
            }
            (S::RestoringTarget, E::Tick) => vec![C::RestoreTarget],

            (S::WaitingTargetReady, E::TargetReady) => {
                self.state = S::SwitchingEndpoints;
                vec![C::SwitchEndpoints]
            }
            (S::WaitingTargetReady, E::StageFailed) => self.roll_back(A::StageFailed, true, true),
            (S::WaitingTargetReady, E::AbortRequested) => self.roll_back(A::Requested, true, true),
            (S::WaitingTargetReady, E::TargetFailed) => {
                self.roll_back(A::TargetFailed, false, true)
            }
            (S::WaitingTargetReady, E::SourceFailed) => {
                self.source_failed = true;
                Vec::new()
            }
            (S::WaitingTargetReady, E::Tick) => vec![C::WaitTargetReady],

            (S::SwitchingEndpoints, E::EndpointsSwitched) => {
                self.state = S::TearingDownSource;
                vec![C::TeardownSource]
            }
            (S::SwitchingEndpoints, E::StageFailed) => {
                // The switch is atomic, so endpoints still point at the
                // source; rolling back is safe.
                self.roll_back(A::StageFailed, true, true)
            }
            (S::SwitchingEndpoints, E::AbortRequested) => self.roll_back(A::Requested, true, true),
            (S::SwitchingEndpoints, E::TargetFailed) => {
                self.roll_back(A::TargetFailed, false, true)
            }
            (S::SwitchingEndpoints, E::SourceFailed) => {
                self.source_failed = true;
                Vec::new()
            }
            (S::SwitchingEndpoints, E::Tick) => vec![C::SwitchEndpoints],

            (S::TearingDownSource, E::SourceTornDown) => {
                self.state = S::Done;
                Vec::new()
            }
            (S::TearingDownSource, E::StageFailed) => {
                // Past cutover: endpoints serve from the target, so a
                // teardown failure retries instead of rolling back.
                vec![C::TeardownSource]
            }
            (S::TearingDownSource, E::Tick) => vec![C::TeardownSource],
            // AbortRequested / SourceFailed / TargetFailed after cutover
            // do not undo the move; they fall through to the ignore arm.
            // (A target failure after cutover is ordinary Pod failure,
            // handled by the controller, not by migration rollback.)
            (
                S::RollingBack {
                    stopping_target: true,
                    ..
                },
                E::SourceFailed,
            ) => {
                // The source died while the target was stopping, so
                // there is nothing to resume. Record it; the stop
                // acknowledgement below aborts and retains the target
                // copy, which may hold the only remaining state.
                self.source_failed = true;
                Vec::new()
            }
            (
                S::RollingBack {
                    reason,
                    stopping_target: true,
                },
                // `TargetFailed` is documented as confirmed not
                // running, so it acknowledges the stop just like
                // `TargetStopped`; otherwise rollback would stall
                // until a Tick re-emits `StopTarget`.
                E::TargetStopped | E::TargetFailed,
            ) => {
                if self.source_failed {
                    return self.abort(A::SourceFailed);
                }
                self.state = S::RollingBack {
                    reason,
                    stopping_target: false,
                };
                vec![C::DiscardTarget, C::ResumeSource]
            }
            (
                S::RollingBack {
                    stopping_target: true,
                    ..
                },
                E::Tick,
            ) => vec![C::StopTarget],
            (
                S::RollingBack {
                    reason,
                    stopping_target: false,
                },
                E::SourceResumed,
            ) => self.abort(reason),
            (
                S::RollingBack {
                    stopping_target: false,
                    ..
                },
                E::SourceFailed,
            ) => self.abort(A::SourceFailed),
            (
                S::RollingBack {
                    stopping_target: false,
                    ..
                },
                E::Tick,
            ) => vec![C::ResumeSource],

            // Everything else is stale, duplicated, out of order, or in
            // a terminal state: ignore it rather than skipping a stage.
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::OrchestrationAbort as A;
    use super::OrchestrationCommand as C;
    use super::OrchestrationEvent as E;
    use super::OrchestrationState as S;
    use super::*;

    fn profile(arch: Arch, features: &[&str]) -> NodeProfile {
        NodeProfile::new(arch, features.iter().copied(), 4096)
    }

    fn started() -> MigrationOrchestration {
        let (m, cmds) = MigrationOrchestration::start(
            &profile(Arch::X86_64, &["avx2"]),
            &profile(Arch::X86_64, &["avx2", "avx512f"]),
        )
        .unwrap();
        assert_eq!(cmds, vec![C::PreCopyVolume]);
        m
    }

    /// Drive a fresh orchestration to `stage` (the state awaiting that
    /// stage's acknowledgement) via the happy path.
    fn drive_to(stage: S) -> MigrationOrchestration {
        let mut m = started();
        for (event, reached) in [
            (E::VolumePreCopied, S::Checkpointing),
            (E::Checkpointed, S::TransferringCheckpoint),
            (E::CheckpointTransferred, S::RestoringTarget),
            (E::TargetRestored, S::WaitingTargetReady),
            (E::TargetReady, S::SwitchingEndpoints),
            (E::EndpointsSwitched, S::TearingDownSource),
        ] {
            if m.state() == stage {
                return m;
            }
            m.handle(event);
            assert_eq!(m.state(), reached);
        }
        assert_eq!(m.state(), stage);
        m
    }

    #[test]
    fn precheck_rejects_incompatible_targets_before_any_command() {
        let source = profile(Arch::X86_64, &["avx2", "avx512f"]);
        // Cross-arch: rejected, with both arches named.
        let err = MigrationOrchestration::start(&source, &profile(Arch::Aarch64, &[])).unwrap_err();
        assert_eq!(
            err,
            PrecheckError::ArchMismatch {
                source: Arch::X86_64,
                target: Arch::Aarch64
            }
        );
        assert!(err.to_string().contains("cross-arch"));
        // Same arch but a CPU feature the source may have used is missing.
        let err =
            MigrationOrchestration::start(&source, &profile(Arch::X86_64, &["avx2"])).unwrap_err();
        assert_eq!(
            err,
            PrecheckError::MissingCpuFeatures {
                missing: vec!["avx512f".to_string()]
            }
        );
        assert!(err.to_string().contains("avx512f"));
        // Page-size mismatch.
        let mut target = profile(Arch::X86_64, &["avx2", "avx512f"]);
        target.page_size_bytes = 16384;
        assert_eq!(
            MigrationOrchestration::start(&source, &target).unwrap_err(),
            PrecheckError::PageSizeMismatch {
                source: 4096,
                target: 16384
            }
        );
        // A superset target is accepted.
        assert!(MigrationOrchestration::start(
            &profile(Arch::X86_64, &["avx2"]),
            &profile(Arch::X86_64, &["avx2", "avx512f"])
        )
        .is_ok());
    }

    #[test]
    fn happy_path_orders_stages_and_switches_only_after_ready() {
        let mut m = started();
        assert_eq!(m.handle(E::VolumePreCopied), vec![C::CheckpointSource]);
        assert_eq!(m.handle(E::Checkpointed), vec![C::TransferCheckpoint]);
        assert_eq!(m.handle(E::CheckpointTransferred), vec![C::RestoreTarget]);
        assert_eq!(m.handle(E::TargetRestored), vec![C::WaitTargetReady]);
        // No endpoint switch before readiness, no teardown before switch.
        assert!(!m.cut_over());
        assert_eq!(m.handle(E::TargetReady), vec![C::SwitchEndpoints]);
        assert_eq!(m.handle(E::EndpointsSwitched), vec![C::TeardownSource]);
        assert!(m.cut_over());
        assert_eq!(m.handle(E::SourceTornDown), Vec::<C>::new());
        assert_eq!(m.state(), S::Done);
        assert!(m.is_terminal());
    }

    #[test]
    fn failure_at_each_stage_before_cutover_rolls_back_to_source() {
        // (stage awaiting ack, target may be running, source stopped)
        for (stage, target_may_run, source_stopped) in [
            (S::PreCopyingVolume, false, false),
            (S::Checkpointing, false, true),
            (S::TransferringCheckpoint, false, true),
            (S::RestoringTarget, true, true),
            (S::WaitingTargetReady, true, true),
            (S::SwitchingEndpoints, true, true),
        ] {
            let mut m = drive_to(stage);
            let cmds = m.handle(E::StageFailed);
            if target_may_run {
                // Target stops first; source resumes only after that ack,
                // so the two never write at once.
                assert_eq!(cmds, vec![C::StopTarget], "stage {stage:?}");
                assert_eq!(
                    m.handle(E::TargetStopped),
                    vec![C::DiscardTarget, C::ResumeSource],
                    "stage {stage:?}"
                );
            } else if source_stopped {
                assert_eq!(
                    cmds,
                    vec![C::DiscardTarget, C::ResumeSource],
                    "stage {stage:?}"
                );
            } else {
                // Source never stopped serving; nothing to resume.
                assert_eq!(cmds, vec![C::DiscardTarget], "stage {stage:?}");
                assert_eq!(
                    m.state(),
                    S::Aborted {
                        reason: A::StageFailed
                    }
                );
                continue;
            }
            assert_eq!(m.handle(E::SourceResumed), Vec::<C>::new());
            assert_eq!(
                m.state(),
                S::Aborted {
                    reason: A::StageFailed
                }
            );
            assert!(!m.cut_over());
        }
    }

    #[test]
    fn abort_before_cutover_rolls_back_but_not_after() {
        let mut m = drive_to(S::WaitingTargetReady);
        assert_eq!(m.handle(E::AbortRequested), vec![C::StopTarget]);
        assert_eq!(
            m.handle(E::TargetStopped),
            vec![C::DiscardTarget, C::ResumeSource]
        );
        m.handle(E::SourceResumed);
        assert_eq!(
            m.state(),
            S::Aborted {
                reason: A::Requested
            }
        );

        // After cutover an abort cannot undo the move, and a teardown
        // failure retries teardown instead of rolling back.
        let mut m = drive_to(S::TearingDownSource);
        assert_eq!(m.handle(E::AbortRequested), Vec::<C>::new());
        assert_eq!(m.state(), S::TearingDownSource);
        assert_eq!(m.handle(E::StageFailed), vec![C::TeardownSource]);
        m.handle(E::SourceTornDown);
        assert_eq!(m.state(), S::Done);
    }

    #[test]
    fn source_failure_after_transfer_proceeds_but_removes_rollback() {
        // Source dies with the checkpoint already on the target: the
        // move can still complete.
        let mut m = drive_to(S::RestoringTarget);
        assert_eq!(m.handle(E::SourceFailed), Vec::<C>::new());
        m.handle(E::TargetRestored);
        m.handle(E::TargetReady);
        m.handle(E::EndpointsSwitched);
        m.handle(E::SourceTornDown);
        assert_eq!(m.state(), S::Done);

        // Same start, but the target then fails: no ResumeSource is
        // emitted to a dead source, and the copy is retained (no
        // DiscardTarget) for recovery.
        let mut m = drive_to(S::WaitingTargetReady);
        m.handle(E::SourceFailed);
        let cmds = m.handle(E::StageFailed);
        assert_eq!(cmds, Vec::<C>::new());
        assert_eq!(
            m.state(),
            S::Aborted {
                reason: A::SourceFailed
            }
        );
    }

    #[test]
    fn source_failure_before_transfer_aborts_and_retains_copy() {
        for stage in [
            S::PreCopyingVolume,
            S::Checkpointing,
            S::TransferringCheckpoint,
        ] {
            let mut m = drive_to(stage);
            let cmds = m.handle(E::SourceFailed);
            assert_eq!(cmds, Vec::<C>::new(), "stage {stage:?}");
            assert_eq!(
                m.state(),
                S::Aborted {
                    reason: A::SourceFailed
                }
            );
        }
    }

    #[test]
    fn stale_and_out_of_order_acks_never_skip_a_stage() {
        let mut m = started();
        // Acks for later stages arriving early are ignored.
        for event in [
            E::Checkpointed,
            E::CheckpointTransferred,
            E::TargetRestored,
            E::TargetReady,
            E::EndpointsSwitched,
            E::SourceTornDown,
        ] {
            assert_eq!(m.handle(event), Vec::<C>::new());
            assert_eq!(m.state(), S::PreCopyingVolume);
        }
        m.handle(E::VolumePreCopied);
        // Duplicate ack of the finished stage is ignored too.
        assert_eq!(m.handle(E::VolumePreCopied), Vec::<C>::new());
        assert_eq!(m.state(), S::Checkpointing);
    }

    #[test]
    fn source_failure_during_rollback_stop_wait_retains_copy() {
        // Rollback is waiting for the target to stop when the source
        // dies: no ResumeSource may be sent to the dead source, and
        // the target copy must be retained (no DiscardTarget).
        let mut m = drive_to(S::WaitingTargetReady);
        assert_eq!(m.handle(E::StageFailed), vec![C::StopTarget]);
        assert_eq!(m.handle(E::SourceFailed), Vec::<C>::new());
        // Tick still re-emits the outstanding stop while waiting.
        assert_eq!(m.handle(E::Tick), vec![C::StopTarget]);
        assert_eq!(m.handle(E::TargetStopped), Vec::<C>::new());
        assert_eq!(
            m.state(),
            S::Aborted {
                reason: A::SourceFailed
            }
        );

        // Same, but the stop is acknowledged by TargetFailed.
        let mut m = drive_to(S::WaitingTargetReady);
        m.handle(E::StageFailed);
        m.handle(E::SourceFailed);
        assert_eq!(m.handle(E::TargetFailed), Vec::<C>::new());
        assert_eq!(
            m.state(),
            S::Aborted {
                reason: A::SourceFailed
            }
        );
    }

    #[test]
    fn target_failure_during_rollback_stop_wait_resumes_source() {
        // TargetFailed means confirmed not running, so it completes
        // the rollback stop wait without needing a Tick re-emit.
        let mut m = drive_to(S::WaitingTargetReady);
        assert_eq!(m.handle(E::StageFailed), vec![C::StopTarget]);
        assert_eq!(
            m.handle(E::TargetFailed),
            vec![C::DiscardTarget, C::ResumeSource]
        );
        assert_eq!(m.handle(E::SourceResumed), Vec::<C>::new());
        assert_eq!(
            m.state(),
            S::Aborted {
                reason: A::StageFailed
            }
        );
    }

    #[test]
    fn tick_reemits_outstanding_command_only() {
        for (stage, outstanding) in [
            (S::PreCopyingVolume, C::PreCopyVolume),
            (S::Checkpointing, C::CheckpointSource),
            (S::TransferringCheckpoint, C::TransferCheckpoint),
            (S::RestoringTarget, C::RestoreTarget),
            (S::WaitingTargetReady, C::WaitTargetReady),
            (S::SwitchingEndpoints, C::SwitchEndpoints),
            (S::TearingDownSource, C::TeardownSource),
        ] {
            let mut m = drive_to(stage);
            assert_eq!(m.handle(E::Tick), vec![outstanding], "stage {stage:?}");
            assert_eq!(m.state(), stage);
        }
        let mut m = drive_to(S::TearingDownSource);
        m.handle(E::SourceTornDown);
        assert_eq!(m.handle(E::Tick), Vec::<C>::new());
    }
}
