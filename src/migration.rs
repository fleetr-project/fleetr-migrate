//! Sans-IO migration planners for stages 1 and 2 (see `docs/live-migration.md`).
//!
//! A planner is a pure transition function: the caller (the controller) feeds
//! it [`Stage1Event`]s / [`Stage2Event`]s reported by executors on the source
//! and target nodes and carries out the commands it returns. The planner does
//! no I/O, reads no clock, and spawns nothing, so the whole cutover ordering
//! can be driven deterministically in tests, including dropped and delayed
//! acknowledgements.
//!
//! # Executor contract
//!
//! Commands are idempotent and must be executed serially per Pod: delivering
//! the same command twice (the planner re-emits the outstanding command on
//! [`Stage1Event::Tick`] when an acknowledgement is lost) has the same effect
//! as delivering it once. That obliges the executor to dedupe by step: a
//! delayed duplicate of an earlier step (say `CopyFinalDelta`) that arrives
//! after a later step completed (say the target started) must be
//! acknowledged without re-executing, and copies must be applied in
//! snapshot-generation order so a stale copy landing late cannot overwrite
//! newer target data. Acknowledgements may likewise be duplicated or arrive
//! after the planner has moved on; stale ones are ignored.
//!
//! Two event meanings carry the safety argument, so they are defined narrowly:
//!
//! - [`Stage1Event::SourceFenced`] means the source writer is provably
//!   stopped: either the source agent acknowledged stopping it, or its Node
//!   lease expired and self-fencing (fleetr-agent) guarantees it stopped
//!   before expiry. A mere timeout is never enough to report this event.
//! - [`Stage1Event::TargetFailed`] / [`Stage2Event::TargetFailed`] mean the
//!   target process is confirmed not running, so resuming or restoring the
//!   source cannot create a second writer.
//!
//! Stage-2 drain commands follow the same dedupe rule: a duplicate
//! `DrainSource` (re-emitted on [`Stage2Event::Tick`] when the first delivery
//! was lost) is acknowledged without restarting the drain or resetting its
//! timer, so the timeout is measured from the first delivery that landed.
//! `RestoreSourceTargets` cancels any in-progress drain: the source resumes
//! accepting new connections and its drain timer is cancelled. The executor
//! never stops the source on drain-timer expiry by itself; expiry is only
//! reported as [`Stage2Event::DrainTimeout`] and the planner decides whether
//! `StopSource` follows, so a stale timer cannot stop a restored source.
//!
//! # Invariants (stage 1)
//!
//! - `StartTarget` is emitted only after the source is fenced, the final
//!   delta is acknowledged, and the target copy is verified, in that order.
//!   Out-of-order or early acknowledgements never skip a step.
//! - At most one writer exists at any time: the source writes until fenced,
//!   nobody writes during final copy / verification / target start, and the
//!   target writes only after `TargetStarted`.
//! - Pre-copy always terminates: after `max_rounds` rounds that still leave
//!   more than the cutover threshold dirty, the migration aborts explicitly
//!   ([`AbortReason::NonConverging`]) with the source still the writer,
//!   instead of looping forever.

/// Why a migration ended without moving the Pod.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbortReason {
    /// Pre-copy did not shrink the dirty set to the cutover threshold within
    /// `max_rounds` rounds. The source is still the writer; retrying later
    /// (or with a larger threshold / longer downtime budget) is a policy
    /// decision for the caller, not something the planner loops on.
    NonConverging,
    /// The caller asked to abort before the point of no return.
    Requested,
    /// The source node or writer failed.
    SourceFailed,
    /// The target node or process failed (confirmed not running).
    TargetFailed,
}

/// Which side may write the volume, as far as the planner knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Writer {
    /// The source Pod is the writer.
    Source,
    /// Nobody may write: the source is fenced and the target has not started
    /// (or both sides are gone).
    None,
    /// The target Pod is the writer.
    Target,
    /// The source may or may not still be writing (a fence or resume is in
    /// flight, or the source failed while a fence was unacknowledged). The
    /// target is definitely not writing; the planner never starts it from
    /// this state.
    Unknown,
}

/// Tuning for stage-1 pre-copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stage1Config {
    max_rounds: u32,
    cutover_threshold_extents: u64,
}

/// Caller-measured inputs for [`Stage1Config::from_measurements`].
/// [`crate::MeasurementTracker`] derives these from observed copy rounds;
/// a caller may also construct them directly (e.g. from a volume
/// dirty-rate probe).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stage1Measurements {
    /// Dirty extents the first pre-copy round has to copy.
    pub initial_dirty_extents: u64,
    /// Rate at which the still-running source dirties volume bytes.
    pub dirty_bytes_per_sec: u64,
    /// Size of one extent in bytes.
    pub extent_size_bytes: u64,
    /// Sustained copy bandwidth to the target in bytes per second.
    pub copy_bandwidth_bytes_per_sec: u64,
    /// Downtime budget for the fenced final delta, in milliseconds.
    pub downtime_budget_ms: u64,
}

impl Stage1Config {
    /// Cap on `max_rounds` derived by [`Stage1Config::from_measurements`]:
    /// a workload whose dirty set never shrinks to the cutover threshold
    /// gets this many pre-copy rounds and then aborts `NonConverging`
    /// instead of looping forever.
    pub const MAX_DERIVED_ROUNDS: u32 = 64;

    /// `max_rounds` bounds pre-copy rounds (clamped to at least 1 so a
    /// migration always makes one attempt and always terminates).
    /// `cutover_threshold_extents` is the dirty-extent count at or below
    /// which the planner stops pre-copying and fences the source for the
    /// final delta; it trades downtime (final-delta size) against rounds.
    pub fn new(max_rounds: u32, cutover_threshold_extents: u64) -> Self {
        Self {
            max_rounds: max_rounds.max(1),
            cutover_threshold_extents,
        }
    }

    /// Derive tuning from measured inputs instead of the fixed defaults.
    ///
    /// `cutover_threshold_extents` is the largest final delta copyable
    /// within the downtime budget: `floor(bandwidth * budget / extent
    /// size)`. It is 0 when even one extent exceeds the budget (or the
    /// bandwidth, extent size, or budget is 0): only a fully clean dirty
    /// set then cuts over within budget, rather than silently exceeding
    /// the budget by one extent.
    ///
    /// `max_rounds` models each round as dirtying
    /// `ceil(dirty_extents * dirty_bytes_per_sec / bandwidth)` new extents
    /// while it copies (the extent size cancels: copy time is
    /// `extents * extent_size / bandwidth`, and bytes dirtied in that time
    /// re-dirty whole extents). It is the first round whose resulting
    /// dirty set fits the threshold, at least 1, and
    /// [`Stage1Config::MAX_DERIVED_ROUNDS`] when the dirty set never gets
    /// there: dirty rate at or above the copy bandwidth, a stall above the
    /// threshold from extent-granularity rounding (e.g. threshold 0 with
    /// any dirtying at all), or zero bandwidth. The model assumes constant
    /// dirty rate and bandwidth; it sizes the round bound, it does not
    /// predict a specific migration.
    pub fn from_measurements(m: Stage1Measurements) -> Self {
        let threshold = if m.extent_size_bytes == 0 {
            0
        } else {
            // u128: bandwidth * budget_ms can overflow u64.
            let copyable_bytes =
                m.copy_bandwidth_bytes_per_sec as u128 * m.downtime_budget_ms as u128 / 1_000;
            u64::try_from(copyable_bytes / m.extent_size_bytes as u128).unwrap_or(u64::MAX)
        };

        let bandwidth = m.copy_bandwidth_bytes_per_sec;
        let mut dirty = m.initial_dirty_extents;
        let mut max_rounds = Self::MAX_DERIVED_ROUNDS;
        if bandwidth > 0 {
            for round in 1..=Self::MAX_DERIVED_ROUNDS {
                // Extents dirtied while copying `dirty` extents. The
                // product of two u64s fits in u128, so no overflow.
                let next = u64::try_from(
                    (dirty as u128 * m.dirty_bytes_per_sec as u128).div_ceil(bandwidth as u128),
                )
                .unwrap_or(u64::MAX);
                if next <= threshold {
                    max_rounds = round;
                    break;
                }
                if next >= dirty {
                    // Not shrinking (dirty rate >= bandwidth, or rounding
                    // stall): later rounds stay at or above this dirty
                    // set, so the threshold is unreachable. Keep the cap
                    // so the planner still terminates in NonConverging.
                    break;
                }
                dirty = next;
            }
        }
        Self::new(max_rounds, threshold)
    }

    pub fn max_rounds(&self) -> u32 {
        self.max_rounds
    }

    pub fn cutover_threshold_extents(&self) -> u64 {
        self.cutover_threshold_extents
    }
}

impl Default for Stage1Config {
    fn default() -> Self {
        // Fixed defaults (8 rounds, 16 extents): the fallback when no
        // measurement tracker has enough copy-round samples to derive
        // tuning (see crate::measurement). shortcut: the executor can
        // feed a tracker through its timed entry points, but no
        // agent/ctl shell wiring constructs it with one or supplies
        // round times yet, so shipped callers still land here.
        Self::new(8, 16)
    }
}

/// Stage-1 planner state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage1State {
    /// Iteratively copying dirty extents while the source keeps writing.
    PreCopying { round: u32 },
    /// Dirty set is small enough; waiting for proof the source stopped.
    FencingSource,
    /// Source fenced; copying the extents dirtied since the last round.
    CopyingFinalDelta,
    /// Final delta acknowledged; checking the target copy (e.g. generation
    /// and checksum comparison) before starting anything on it.
    VerifyingTarget,
    /// Verified; starting the Pod on the target.
    StartingTarget,
    /// Cutover failed or was aborted after fencing began; resuming the
    /// source writer. Ends in `Aborted` once the source confirms.
    RollingBack { reason: AbortReason },
    /// The Pod now runs on the target.
    Done,
    /// The Pod did not move. See [`Writer`] for who may write now.
    Aborted { reason: AbortReason },
}

/// Events reported to the stage-1 planner by executors / the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage1Event {
    /// A pre-copy round finished. `dirty_extents` is how many extents were
    /// dirtied after the snapshot this round copied (i.e. what a next round
    /// would still have to copy). Acks for other rounds are stale and
    /// ignored.
    DeltaCopied { round: u32, dirty_extents: u64 },
    /// The source writer is provably stopped (see module docs).
    SourceFenced,
    /// The final delta (everything dirtied since the last pre-copy round,
    /// copied after fencing) is on the target.
    FinalDeltaCopied,
    /// The target copy matches the fenced source generation.
    TargetVerified,
    /// The Pod is running on the target and may write.
    TargetStarted,
    /// The source writer resumed after a rollback.
    SourceResumed,
    /// The source node/writer failed or became unreachable.
    SourceFailed,
    /// The target failed and is confirmed not running (see module docs).
    TargetFailed,
    /// The caller wants to abandon the migration if still possible.
    AbortRequested,
    /// Periodic wakeup: re-emit the outstanding command so a lost
    /// acknowledgement does not stall the migration. Commands are
    /// idempotent, so re-emitting is safe.
    Tick,
}

/// Commands the caller must execute for the stage-1 planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage1Command {
    /// Copy extents dirtied since the previous round's snapshot.
    CopyDelta { round: u32 },
    /// Stop the source writer and prove it (ack or lease-expiry fencing).
    FenceSource,
    /// Copy the remaining dirty extents now that the source is fenced.
    CopyFinalDelta,
    /// Verify the target copy against the fenced source generation.
    VerifyTarget,
    /// Start the Pod on the target. Only ever emitted after fencing, final
    /// delta, and verification, in that order.
    StartTarget,
    /// Clean up the fenced source Pod after the target started.
    StopSource,
    /// Resume the source writer after a rollback. The executor serializes
    /// this against any in-flight fence for the same Pod.
    ResumeSource,
    /// Throw away the (now stale) target copy.
    DiscardTargetCopy,
}

/// Stage-1 planner: volume pre-copy with a short fenced cutover.
#[derive(Debug, Clone)]
pub struct Stage1Migration {
    config: Stage1Config,
    state: Stage1State,
    writer: Writer,
}

impl Stage1Migration {
    /// Begin a migration: round 1 of pre-copy.
    pub fn start(config: Stage1Config) -> (Self, Vec<Stage1Command>) {
        (
            Self {
                config,
                state: Stage1State::PreCopying { round: 1 },
                writer: Writer::Source,
            },
            vec![Stage1Command::CopyDelta { round: 1 }],
        )
    }

    pub fn state(&self) -> Stage1State {
        self.state
    }

    pub fn writer(&self) -> Writer {
        self.writer
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self.state, Stage1State::Done | Stage1State::Aborted { .. })
    }

    fn abort(&mut self, reason: AbortReason, writer: Writer) -> Vec<Stage1Command> {
        self.state = Stage1State::Aborted { reason };
        self.writer = writer;
        Vec::new()
    }

    fn roll_back(&mut self, reason: AbortReason) -> Vec<Stage1Command> {
        self.state = Stage1State::RollingBack { reason };
        self.writer = Writer::Unknown;
        vec![Stage1Command::ResumeSource]
    }

    /// Feed one event; returns the commands to execute next (often empty).
    pub fn handle(&mut self, event: Stage1Event) -> Vec<Stage1Command> {
        use Stage1Command as C;
        use Stage1Event as E;
        use Stage1State as S;
        match (self.state, event) {
            (
                S::PreCopying { round },
                E::DeltaCopied {
                    round: acked,
                    dirty_extents,
                },
            ) if acked == round => {
                if dirty_extents <= self.config.cutover_threshold_extents {
                    // Small enough: fence first, copy the rest after. The
                    // source is still writing until the fence lands.
                    self.state = S::FencingSource;
                    self.writer = Writer::Unknown;
                    vec![C::FenceSource]
                } else if round >= self.config.max_rounds {
                    // Explicit decision state instead of another round: the
                    // dirty set is not converging under this budget.
                    let mut cmds = self.abort(AbortReason::NonConverging, Writer::Source);
                    cmds.push(C::DiscardTargetCopy);
                    cmds
                } else {
                    self.state = S::PreCopying { round: round + 1 };
                    vec![C::CopyDelta { round: round + 1 }]
                }
            }
            (S::PreCopying { .. }, E::AbortRequested) => {
                let mut cmds = self.abort(AbortReason::Requested, Writer::Source);
                cmds.push(C::DiscardTargetCopy);
                cmds
            }
            (S::PreCopying { .. }, E::TargetFailed) => {
                let mut cmds = self.abort(AbortReason::TargetFailed, Writer::Source);
                cmds.push(C::DiscardTargetCopy);
                cmds
            }
            (S::PreCopying { .. }, E::SourceFailed) => {
                // The target copy is incomplete (dirty extents remain), so
                // it must not be started; keep it for recovery rather than
                // discarding the only remaining copy of acknowledged writes.
                self.abort(AbortReason::SourceFailed, Writer::None)
            }
            (S::PreCopying { round }, E::Tick) => vec![C::CopyDelta { round }],

            (S::FencingSource, E::SourceFenced) => {
                self.state = S::CopyingFinalDelta;
                self.writer = Writer::None;
                vec![C::CopyFinalDelta]
            }
            (S::FencingSource, E::AbortRequested) => self.roll_back(AbortReason::Requested),
            (S::FencingSource, E::TargetFailed) => self.roll_back(AbortReason::TargetFailed),
            (S::FencingSource, E::SourceFailed) => {
                // The fence was never proven, so the source may still be
                // writing (partition). Never start the target; recovery
                // waits for lease expiry / operator decision outside this
                // planner, and the target copy is retained.
                self.abort(AbortReason::SourceFailed, Writer::Unknown)
            }
            (S::FencingSource, E::Tick) => vec![C::FenceSource],

            (S::CopyingFinalDelta, E::FinalDeltaCopied) => {
                self.state = S::VerifyingTarget;
                vec![C::VerifyTarget]
            }
            (S::CopyingFinalDelta, E::AbortRequested) => self.roll_back(AbortReason::Requested),
            (S::CopyingFinalDelta, E::TargetFailed) => self.roll_back(AbortReason::TargetFailed),
            (S::CopyingFinalDelta, E::SourceFailed) => {
                // Final delta may be incomplete and the source cannot
                // resume: nobody writes, target must not start.
                self.abort(AbortReason::SourceFailed, Writer::None)
            }
            (S::CopyingFinalDelta, E::Tick) => vec![C::CopyFinalDelta],

            (S::VerifyingTarget, E::TargetVerified) => {
                self.state = S::StartingTarget;
                vec![C::StartTarget]
            }
            (S::VerifyingTarget, E::AbortRequested) => self.roll_back(AbortReason::Requested),
            (S::VerifyingTarget, E::TargetFailed) => self.roll_back(AbortReason::TargetFailed),
            (S::VerifyingTarget, E::Tick) => vec![C::VerifyTarget],
            // SourceFailed here is not fatal: the final delta is already
            // acknowledged and the source was fenced, so verification and
            // start proceed. It falls through to the ignore arm.
            (S::StartingTarget, E::TargetStarted) => {
                self.state = S::Done;
                self.writer = Writer::Target;
                vec![C::StopSource]
            }
            (S::StartingTarget, E::TargetFailed) => self.roll_back(AbortReason::TargetFailed),
            (S::StartingTarget, E::Tick) => vec![C::StartTarget],
            // AbortRequested / SourceFailed here are too late / irrelevant:
            // the start is in flight and the source is fenced. The migration
            // completes, or TargetFailed rolls it back.
            (S::RollingBack { reason }, E::SourceResumed) => {
                let mut cmds = self.abort(reason, Writer::Source);
                cmds.push(C::DiscardTargetCopy);
                cmds
            }
            (S::RollingBack { .. }, E::SourceFailed) => {
                self.abort(AbortReason::SourceFailed, Writer::None)
            }
            (S::RollingBack { .. }, E::Tick) => vec![C::ResumeSource],

            // Everything else is stale, duplicated, out of order, or arrives
            // in a terminal state: ignore it rather than skipping a step.
            _ => Vec::new(),
        }
    }
}

/// Tuning for stage-2 readiness-linked moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stage2Config {
    drain_timeout_ms: u64,
}

impl Stage2Config {
    /// Floor for a drain timeout derived by
    /// [`Stage2Config::from_measurements`]: even very short-lived
    /// connections get this long to notice the target switch and close.
    pub const MIN_DERIVED_DRAIN_TIMEOUT_MS: u64 = 1_000;

    /// Cap for a drain timeout derived by
    /// [`Stage2Config::from_measurements`]: past this, holding the source
    /// for a few long-lived connections costs more than force-draining
    /// them.
    pub const MAX_DERIVED_DRAIN_TIMEOUT_MS: u64 = 300_000;

    /// How long the source may drain existing connections after targets
    /// switch before it is stopped anyway.
    pub fn new(drain_timeout_ms: u64) -> Self {
        Self { drain_timeout_ms }
    }

    /// Derive the drain budget from measured Service/Ingress connection
    /// lifetimes (milliseconds) instead of the fixed default.
    ///
    /// Rule: empty input yields the default (30_000 ms). Otherwise take
    /// the nearest-rank 95th percentile of the lifetimes, multiply by 5/4
    /// rounding up (headroom for the tail above the percentile), and
    /// clamp into
    /// [`Stage2Config::MIN_DERIVED_DRAIN_TIMEOUT_MS`]..=[`Stage2Config::MAX_DERIVED_DRAIN_TIMEOUT_MS`].
    /// The input slice is not mutated; the percentile is taken from a
    /// sorted copy. Arithmetic is widened to `u128`, so a lifetime near
    /// `u64::MAX` clamps to the cap instead of overflowing.
    ///
    /// Hypothesis (RULES.md #7): the 95th percentile, the 5/4 headroom,
    /// and the 1 s / 300 s clamps are unmeasured choices. Verify by
    /// comparing the forced-drain rate in the migration E2E against the
    /// measured lifetimes fed in here: if forced drains stay common at
    /// the derived budget, the percentile or headroom is too small; if
    /// drains always finish far inside it, they are too large.
    pub fn from_measurements(lifetimes_ms: &[u64]) -> Self {
        if lifetimes_ms.is_empty() {
            return Self::default();
        }
        let mut sorted = lifetimes_ms.to_vec();
        sorted.sort_unstable();
        // Nearest-rank 95th percentile: rank ceil(19n/20) = n - n/20
        // (1-based), which avoids overflow for any slice length.
        let rank = sorted.len() - sorted.len() / 20;
        let p95 = sorted[rank - 1] as u128;
        let scaled = (p95 * 5).div_ceil(4);
        let clamped = scaled.clamp(
            Self::MIN_DERIVED_DRAIN_TIMEOUT_MS as u128,
            Self::MAX_DERIVED_DRAIN_TIMEOUT_MS as u128,
        );
        Self::new(clamped as u64)
    }

    pub fn drain_timeout_ms(&self) -> u64 {
        self.drain_timeout_ms
    }
}

impl Default for Stage2Config {
    fn default() -> Self {
        // Fixed 30 s drain budget: the fallback when no measurement
        // tracker has enough connection-lifetime samples to derive one
        // (see crate::measurement). shortcut: the crate-side drain
        // adapter (crate::drain) records connection lifetimes into a
        // tracker, but no agent/ctl shell wiring drives it from real
        // connections yet, so shipped callers still land here.
        Self::new(30_000)
    }
}

/// Stage-2 planner state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage2State {
    /// Target Pod started, waiting for readiness. Source still serving.
    WaitingReady,
    /// Target ready; switching Service/Ingress targets to it.
    SwitchingTargets,
    /// Targets switched; source draining existing connections.
    DrainingSource,
    /// Move complete. `forced_drain` is true when the drain timeout fired
    /// and the source was stopped with connections possibly still open.
    Done { forced_drain: bool },
    /// The Pod did not move (or targets were restored to the source).
    Aborted { reason: AbortReason },
}

/// Events reported to the stage-2 planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage2Event {
    /// The target Pod passed readiness.
    TargetReady,
    /// Service/Ingress targets now point at the target. The switch is one
    /// atomic API update, so this ack is all-or-nothing.
    TargetsSwitched,
    /// The source finished draining existing connections.
    SourceDrained,
    /// The drain budget elapsed with connections still open. The executor
    /// owns the drain timer and reports this; the planner has no clock.
    DrainTimeout,
    /// The source failed. Before the switch this only removes the fallback;
    /// during drain it ends the drain.
    SourceFailed,
    /// The target failed and is confirmed not running (see module docs).
    TargetFailed,
    /// The caller wants to abandon the move if still possible.
    AbortRequested,
    /// Periodic wakeup: re-emit the outstanding command (idempotent).
    Tick,
}

/// Commands the caller must execute for the stage-2 planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage2Command {
    /// Start the replacement Pod on the target node.
    StartTarget,
    /// Point Service/Ingress targets at the target Pod.
    SwitchTargets,
    /// Point Service/Ingress targets back at the source Pod (rollback while
    /// the source process is still up). Cancels any in-progress drain: the
    /// source resumes accepting new connections and its drain timer is
    /// cancelled, so no later timer expiry may stop the restored source.
    RestoreSourceTargets,
    /// Stop accepting new connections on the source; report `SourceDrained`
    /// or `DrainTimeout` (after `timeout_ms`) back. Idempotent: a duplicate
    /// delivery is deduped by step and must not reset the drain timer.
    DrainSource { timeout_ms: u64 },
    /// Stop the source Pod (drained, timed out, or already failed).
    StopSource,
    /// Stop the target Pod after an abort before the switch.
    StopTarget,
}

/// Stage-2 planner: stateless / readiness-linked zero-downtime move.
///
/// Both Pods may run at once (the workload is stateless), so there is no
/// single-writer rule here; the ordering rule is that targets switch only
/// after the target is ready, and the source stops only after the switch
/// plus drain (or drain timeout).
#[derive(Debug, Clone)]
pub struct Stage2Migration {
    config: Stage2Config,
    state: Stage2State,
    source_failed: bool,
}

impl Stage2Migration {
    /// Begin a move: start the target Pod; the source keeps serving.
    pub fn start(config: Stage2Config) -> (Self, Vec<Stage2Command>) {
        (
            Self {
                config,
                state: Stage2State::WaitingReady,
                source_failed: false,
            },
            vec![Stage2Command::StartTarget],
        )
    }

    pub fn state(&self) -> Stage2State {
        self.state
    }

    pub fn is_terminal(&self) -> bool {
        matches!(
            self.state,
            Stage2State::Done { .. } | Stage2State::Aborted { .. }
        )
    }

    fn abort(&mut self, reason: AbortReason) -> Vec<Stage2Command> {
        self.state = Stage2State::Aborted { reason };
        Vec::new()
    }

    /// Feed one event; returns the commands to execute next (often empty).
    pub fn handle(&mut self, event: Stage2Event) -> Vec<Stage2Command> {
        use Stage2Command as C;
        use Stage2Event as E;
        use Stage2State as S;
        match (self.state, event) {
            (S::WaitingReady, E::TargetReady) => {
                self.state = S::SwitchingTargets;
                vec![C::SwitchTargets]
            }
            (S::WaitingReady, E::AbortRequested) => {
                let mut cmds = self.abort(AbortReason::Requested);
                cmds.push(C::StopTarget);
                cmds
            }
            (S::WaitingReady, E::TargetFailed) => {
                let mut cmds = self.abort(AbortReason::TargetFailed);
                cmds.push(C::StopTarget);
                cmds
            }
            (S::WaitingReady, E::SourceFailed) => {
                // No fallback left, but the target can still take over once
                // ready; the drain step is skipped after the switch.
                self.source_failed = true;
                Vec::new()
            }
            (S::WaitingReady, E::Tick) => vec![C::StartTarget],

            (S::SwitchingTargets, E::TargetsSwitched) => {
                if self.source_failed {
                    self.state = S::Done {
                        forced_drain: false,
                    };
                    vec![C::StopSource]
                } else {
                    self.state = S::DrainingSource;
                    vec![C::DrainSource {
                        timeout_ms: self.config.drain_timeout_ms,
                    }]
                }
            }
            (S::SwitchingTargets, E::TargetFailed) => {
                // The switch is atomic but may already have landed; point
                // targets back at the still-running source if there is one.
                let mut cmds = self.abort(AbortReason::TargetFailed);
                if !self.source_failed {
                    cmds.push(C::RestoreSourceTargets);
                }
                cmds
            }
            (S::SwitchingTargets, E::SourceFailed) => {
                self.source_failed = true;
                Vec::new()
            }
            (S::SwitchingTargets, E::Tick) => vec![C::SwitchTargets],
            // AbortRequested during the switch is too late: the atomic
            // update is in flight, so the move completes through drain.
            (S::DrainingSource, E::SourceDrained) => {
                self.state = S::Done {
                    forced_drain: false,
                };
                vec![C::StopSource]
            }
            (S::DrainingSource, E::DrainTimeout) => {
                self.state = S::Done { forced_drain: true };
                vec![C::StopSource]
            }
            (S::DrainingSource, E::SourceFailed) => {
                self.state = S::Done {
                    forced_drain: false,
                };
                vec![C::StopSource]
            }
            (S::DrainingSource, E::TargetFailed) => {
                // The source process is still up (StopSource not yet
                // issued), so targets can move back to it.
                // RestoreSourceTargets also cancels the in-progress drain
                // (module docs): the source accepts new connections again
                // and its drain timer is cancelled, so a stale
                // DrainTimeout afterwards is ignored below and can never
                // stop the restored fallback.
                let mut cmds = self.abort(AbortReason::TargetFailed);
                cmds.push(C::RestoreSourceTargets);
                cmds
            }
            (S::DrainingSource, E::Tick) => {
                // Re-emit so a lost DrainSource delivery cannot stall the
                // migration with targets already switched. The executor
                // dedupes duplicates by step without resetting its drain
                // timer (see module docs), so this cannot extend the drain.
                vec![C::DrainSource {
                    timeout_ms: self.config.drain_timeout_ms,
                }]
            }
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    fn stage1() -> Stage1Migration {
        Stage1Migration::start(Stage1Config::new(4, 2)).0
    }

    /// Drive a fresh stage-1 planner to the fencing step.
    fn fencing() -> Stage1Migration {
        let mut m = stage1();
        assert_eq!(
            m.handle(Stage1Event::DeltaCopied {
                round: 1,
                dirty_extents: 2
            }),
            vec![Stage1Command::FenceSource]
        );
        m
    }

    #[test]
    fn precopy_rounds_until_dirty_set_fits_threshold() {
        let (mut m, cmds) = Stage1Migration::start(Stage1Config::new(4, 2));
        assert_eq!(cmds, vec![Stage1Command::CopyDelta { round: 1 }]);
        assert_eq!(m.writer(), Writer::Source);
        assert_eq!(
            m.handle(Stage1Event::DeltaCopied {
                round: 1,
                dirty_extents: 9
            }),
            vec![Stage1Command::CopyDelta { round: 2 }]
        );
        // Exactly at the threshold still cuts over.
        assert_eq!(
            m.handle(Stage1Event::DeltaCopied {
                round: 2,
                dirty_extents: 2
            }),
            vec![Stage1Command::FenceSource]
        );
        assert_eq!(m.state(), Stage1State::FencingSource);
        assert_eq!(m.writer(), Writer::Unknown);
    }

    #[test]
    fn non_converging_precopy_aborts_explicitly_with_source_still_writing() {
        let mut m = stage1(); // max 4 rounds, threshold 2
        for round in 1..4 {
            assert_eq!(
                m.handle(Stage1Event::DeltaCopied {
                    round,
                    dirty_extents: 100
                }),
                vec![Stage1Command::CopyDelta { round: round + 1 }]
            );
        }
        // Round 4 still dirty: abort, do not emit a round 5.
        assert_eq!(
            m.handle(Stage1Event::DeltaCopied {
                round: 4,
                dirty_extents: 100
            }),
            vec![Stage1Command::DiscardTargetCopy]
        );
        assert_eq!(
            m.state(),
            Stage1State::Aborted {
                reason: AbortReason::NonConverging
            }
        );
        assert_eq!(m.writer(), Writer::Source);
        assert!(m.is_terminal());
        // Terminal: further events (even a late clean ack) change nothing.
        assert!(m
            .handle(Stage1Event::DeltaCopied {
                round: 5,
                dirty_extents: 0
            })
            .is_empty());
    }

    #[test]
    fn cutover_on_last_round_wins_over_non_convergence() {
        let (mut m, _) = Stage1Migration::start(Stage1Config::new(1, 2));
        assert_eq!(
            m.handle(Stage1Event::DeltaCopied {
                round: 1,
                dirty_extents: 0
            }),
            vec![Stage1Command::FenceSource]
        );
    }

    #[test]
    fn max_rounds_is_clamped_to_at_least_one() {
        assert_eq!(Stage1Config::new(0, 0).max_rounds(), 1);
    }

    fn measurements() -> Stage1Measurements {
        Stage1Measurements {
            initial_dirty_extents: 1_000,
            dirty_bytes_per_sec: 5_000,
            extent_size_bytes: 1_000,
            copy_bandwidth_bytes_per_sec: 10_000,
            downtime_budget_ms: 500,
        }
    }

    #[test]
    fn from_measurements_derives_exact_threshold_and_rounds() {
        // Budget copies 10_000 B/s * 0.5 s = 5_000 bytes = 5 extents.
        // Dirty set halves each round (5_000/10_000, ceiling):
        // 1000 -> 500 -> 250 -> 125 -> 63 -> 32 -> 16 -> 8 -> 4 <= 5,
        // so round 8 is the first that can cut over.
        let config = Stage1Config::from_measurements(measurements());
        assert_eq!(config.cutover_threshold_extents(), 5);
        assert_eq!(config.max_rounds(), 8);
    }

    #[test]
    fn from_measurements_threshold_floors_to_whole_extents() {
        // 3_000_000 B/s * 0.25 s = 750_000 bytes; at 100_000 bytes per
        // extent that is 7 whole extents, not 8 (8 would exceed budget).
        let config = Stage1Config::from_measurements(Stage1Measurements {
            extent_size_bytes: 100_000,
            copy_bandwidth_bytes_per_sec: 3_000_000,
            downtime_budget_ms: 250,
            dirty_bytes_per_sec: 0,
            ..measurements()
        });
        assert_eq!(config.cutover_threshold_extents(), 7);
        // Nothing dirties during the copy, so one round reaches a clean set.
        assert_eq!(config.max_rounds(), 1);
    }

    #[test]
    fn from_measurements_threshold_is_zero_when_one_extent_exceeds_budget() {
        // 1_000 B/s * 0.5 s = 500 bytes < one 1_000-byte extent: the
        // threshold is 0, not a budget-breaking 1.
        let config = Stage1Config::from_measurements(Stage1Measurements {
            copy_bandwidth_bytes_per_sec: 1_000,
            dirty_bytes_per_sec: 0,
            ..measurements()
        });
        assert_eq!(config.cutover_threshold_extents(), 0);
        assert_eq!(config.max_rounds(), 1);
    }

    #[test]
    fn from_measurements_caps_rounds_for_non_converging_dirty_rate() {
        // Dirty rate == bandwidth: the dirty set never shrinks.
        let config = Stage1Config::from_measurements(Stage1Measurements {
            dirty_bytes_per_sec: 10_000,
            ..measurements()
        });
        assert_eq!(config.cutover_threshold_extents(), 5);
        assert_eq!(config.max_rounds(), Stage1Config::MAX_DERIVED_ROUNDS);
        // Dirty rate above bandwidth, even at u64 extremes, neither
        // overflows nor panics and still caps.
        let config = Stage1Config::from_measurements(Stage1Measurements {
            initial_dirty_extents: u64::MAX,
            dirty_bytes_per_sec: u64::MAX,
            copy_bandwidth_bytes_per_sec: 1,
            ..measurements()
        });
        assert_eq!(config.max_rounds(), Stage1Config::MAX_DERIVED_ROUNDS);
    }

    #[test]
    fn from_measurements_handles_degenerate_inputs() {
        // Zero bandwidth: nothing is copyable within any budget and the
        // dirty set cannot shrink; cap rounds so it still terminates.
        let config = Stage1Config::from_measurements(Stage1Measurements {
            copy_bandwidth_bytes_per_sec: 0,
            ..measurements()
        });
        assert_eq!(config.cutover_threshold_extents(), 0);
        assert_eq!(config.max_rounds(), Stage1Config::MAX_DERIVED_ROUNDS);
        // Zero extent size: threshold cannot be sized, so 0.
        let config = Stage1Config::from_measurements(Stage1Measurements {
            extent_size_bytes: 0,
            ..measurements()
        });
        assert_eq!(config.cutover_threshold_extents(), 0);
        // Threshold 0 with ongoing dirtying stalls at 1 extent (ceiling),
        // so this caps instead of claiming convergence.
        assert_eq!(config.max_rounds(), Stage1Config::MAX_DERIVED_ROUNDS);
        // Zero downtime budget: threshold 0; with no dirtying one round
        // still reaches a clean set and can cut over.
        let config = Stage1Config::from_measurements(Stage1Measurements {
            downtime_budget_ms: 0,
            dirty_bytes_per_sec: 0,
            ..measurements()
        });
        assert_eq!(config.cutover_threshold_extents(), 0);
        assert_eq!(config.max_rounds(), 1);
        // Already-clean volume: one round confirms it, never zero rounds.
        let config = Stage1Config::from_measurements(Stage1Measurements {
            initial_dirty_extents: 0,
            ..measurements()
        });
        assert_eq!(config.max_rounds(), 1);
    }

    #[test]
    fn from_measurements_config_drives_planner_to_cutover() {
        // The derived config (8 rounds, threshold 5) is usable as-is:
        // a dirty set shrinking to exactly the threshold fences.
        let config = Stage1Config::from_measurements(measurements());
        let (mut m, _) = Stage1Migration::start(config);
        assert_eq!(
            m.handle(Stage1Event::DeltaCopied {
                round: 1,
                dirty_extents: 5
            }),
            vec![Stage1Command::FenceSource]
        );
        // Default is unchanged for existing callers.
        assert_eq!(Stage1Config::default().max_rounds(), 8);
        assert_eq!(Stage1Config::default().cutover_threshold_extents(), 16);
    }

    #[test]
    fn stale_and_duplicate_delta_acks_are_ignored() {
        let mut m = stage1();
        // Ack for a round that was never issued.
        assert!(m
            .handle(Stage1Event::DeltaCopied {
                round: 7,
                dirty_extents: 0
            })
            .is_empty());
        assert_eq!(m.state(), Stage1State::PreCopying { round: 1 });
        m.handle(Stage1Event::DeltaCopied {
            round: 1,
            dirty_extents: 9,
        });
        // Duplicate of round 1 (e.g. the first ack was delayed, Tick caused
        // a re-copy, both acked): must not advance round 2.
        assert!(m
            .handle(Stage1Event::DeltaCopied {
                round: 1,
                dirty_extents: 0
            })
            .is_empty());
        assert_eq!(m.state(), Stage1State::PreCopying { round: 2 });
    }

    #[test]
    fn target_never_starts_before_fence_final_delta_and_verify() {
        let mut m = stage1();
        // Every later-step ack arriving early is ignored.
        for event in [
            Stage1Event::SourceFenced,
            Stage1Event::FinalDeltaCopied,
            Stage1Event::TargetVerified,
            Stage1Event::TargetStarted,
        ] {
            assert!(m.handle(event).is_empty(), "{event:?}");
            assert_eq!(m.state(), Stage1State::PreCopying { round: 1 });
        }
        let mut m = fencing();
        for event in [
            Stage1Event::FinalDeltaCopied,
            Stage1Event::TargetVerified,
            Stage1Event::TargetStarted,
        ] {
            assert!(m.handle(event).is_empty(), "{event:?}");
            assert_eq!(m.state(), Stage1State::FencingSource);
        }
        assert_eq!(
            m.handle(Stage1Event::SourceFenced),
            vec![Stage1Command::CopyFinalDelta]
        );
        assert_eq!(m.writer(), Writer::None);
        // Verified/started before the final delta ack: still no start.
        assert!(m.handle(Stage1Event::TargetVerified).is_empty());
        assert!(m.handle(Stage1Event::TargetStarted).is_empty());
        assert_eq!(
            m.handle(Stage1Event::FinalDeltaCopied),
            vec![Stage1Command::VerifyTarget]
        );
        assert!(m.handle(Stage1Event::TargetStarted).is_empty());
        assert_eq!(
            m.handle(Stage1Event::TargetVerified),
            vec![Stage1Command::StartTarget]
        );
        assert_eq!(m.writer(), Writer::None);
        assert_eq!(
            m.handle(Stage1Event::TargetStarted),
            vec![Stage1Command::StopSource]
        );
        assert_eq!(m.state(), Stage1State::Done);
        assert_eq!(m.writer(), Writer::Target);
    }

    #[test]
    fn abort_before_fence_keeps_source_as_writer() {
        let mut m = stage1();
        assert_eq!(
            m.handle(Stage1Event::AbortRequested),
            vec![Stage1Command::DiscardTargetCopy]
        );
        assert_eq!(m.writer(), Writer::Source);
        assert!(m.is_terminal());
    }

    #[test]
    fn abort_after_fence_rolls_back_and_resumes_source() {
        let mut m = fencing();
        m.handle(Stage1Event::SourceFenced);
        assert_eq!(
            m.handle(Stage1Event::AbortRequested),
            vec![Stage1Command::ResumeSource]
        );
        assert_eq!(
            m.state(),
            Stage1State::RollingBack {
                reason: AbortReason::Requested
            }
        );
        // A stale fence ack during rollback does not restart cutover.
        assert!(m.handle(Stage1Event::SourceFenced).is_empty());
        assert_eq!(
            m.handle(Stage1Event::SourceResumed),
            vec![Stage1Command::DiscardTargetCopy]
        );
        assert_eq!(m.writer(), Writer::Source);
        assert!(m.is_terminal());
    }

    #[test]
    fn target_failure_after_fence_rolls_back_never_two_writers() {
        let mut m = fencing();
        m.handle(Stage1Event::SourceFenced);
        m.handle(Stage1Event::FinalDeltaCopied);
        assert_eq!(
            m.handle(Stage1Event::TargetVerified),
            vec![Stage1Command::StartTarget]
        );
        // Target confirmed not running: resume the source, do not leave
        // nobody writing and do not claim Done.
        assert_eq!(
            m.handle(Stage1Event::TargetFailed),
            vec![Stage1Command::ResumeSource]
        );
        assert_eq!(m.writer(), Writer::Unknown);
        m.handle(Stage1Event::SourceResumed);
        assert_eq!(
            m.state(),
            Stage1State::Aborted {
                reason: AbortReason::TargetFailed
            }
        );
        assert_eq!(m.writer(), Writer::Source);
    }

    #[test]
    fn source_failure_during_unproven_fence_never_starts_target() {
        let mut m = fencing();
        assert!(m.handle(Stage1Event::SourceFailed).is_empty());
        assert_eq!(
            m.state(),
            Stage1State::Aborted {
                reason: AbortReason::SourceFailed
            }
        );
        // The source may still be writing behind a partition.
        assert_eq!(m.writer(), Writer::Unknown);
    }

    #[test]
    fn source_failure_during_final_copy_aborts_with_no_writer() {
        let mut m = fencing();
        m.handle(Stage1Event::SourceFenced);
        assert!(m.handle(Stage1Event::SourceFailed).is_empty());
        assert_eq!(m.writer(), Writer::None);
        assert!(m.is_terminal());
        // A late final-delta ack must not resurrect the migration.
        assert!(m.handle(Stage1Event::FinalDeltaCopied).is_empty());
    }

    #[test]
    fn source_failure_after_final_delta_still_completes() {
        let mut m = fencing();
        m.handle(Stage1Event::SourceFenced);
        m.handle(Stage1Event::FinalDeltaCopied);
        assert!(m.handle(Stage1Event::SourceFailed).is_empty());
        assert_eq!(m.state(), Stage1State::VerifyingTarget);
        assert_eq!(
            m.handle(Stage1Event::TargetVerified),
            vec![Stage1Command::StartTarget]
        );
    }

    #[test]
    fn source_failure_during_precopy_keeps_target_copy() {
        let mut m = stage1();
        // No DiscardTargetCopy: the incomplete copy is the only remaining
        // copy of acknowledged writes and is kept for recovery.
        assert!(m.handle(Stage1Event::SourceFailed).is_empty());
        assert_eq!(m.writer(), Writer::None);
    }

    #[test]
    fn tick_reemits_outstanding_command_only() {
        let mut m = stage1();
        assert_eq!(
            m.handle(Stage1Event::Tick),
            vec![Stage1Command::CopyDelta { round: 1 }]
        );
        let mut m = fencing();
        assert_eq!(
            m.handle(Stage1Event::Tick),
            vec![Stage1Command::FenceSource]
        );
        m.handle(Stage1Event::SourceFenced);
        assert_eq!(
            m.handle(Stage1Event::Tick),
            vec![Stage1Command::CopyFinalDelta]
        );
        m.handle(Stage1Event::AbortRequested);
        assert_eq!(
            m.handle(Stage1Event::Tick),
            vec![Stage1Command::ResumeSource]
        );
        m.handle(Stage1Event::SourceResumed);
        assert!(m.handle(Stage1Event::Tick).is_empty());
    }

    // --- Simulator: fake volume + write counter under drop/delay --------

    /// Deterministic xorshift RNG so seeds reproduce exactly.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn chance(&mut self, percent: u64) -> bool {
            self.next() % 100 < percent
        }
    }

    /// Fake extent volume: writes bump a generation and dirty an extent;
    /// `dirty_since` mirrors fleetr-volume's generation-based dirty map.
    #[derive(Default)]
    struct FakeVolume {
        extents: BTreeMap<u64, u64>,
        dirty: BTreeMap<u64, u64>, // extent -> generation of last write
        generation: u64,
    }
    impl FakeVolume {
        fn write(&mut self, extent: u64, value: u64) {
            self.generation += 1;
            self.extents.insert(extent, value);
            self.dirty.insert(extent, self.generation);
        }
        fn dirty_since(&self, generation: u64) -> BTreeSet<u64> {
            self.dirty
                .iter()
                .filter(|(_, g)| **g > generation)
                .map(|(id, _)| *id)
                .collect()
        }
    }

    enum Msg {
        Command(Stage1Command),
        Event(Stage1Event),
        /// A copy that started earlier lands on the target now. Carries the
        /// snapshot generation and extent values read at copy start, so
        /// writes that happened during the copy stay dirty.
        CopyDone {
            round: Option<u32>, // None = final delta
            snapshot_generation: u64,
            extents: Vec<(u64, u64)>,
        },
    }

    /// Drive one stage-1 move of a write-counter workload. The source writes
    /// counter values 1, 2, 3, ... (each into extent 0 plus a rotating
    /// extent, so dirty sets exceed the cutover threshold) whenever it is
    /// the active writer; after the move the target continues the same
    /// counter from the copied volume. Commands and acks travel through a
    /// queue that drops and delays them (seeded); `Tick` retransmission is
    /// what makes progress anyway. Asserts: never two active writers, and
    /// the acknowledged counter sequence has no gaps or duplicates. Starting
    /// the target before the final delta landed would replay stale counter
    /// values and fail the contiguity assertion.
    fn simulate_stage1(seed: u64) -> u32 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let (mut planner, cmds) = Stage1Migration::start(Stage1Config::new(64, 2));
        let mut queue: Vec<(u64, Msg)> = Vec::new(); // (deliver_at, msg)
        let mut now: u64 = 0;
        fn send(queue: &mut Vec<(u64, Msg)>, rng: &mut Rng, now: u64, msg: Msg) {
            if rng.chance(25) {
                return; // dropped; Tick retransmission must recover
            }
            let delay = rng.next() % 4;
            queue.push((now + delay, msg));
        }
        for cmd in cmds {
            send(&mut queue, &mut rng, now, Msg::Command(cmd));
        }

        let mut source = FakeVolume::default();
        let mut target = FakeVolume::default();
        let mut copied_generation: u64 = 0; // target current through here
        let mut counter: u64 = 0;
        let mut target_counter: u64 = 0;
        let mut target_writes: u64 = 0;
        let mut acknowledged: Vec<u64> = Vec::new();
        let mut source_active = true;
        let mut target_active = false;
        let mut final_delta_done = false;
        let mut max_round_seen = 0;

        let mut finished = false;
        for _step in 0..20_000 {
            now += 1;
            if source_active {
                counter += 1;
                source.write(0, counter);
                source.write(1 + counter % 5, counter);
                acknowledged.push(counter);
            }
            if target_active {
                target_counter += 1;
                target.write(0, target_counter);
                acknowledged.push(target_counter);
                target_writes += 1;
                if target_writes >= 30 {
                    finished = true;
                    break;
                }
            }
            assert!(
                !(source_active && target_active),
                "seed {seed}: two writers at once"
            );

            // Periodic Tick: the planner re-emits its outstanding command,
            // which is how dropped commands/acks are recovered.
            if now.is_multiple_of(5) {
                for cmd in planner.handle(Stage1Event::Tick) {
                    send(&mut queue, &mut rng, now, Msg::Command(cmd));
                }
            }

            // Deliver due messages; delays reorder them relative to each
            // other, drops are handled by Tick above.
            let mut due: Vec<Msg> = Vec::new();
            let mut pending: Vec<(u64, Msg)> = Vec::new();
            for (at, msg) in queue.drain(..) {
                if at <= now {
                    due.push(msg);
                } else {
                    pending.push((at, msg));
                }
            }
            queue = pending;
            for msg in due {
                match msg {
                    Msg::Event(event) => {
                        for cmd in planner.handle(event) {
                            send(&mut queue, &mut rng, now, Msg::Command(cmd));
                        }
                    }
                    Msg::CopyDone {
                        round,
                        snapshot_generation,
                        extents,
                    } => {
                        // Executor dedupe/order contract: never apply a copy
                        // over a live target, and never let a stale snapshot
                        // overwrite a newer one.
                        if !target_active && snapshot_generation >= copied_generation {
                            for (id, value) in extents {
                                target.extents.insert(id, value);
                            }
                            copied_generation = snapshot_generation;
                        }
                        if round.is_none() {
                            final_delta_done = true;
                        }
                        let event = match round {
                            Some(round) => Stage1Event::DeltaCopied {
                                round,
                                dirty_extents: source.dirty_since(snapshot_generation).len() as u64,
                            },
                            None => Stage1Event::FinalDeltaCopied,
                        };
                        send(&mut queue, &mut rng, now, Msg::Event(event));
                    }
                    Msg::Command(cmd) => match cmd {
                        Stage1Command::CopyDelta { round } => {
                            max_round_seen = max_round_seen.max(round);
                            if final_delta_done || target_active {
                                // Delayed duplicate of an earlier step: ack
                                // without re-copying over newer data.
                                send(
                                    &mut queue,
                                    &mut rng,
                                    now,
                                    Msg::Event(Stage1Event::DeltaCopied {
                                        round,
                                        dirty_extents: 0,
                                    }),
                                );
                                continue;
                            }
                            let snapshot = source.generation;
                            let extents = source
                                .dirty_since(copied_generation)
                                .into_iter()
                                .filter_map(|id| source.extents.get(&id).map(|v| (id, *v)))
                                .collect();
                            let done_at = now + 1 + rng.next() % 3;
                            queue.push((
                                done_at,
                                Msg::CopyDone {
                                    round: Some(round),
                                    snapshot_generation: snapshot,
                                    extents,
                                },
                            ));
                        }
                        Stage1Command::FenceSource => {
                            source_active = false;
                            send(
                                &mut queue,
                                &mut rng,
                                now,
                                Msg::Event(Stage1Event::SourceFenced),
                            );
                        }
                        Stage1Command::CopyFinalDelta => {
                            if final_delta_done || target_active {
                                send(
                                    &mut queue,
                                    &mut rng,
                                    now,
                                    Msg::Event(Stage1Event::FinalDeltaCopied),
                                );
                                continue;
                            }
                            let snapshot = source.generation;
                            let extents = source
                                .dirty_since(copied_generation)
                                .into_iter()
                                .filter_map(|id| source.extents.get(&id).map(|v| (id, *v)))
                                .collect();
                            let done_at = now + 1 + rng.next() % 3;
                            queue.push((
                                done_at,
                                Msg::CopyDone {
                                    round: None,
                                    snapshot_generation: snapshot,
                                    extents,
                                },
                            ));
                        }
                        Stage1Command::VerifyTarget => {
                            // Verification compares the copied generation and
                            // the counter extent; a mismatch would be
                            // reported as TargetFailed by a real executor.
                            if target_active
                                || (copied_generation == source.generation
                                    && target.extents.get(&0) == source.extents.get(&0))
                            {
                                send(
                                    &mut queue,
                                    &mut rng,
                                    now,
                                    Msg::Event(Stage1Event::TargetVerified),
                                );
                            } else {
                                send(
                                    &mut queue,
                                    &mut rng,
                                    now,
                                    Msg::Event(Stage1Event::TargetFailed),
                                );
                            }
                        }
                        Stage1Command::StartTarget => {
                            if !target_active {
                                assert!(
                                    !source_active,
                                    "seed {seed}: target started while source active"
                                );
                                target_active = true;
                                target_counter = *target.extents.get(&0).unwrap_or(&0);
                            }
                            send(
                                &mut queue,
                                &mut rng,
                                now,
                                Msg::Event(Stage1Event::TargetStarted),
                            );
                        }
                        Stage1Command::StopSource => source_active = false,
                        Stage1Command::ResumeSource => {
                            assert!(!target_active, "seed {seed}: resume over target");
                            source_active = true;
                            send(
                                &mut queue,
                                &mut rng,
                                now,
                                Msg::Event(Stage1Event::SourceResumed),
                            );
                        }
                        Stage1Command::DiscardTargetCopy => {
                            if !target_active {
                                target = FakeVolume::default();
                                copied_generation = 0;
                                final_delta_done = false;
                            }
                        }
                    },
                }
            }
        }
        assert!(finished, "seed {seed}: migration did not complete");
        assert_eq!(planner.state(), Stage1State::Done, "seed {seed}");
        assert_eq!(planner.writer(), Writer::Target, "seed {seed}");
        assert!(!source_active, "seed {seed}");
        let expected: Vec<u64> = (1..=acknowledged.len() as u64).collect();
        assert_eq!(
            acknowledged, expected,
            "seed {seed}: write counter has gaps or duplicates"
        );
        max_round_seen
    }

    #[test]
    fn write_counter_move_has_no_gaps_under_drop_and_delay() {
        let mut max_round = 0;
        for seed in 1..=50 {
            max_round = max_round.max(simulate_stage1(seed));
        }
        // The workload really exercises multiple pre-copy rounds, not just
        // an immediate cutover.
        assert!(max_round >= 3, "max pre-copy round seen: {max_round}");
    }

    #[test]
    fn stage2_from_measurements_empty_yields_default() {
        assert_eq!(
            Stage2Config::from_measurements(&[]).drain_timeout_ms(),
            30_000
        );
        assert_eq!(
            Stage2Config::from_measurements(&[]),
            Stage2Config::default()
        );
    }

    #[test]
    fn stage2_from_measurements_single_sample_scales_by_five_quarters() {
        assert_eq!(
            Stage2Config::from_measurements(&[8_000]).drain_timeout_ms(),
            10_000
        );
    }

    #[test]
    fn stage2_from_measurements_uses_p95_not_mean_or_max() {
        // 20 samples, unsorted: eighteen 1_000s, one 16_000, one 100_000.
        // Nearest-rank p95 is the 19th value (16_000) -> 20_000. A
        // mean-based rule would give ceil(6_700 * 5/4) = 8_375 and a
        // max-based rule 125_000, so both mutants fail here.
        let mut lifetimes = vec![100_000, 16_000];
        lifetimes.extend([1_000; 18]);
        assert_eq!(
            Stage2Config::from_measurements(&lifetimes).drain_timeout_ms(),
            20_000
        );
        // 100 samples in descending order: p95 is 95_000 -> 118_750.
        // Mean (50_500) and max (100_000) rules give different results.
        let lifetimes: Vec<u64> = (1..=100).rev().map(|n| n * 1_000).collect();
        assert_eq!(
            Stage2Config::from_measurements(&lifetimes).drain_timeout_ms(),
            118_750
        );
    }

    #[test]
    fn stage2_from_measurements_rounds_up() {
        // 8_001 * 5/4 = 10_001.25, rounded up (not floored to 10_001).
        assert_eq!(
            Stage2Config::from_measurements(&[8_001]).drain_timeout_ms(),
            10_002
        );
    }

    #[test]
    fn stage2_from_measurements_clamps_both_ends() {
        // 100 * 5/4 = 125, below the 1_000 floor.
        assert_eq!(
            Stage2Config::from_measurements(&[100]).drain_timeout_ms(),
            1_000
        );
        // Exactly at the floor stays.
        assert_eq!(
            Stage2Config::from_measurements(&[800]).drain_timeout_ms(),
            1_000
        );
        // 1_000_000 * 5/4 = 1_250_000, above the 300_000 cap.
        assert_eq!(
            Stage2Config::from_measurements(&[1_000_000]).drain_timeout_ms(),
            300_000
        );
        // Exactly at the cap stays.
        assert_eq!(
            Stage2Config::from_measurements(&[240_000]).drain_timeout_ms(),
            300_000
        );
    }

    #[test]
    fn stage2_from_measurements_overflow_clamps_instead_of_wrapping() {
        assert_eq!(
            Stage2Config::from_measurements(&[u64::MAX]).drain_timeout_ms(),
            300_000
        );
    }

    #[test]
    fn stage2_from_measurements_does_not_mutate_input() {
        let lifetimes = vec![100_000, 1_000, 16_000, 500, 42_000];
        let before = lifetimes.clone();
        let _ = Stage2Config::from_measurements(&lifetimes);
        assert_eq!(lifetimes, before);
    }

    #[test]
    fn stage2_switches_only_after_ready_then_drains() {
        let (mut m, cmds) = Stage2Migration::start(Stage2Config::new(5_000));
        assert_eq!(cmds, vec![Stage2Command::StartTarget]);
        // Early switch/drain acks are ignored; source keeps serving.
        assert!(m.handle(Stage2Event::TargetsSwitched).is_empty());
        assert!(m.handle(Stage2Event::SourceDrained).is_empty());
        assert_eq!(m.state(), Stage2State::WaitingReady);
        assert_eq!(
            m.handle(Stage2Event::TargetReady),
            vec![Stage2Command::SwitchTargets]
        );
        assert_eq!(
            m.handle(Stage2Event::TargetsSwitched),
            vec![Stage2Command::DrainSource { timeout_ms: 5_000 }]
        );
        assert_eq!(
            m.handle(Stage2Event::SourceDrained),
            vec![Stage2Command::StopSource]
        );
        assert_eq!(
            m.state(),
            Stage2State::Done {
                forced_drain: false
            }
        );
        assert!(m.is_terminal());
    }

    #[test]
    fn stage2_drain_timeout_forces_stop() {
        let mut m = Stage2Migration::start(Stage2Config::default()).0;
        m.handle(Stage2Event::TargetReady);
        m.handle(Stage2Event::TargetsSwitched);
        assert_eq!(
            m.handle(Stage2Event::DrainTimeout),
            vec![Stage2Command::StopSource]
        );
        assert_eq!(m.state(), Stage2State::Done { forced_drain: true });
    }

    #[test]
    fn stage2_target_failure_before_switch_leaves_source_serving() {
        let mut m = Stage2Migration::start(Stage2Config::default()).0;
        assert_eq!(
            m.handle(Stage2Event::TargetFailed),
            vec![Stage2Command::StopTarget]
        );
        assert_eq!(
            m.state(),
            Stage2State::Aborted {
                reason: AbortReason::TargetFailed
            }
        );
    }

    #[test]
    fn stage2_tick_during_drain_reemits_drain_source() {
        let mut m = Stage2Migration::start(Stage2Config::new(5_000)).0;
        m.handle(Stage2Event::TargetReady);
        assert_eq!(
            m.handle(Stage2Event::TargetsSwitched),
            vec![Stage2Command::DrainSource { timeout_ms: 5_000 }]
        );
        // If that DrainSource delivery was lost, Tick must re-emit it (the
        // executor dedupes duplicates without resetting its timer);
        // otherwise no SourceDrained/DrainTimeout would ever arrive and the
        // planner would stall non-terminal with targets already switched.
        for _ in 0..3 {
            assert_eq!(
                m.handle(Stage2Event::Tick),
                vec![Stage2Command::DrainSource { timeout_ms: 5_000 }]
            );
            assert_eq!(m.state(), Stage2State::DrainingSource);
        }
        // The drain still completes normally after retransmissions.
        assert_eq!(
            m.handle(Stage2Event::SourceDrained),
            vec![Stage2Command::StopSource]
        );
        assert!(m.handle(Stage2Event::Tick).is_empty());
    }

    #[test]
    fn stage2_target_failure_during_drain_restores_source_targets() {
        let mut m = Stage2Migration::start(Stage2Config::default()).0;
        m.handle(Stage2Event::TargetReady);
        m.handle(Stage2Event::TargetsSwitched);
        // Source process is still up (not yet stopped), so targets move back.
        // RestoreSourceTargets cancels the in-progress drain (executor
        // contract): the source accepts new connections again and its drain
        // timer is cancelled.
        assert_eq!(
            m.handle(Stage2Event::TargetFailed),
            vec![Stage2Command::RestoreSourceTargets]
        );
        assert!(m.is_terminal());
        // A stale drain outcome from before the restore must never stop the
        // now-serving source.
        assert!(m.handle(Stage2Event::DrainTimeout).is_empty());
        assert!(m.handle(Stage2Event::SourceDrained).is_empty());
        assert!(m.handle(Stage2Event::Tick).is_empty());
        assert_eq!(
            m.state(),
            Stage2State::Aborted {
                reason: AbortReason::TargetFailed
            }
        );
    }

    #[test]
    fn stage2_source_failure_before_ready_skips_drain() {
        let mut m = Stage2Migration::start(Stage2Config::default()).0;
        assert!(m.handle(Stage2Event::SourceFailed).is_empty());
        assert_eq!(m.state(), Stage2State::WaitingReady);
        m.handle(Stage2Event::TargetReady);
        // No drain of a dead source: switch completes the move.
        assert_eq!(
            m.handle(Stage2Event::TargetsSwitched),
            vec![Stage2Command::StopSource]
        );
        assert_eq!(
            m.state(),
            Stage2State::Done {
                forced_drain: false
            }
        );
    }

    #[test]
    fn stage2_abort_after_switch_is_too_late() {
        let mut m = Stage2Migration::start(Stage2Config::default()).0;
        assert_eq!(
            m.handle(Stage2Event::AbortRequested),
            vec![Stage2Command::StopTarget]
        );
        let mut m = Stage2Migration::start(Stage2Config::default()).0;
        m.handle(Stage2Event::TargetReady);
        assert!(m.handle(Stage2Event::AbortRequested).is_empty());
        assert_eq!(m.state(), Stage2State::SwitchingTargets);
    }
}
