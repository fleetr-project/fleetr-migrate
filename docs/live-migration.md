# Live migration stages 1 and 2

Design for `fleetr-migrate` (Phase 2, ROADMAP "Live migration stages 1 and
2"), plus the first implemented slice: the sans-IO planners in
`src/migration.rs`. Stage 3 (process checkpoint/restore) is Phase 3, needs
human approval, and is out of scope here.

- **Stage 1** moves a volume-backed Pod with minimal downtime: pre-copy the
  volume in iterative delta rounds while the source keeps writing, fence the
  source, copy the final delta, verify, start on the target, stop the old.
  The app restarts; no acknowledged write is lost (the write-counter
  verification bar from PLAN.md / GOAL.md).
- **Stage 2** moves a stateless Pod with no downtime: start the replacement,
  wait for readiness, switch Service/Ingress targets, drain the source, stop
  it.

## Who drives what

The controller owns one planner (`Stage1Migration` / `Stage2Migration`) per
migration. A planner is a pure transition function: executors on the source
and target nodes report events, the planner returns commands, the controller
dispatches them. The planner does no I/O and reads no clock; timers (Tick,
drain timeout) are the caller's.

Executor contract (the safety argument depends on it):

1. Commands for one Pod execute serially and are idempotent. The planner
   re-emits its outstanding command on `Tick`, so a lost acknowledgement
   never stalls a migration; the executor dedupes by step, acknowledging a
   delayed duplicate of an earlier step without re-executing it (re-copying
   the final delta over a live target would corrupt it).
2. Copies are applied in snapshot-generation order: a stale copy landing
   after a newer one must not overwrite newer target extents.
3. `SourceFenced` means the source writer is *provably* stopped: the source
   agent acknowledged stopping it, or its Node lease expired and
   self-fencing (fleetr-agent's lease renewer) guarantees it stopped before
   expiry. A timeout alone never justifies this event.
4. `TargetFailed` means the target process is confirmed not running, so
   resuming/restoring the source cannot create a second writer.
5. Acknowledgements may be duplicated, delayed, or arrive after the planner
   moved on; the planner ignores stale ones (pre-copy acks are round-tagged).
6. Stage-2 drain: a duplicate `DrainSource` (re-emitted on `Tick` when the
   first delivery was lost) is deduped by step and must not restart the
   drain or reset its timer; the timeout runs from the first delivery that
   landed. `RestoreSourceTargets` cancels any in-progress drain: the source
   resumes accepting new connections and its drain timer is cancelled. The
   executor never stops the source on drain-timer expiry by itself; expiry
   is only reported as `DrainTimeout` and the planner decides whether
   `StopSource` follows, so a stale timer cannot stop a restored source.

## Stage 1 state machine

| State | Writer | On event -> next state (commands) |
| --- | --- | --- |
| `PreCopying { round }` | source | `DeltaCopied { round, dirty <= threshold }` -> `FencingSource` (`FenceSource`); `dirty > threshold` and rounds remain -> `PreCopying { round+1 }` (`CopyDelta`); dirty above threshold on the last round -> `Aborted(NonConverging)` (`DiscardTargetCopy`); `AbortRequested` / `TargetFailed` -> `Aborted` (`DiscardTargetCopy`); `SourceFailed` -> `Aborted(SourceFailed)`, no discard (see failures) |
| `FencingSource` | unknown | `SourceFenced` -> `CopyingFinalDelta` (`CopyFinalDelta`); `AbortRequested` / `TargetFailed` -> `RollingBack` (`ResumeSource`); `SourceFailed` -> `Aborted(SourceFailed)`, writer unknown |
| `CopyingFinalDelta` | none | `FinalDeltaCopied` -> `VerifyingTarget` (`VerifyTarget`); `AbortRequested` / `TargetFailed` -> `RollingBack` (`ResumeSource`); `SourceFailed` -> `Aborted(SourceFailed)`, writer none |
| `VerifyingTarget` | none | `TargetVerified` -> `StartingTarget` (`StartTarget`); `AbortRequested` / `TargetFailed` -> `RollingBack` (`ResumeSource`); `SourceFailed` is ignored (final delta already acknowledged) |
| `StartingTarget` | none | `TargetStarted` -> `Done` (`StopSource`), writer target; `TargetFailed` -> `RollingBack` (`ResumeSource`); `AbortRequested` is too late and ignored |
| `RollingBack { reason }` | unknown | `SourceResumed` -> `Aborted(reason)` (`DiscardTargetCopy`), writer source; `SourceFailed` -> `Aborted(SourceFailed)`, writer none |
| `Done` / `Aborted` | target / per reason | terminal; all events ignored |

`Tick` in any non-terminal state re-emits the outstanding command.

### Pre-copy and convergence

Each round copies the extents dirtied since the previous round's snapshot
(fleetr-volume's generation-based `dirty_since`), while the source keeps
writing. The ack reports how many extents were dirtied *during* the round.
Pre-copy converges when that number shrinks to the cutover threshold: the
dirty set is being copied faster than writes re-dirty it, so the final delta
(and thus downtime) is bounded by roughly the threshold. Two bounds keep
this honest:

- `max_rounds` caps the rounds. If the dirty set is still above threshold
  after the last round, the migration ends in the explicit decision state
  `Aborted(NonConverging)` with the source still writing — never an
  unbounded loop. Retrying later, raising the threshold (more downtime), or
  throttling the writer is a caller/policy decision.
- The threshold is in extents, so downtime scales with extent size; picking
  defaults needs measured dirty rates (hypothesis: 8 rounds / 16 extents is
  a reasonable starting point; verify against a real executor's round times
  and dirty rates before exposing it as user-facing tuning).

### Cutover ordering (no write-counter gaps)

`StartTarget` is emitted only after, in order: fence proven
(`SourceFenced`), final delta acknowledged (`FinalDeltaCopied`), and target
copy verified against the fenced generation (`TargetVerified`). Early or
out-of-order acks are ignored, so no message reordering can skip a step.
Because the final delta is copied after the writer stopped, it contains
every acknowledged write; because the target starts only after that delta
and verification, the target's first write follows the source's last with no
gap and no duplicate. The simulator test
(`write_counter_move_has_no_gaps_under_drop_and_delay`, 50 seeds, 25%
command/ack drop, delays that reorder) asserts exactly this contiguity, plus
never two active writers.

### Failure semantics

Never two writers, never start from an incomplete copy, never discard the
only remaining copy of acknowledged writes:

- **Target fails before fencing**: abort, discard the copy, source keeps
  writing. No downtime.
- **Target fails after fencing began** (including during start, where
  `TargetFailed` guarantees it is not running): roll back by resuming the
  source writer, then discard the stale copy. Downtime is the fence-to-resume
  window; no write is lost because the target never wrote.
- **Source fails during pre-copy**: the target copy is incomplete (dirty
  extents remain), so it must not start. Abort with writer none and *keep*
  the copy: it holds acknowledged writes the dead source may not. Recovery
  (restart from the copy accepting the dirty-window loss, or wait for the
  source/volume replicas) is a controller/operator decision.
- **Source fails while the fence is unproven**: it may still be writing
  behind a partition. Abort, writer unknown, target never starts. Only
  lease expiry (self-fencing proof) or the source returning resolves who may
  write; that resolution is outside this planner.
- **Source fails during the final copy**: the final delta may be incomplete
  and the source cannot resume. Abort, writer none, copy retained.
- **Source fails after the final delta**: harmless; verification and start
  proceed from the acknowledged copy.
- **Partition during pre-copy**: indistinguishable from delay; rounds stall,
  `Tick` retransmits, and `max_rounds` only counts acknowledged rounds, so
  a partition cannot force a premature cutover. A partition after fencing is
  the unproven-fence case above: the target waits for proof, not a timeout.

### Leases and self-fencing

Fencing is where migration meets the Node lease. The fence command stops the
writer on the source agent; if that agent is partitioned, the controller can
still prove the writer stopped once the Node lease expires, because the
agent self-fences before expiry (fleetr-agent lease renewer). The planner
accepts either proof as `SourceFenced` and distinguishes neither — but it
never accepts elapsed time alone. Symmetrically, `ResumeSource` after a
rollback must be serialized against any in-flight fence for the same Pod on
the source agent, and a resumed source must hold a valid lease again before
writing. Epoch/term tagging of writer ownership (so a partitioned old writer
is rejected by the volume layer even if it wakes up) is a child issue below;
until it exists, lease expiry plus agent self-fencing is the fencing proof
(hypothesis: sufficient while volume writes only happen through the agent;
verify when the volume write path is wired).

## Stage 2 state machine

Both Pods may run at once (stateless), so there is no single-writer rule; the
ordering rule is switch only after ready, stop the source only after switch
plus drain.

| State | On event -> next state (commands) |
| --- | --- |
| `WaitingReady` | `TargetReady` -> `SwitchingTargets` (`SwitchTargets`); `AbortRequested` / `TargetFailed` -> `Aborted` (`StopTarget`), source untouched; `SourceFailed` records that there is no fallback and keeps waiting |
| `SwitchingTargets` | `TargetsSwitched` -> `DrainingSource` (`DrainSource { timeout_ms }`), or straight to `Done` (`StopSource`) if the source already failed; `TargetFailed` -> `Aborted` (`RestoreSourceTargets` if the source is up); `AbortRequested` is too late (the switch is one atomic API update) |
| `DrainingSource` | `SourceDrained` -> `Done { forced_drain: false }` (`StopSource`); `DrainTimeout` -> `Done { forced_drain: true }` (`StopSource`); `SourceFailed` -> `Done` (`StopSource`); `TargetFailed` -> `Aborted` (`RestoreSourceTargets`) while the source process is still up |
| `Done` / `Aborted` | terminal; all events ignored |

The executor owns the drain timer and reports `DrainTimeout`; `Tick`
re-emits the outstanding command in every non-terminal state, including
`DrainSource` during drain, so a lost `DrainSource` delivery cannot stall
the move with targets already switched — duplicates are deduped by step
without resetting the timer (executor contract item 6). If the target fails
during drain, `RestoreSourceTargets` moves targets back and cancels the
drain: the source accepts new connections again, its timer is cancelled,
and a stale `DrainTimeout` afterwards is ignored by the planner and must
never stop the restored source. Readiness is the same probe signal the
controller already uses for `dependsOn` (child issue wires it). Drain means:
no new connections to the source, existing ones finish or are cut at the
timeout — `forced_drain` records which happened so callers can measure it.

## What is implemented vs. not

Implemented here: both planners, their invariants, and deterministic tests
(unit transitions, failure paths, and the drop/delay write-counter
simulator), plus the stage-1 copy executor adapter (`src/executor.rs`,
child issue 1): it turns `CopyDelta`/`CopyFinalDelta` into extent copies
driven by fleetr-volume's `dirty_since`, dedupes by step, refuses stale
snapshots and diverged targets, and reports `DeltaCopied` /
`FinalDeltaCopied` with the copied generation. It is not wired into the
integration binary. Not implemented: the rest of any executor (fencing a
real Pod, switching real targets), controller driving, or API/ctl surface.
Those are the remaining child issues below, sequenced for the runner;
cross-repo children are listed for the planner to file in their repos.

## Child issues

1. **fleetr-migrate: consume fleetr-volume dirty tracking** — an executor
   adapter that turns `CopyDelta`/`CopyFinalDelta` into extent copies using
   `dirty_since(generation)`, applies copies in snapshot-generation order,
   dedupes by step, and reports round/dirty counts. Depends on: this issue.
2. **fleetr-agent: migration executor commands** — fence/resume a Pod writer
   (serialized per Pod, lease-aware), start/stop target, drain with timeout;
   report the events above with the narrow meanings defined here. Depends
   on: child 1 (command shapes).
3. **fleetr-ctrl: drive migrations from the controller** — own planners per
   migration, persist migration state so a controller restart resumes rather
   than restarts a cutover, Tick scheduling, non-convergence policy
   (retry/backoff/threshold). Depends on: children 1-2.
4. **fleetr (integration): ctl surface** — `ctl migrate <pod> --to <node>`,
   status/abort, wiring planner+executor+controller in the binary. Depends
   on: child 3.
5. **fleetr-migrate: writer epoch fencing** — tag volume writes with a
   writer epoch bumped at fence time so a partitioned old writer is rejected
   by the volume layer, not only by agent self-fencing. Depends on: child 1.
6. **fleetr (integration): stage-2 target switching** — Service/Ingress
   target switch/restore as one atomic API update, readiness wiring, drain
   accounting (`forced_drain` metrics). Depends on: Service/Ingress existing
   (fleetr-runtime networking epic) and child 3.
7. **fleetr (integration): write-counter E2E** — a Pod incrementing a counter
   on a volume, stage-1 move under load, assert no counter gaps end to end;
   plus a stage-2 move asserting no failed requests. Depends on: child 4
   (stage 1) and child 6 (stage 2).
8. **fleetr-sim / fleetr-migrate: failure-injection coverage** — extend the
   deterministic simulator with node failure and partition injection at
   every state (the failure table above as executable scenarios). Depends
   on: this issue.

## Checkpoint/restore orchestration (fleetr-migrate#3)

`src/orchestration.rs` composes the stages into one checkpoint/restore
move, as a sans-IO state machine (`MigrationOrchestration`) in the same
executor contract as the planners above:

1. **Precheck** (before any command): source and target must share arch
   and page size, and the target must offer every CPU feature the source
   may have used. A mismatch is rejected with a named error
   (`PrecheckError`) and the source is untouched. Cross-arch migration
   is out of scope.
2. **Volume pre-copy** while the source keeps serving.
3. **Checkpoint** the source (CRIU, fleetr-runtime#40). The source stops
   serving here: downtime is bounded by checkpoint + transfer + restore
   + readiness + endpoint switch, and pre-copy keeps the transfer part
   small. This is the documented downtime bound; unlike stage 2 there
   is no zero-downtime claim for a checkpointed process.
4. **Transfer** the checkpoint image, **restore** on the target, wait
   for **readiness**.
5. **Switch endpoints** — only after the target is Ready — then **tear
   down** the source. The endpoint-switch acknowledgement is cutover,
   the point of no return.

Rollback: any stage failure or abort before cutover returns service to
the source. Before checkpointing that is just discarding the target
copy; after checkpointing but before restore, the source resumes
directly; once restore has started, the target is stopped and confirmed
not running before the source resumes, so there are never two writers.
After cutover there is no rollback: a teardown failure retries teardown.
A source failure before the checkpoint reaches the target aborts and
retains the target copy for recovery; after transfer it only removes
the rollback option, and a later target failure then aborts with the
checkpoint retained and no resume sent to the dead source.

Wiring status: fleetr#149 has landed, so the integration repo now
dev-depends on this crate and its E2E
(`tests/live_migration.rs` in fleetr) drives this orchestration state
machine through a real same-arch CRIU checkpoint/restore on CI
(`.github/workflows/live-migration-e2e.yml` runs it as root with
`FLEETR_REQUIRE_CRIU=1`, so a skip is a failure). That proves the
command ordering end to end — pre-copy, checkpoint, transfer, restore,
readiness, endpoint switch only after readiness, teardown only after
cutover — with the workload's counter sequence consecutive across the
move; downtime (checkpoint to endpoint switch) is measured and printed
by the test on each run, with only a 60 s sanity ceiling asserted, so
no numeric downtime bound is claimed yet.

What that E2E does not prove, and what is still not wired:

- **Cross-host transfer.** Both Nodes are simulated as separate
  directories on one CI host: the checkpoint image is copied file by
  file locally and verified byte-identical, and the workload's open
  state file keeps its original path across the restore, so the volume
  pre-copy is asserted as a snapshot, not as the restored process's
  write target. No checkpoint image has crossed a network between two
  real Nodes.
- **Operator-facing agent/ctl wiring.** This crate is a
  dev-dependency of the integration repo only; its `Cargo.toml` states
  the shipped binary does not link it until agent/ctl wiring lands,
  and there is no `ctl` migration command and no agent executor
  driving these commands against real Nodes.
- **Measured config derivation fed by a real executor.** The crate now
  has the measurement half: `MeasurementTracker` (src/measurement.rs)
  records per-round copied/re-dirtied extent counts, extent sizes and
  round durations, plus Service/Ingress connection lifetimes at cutover,
  all in caller-supplied logical time, and derives
  `Stage1Config`/`Stage2Config` through the existing
  `from_measurements` constructors, falling back to the fixed defaults
  exactly when samples are insufficient. The crate-side adapters exist
  for both stages (the stage-1 executor's timed entry points and
  `DrainTracker` in src/drain.rs for stage-2 connection lifetimes).
  What is still missing is the shell wiring: no agent/ctl executor
  drives them from a running migration yet, so shipped callers still
  use the fixed defaults (the two `shortcut:` comments in
  `src/migration.rs` now record that gap).

Hypothesis: the command/event shapes above are sufficient for the
agent/ctl wiring; verify by driving a real checkpoint/restore between
two Nodes through that wiring — including cross-host image transfer —
and recording where the shapes had to change and what downtime was
measured.
