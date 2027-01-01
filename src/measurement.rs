//! Sans-IO measurement tracker feeding [`Stage1Config::from_measurements`]
//! and [`Stage2Config::from_measurements`].
//!
//! Executors report what they already observe while copying: each pre-copy
//! round's copied and re-dirtied extent counts, the extent size, and the
//! round's start/finish in caller-supplied logical milliseconds. Whoever
//! drains Service/Ingress connections at cutover reports each connection's
//! open/close logical times. The tracker reads no clock and does no I/O;
//! it aggregates the samples and derives the measurement inputs the config
//! constructors consume, so the next migration is tuned from the previous
//! one's behaviour instead of the fixed defaults.
//!
//! Fallback is explicit and total: with too few samples (fewer than
//! [`MeasurementTracker::MIN_COPY_ROUNDS`] copy rounds, or fewer than
//! [`MeasurementTracker::MIN_CONNECTION_SAMPLES`] connection lifetimes),
//! or with samples that carry no usable signal (no copied bytes, a zero
//! target downtime budget), the derived config is exactly
//! `Stage1Config::default()` / `Stage2Config::default()`. A caller can
//! therefore always ask the tracker for a config; it never has to decide
//! whether the samples are "enough" itself.
//!
//! Hypothesis (RULES.md #7): the minimum sample counts, the connection
//! sample cap, and the downtime-budget raise below are unmeasured choices.
//! Verify against a real executor's round and drain logs: if derived
//! configs swing between migrations on the same workload, raise the
//! minimums; if migrations still abort `NonConverging` at the raised
//! budget, the multiplier is too small.

use crate::migration::{Stage1Config, Stage1Measurements, Stage2Config};

/// One pre-copy round as observed by the copy executor.
///
/// `copied_extents` is what the round copied; `dirty_extents` is what the
/// still-running source re-dirtied during the round (the executor's
/// `dirty_since` count at the round's snapshot, i.e. what a next round
/// would still have to copy). Dirty bytes are derived as
/// `dirty_extents * extent_size_bytes`. Times are caller-supplied logical
/// milliseconds; only their difference is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyRoundSample {
    pub copied_extents: u64,
    pub dirty_extents: u64,
    pub extent_size_bytes: u64,
    pub started_ms: u64,
    pub finished_ms: u64,
}

/// Aggregates executor observations into stage-1/stage-2 configs.
///
/// Copy rounds are kept only as running totals, so memory is O(1) in the
/// number of rounds. Connection lifetimes are kept individually (the
/// stage-2 derivation needs a percentile) up to
/// [`MeasurementTracker::MAX_CONNECTION_SAMPLES`], oldest dropped first.
/// Samples never expire on their own: use one tracker per Pod (or call
/// [`MeasurementTracker::reset`]) so stale behaviour from an unrelated
/// workload does not tune the next migration.
#[derive(Debug, Clone, Default)]
pub struct MeasurementTracker {
    copy_rounds: u64,
    total_copied_bytes: u128,
    total_dirty_bytes: u128,
    total_dirty_extents: u128,
    total_round_duration_ms: u128,
    first_copied_extents: Option<u64>,
    max_copied_extents: u64,
    last_extent_size_bytes: u64,
    connection_lifetimes_ms: Vec<u64>,
}

impl MeasurementTracker {
    /// Copy rounds required before stage-1 tuning is derived from
    /// measurements; below this, [`MeasurementTracker::stage1_config`]
    /// returns the fixed default. One round's rates are dominated by
    /// start-up effects, so a single sample is not trusted.
    pub const MIN_COPY_ROUNDS: u64 = 2;

    /// Connection lifetimes required before the drain budget is derived;
    /// below this, [`MeasurementTracker::stage2_config`] returns the
    /// fixed default. A 95th percentile of a handful of samples is just
    /// the maximum, so a few samples are not trusted either.
    pub const MIN_CONNECTION_SAMPLES: usize = 5;

    /// Connection lifetimes retained; older ones are dropped so a
    /// long-lived tracker cannot grow without bound.
    pub const MAX_CONNECTION_SAMPLES: usize = 1024;

    /// Cap on the downtime-budget raise in
    /// [`MeasurementTracker::stage1_measurements`], as a multiple of the
    /// caller's target budget.
    pub const MAX_DOWNTIME_BUDGET_MULTIPLIER: u64 = 4;

    pub fn new() -> Self {
        Self::default()
    }

    /// Drop every sample, returning to the no-samples fallback.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Record one pre-copy round. Returns `false` and records nothing
    /// for a sample that cannot carry signal: a non-positive duration
    /// (`finished_ms <= started_ms`) or a zero extent size.
    pub fn record_copy_round(&mut self, sample: CopyRoundSample) -> bool {
        if sample.finished_ms <= sample.started_ms || sample.extent_size_bytes == 0 {
            return false;
        }
        // Saturating totals: each product fits in u128, but a running
        // total of extreme caller-supplied samples does not. Saturating
        // keeps the derived rates at their caps instead of panicking
        // (debug) or wrapping to garbage (release), matching the
        // overflow-proof `from_measurements` constructors this feeds.
        self.copy_rounds = self.copy_rounds.saturating_add(1);
        self.total_copied_bytes = self
            .total_copied_bytes
            .saturating_add(sample.copied_extents as u128 * sample.extent_size_bytes as u128);
        self.total_dirty_bytes = self
            .total_dirty_bytes
            .saturating_add(sample.dirty_extents as u128 * sample.extent_size_bytes as u128);
        self.total_dirty_extents = self
            .total_dirty_extents
            .saturating_add(sample.dirty_extents as u128);
        self.total_round_duration_ms = self
            .total_round_duration_ms
            .saturating_add((sample.finished_ms - sample.started_ms) as u128);
        if self.first_copied_extents.is_none() {
            self.first_copied_extents = Some(sample.copied_extents);
        }
        self.max_copied_extents = self.max_copied_extents.max(sample.copied_extents);
        self.last_extent_size_bytes = sample.extent_size_bytes;
        true
    }

    /// Record one Service/Ingress connection observed at cutover, by its
    /// open and close logical times. Returns `false` and records nothing
    /// when `closed_ms < opened_ms`. A zero lifetime is accepted: a
    /// connection that opened and closed inside one logical tick is a
    /// real, very short-lived sample.
    pub fn record_connection(&mut self, opened_ms: u64, closed_ms: u64) -> bool {
        if closed_ms < opened_ms {
            return false;
        }
        self.connection_lifetimes_ms.push(closed_ms - opened_ms);
        if self.connection_lifetimes_ms.len() > Self::MAX_CONNECTION_SAMPLES {
            let excess = self.connection_lifetimes_ms.len() - Self::MAX_CONNECTION_SAMPLES;
            self.connection_lifetimes_ms.drain(..excess);
        }
        true
    }

    pub fn copy_rounds(&self) -> u64 {
        self.copy_rounds
    }

    pub fn connection_lifetimes_ms(&self) -> &[u64] {
        &self.connection_lifetimes_ms
    }

    /// Measured copy bandwidth: total copied bytes over total round
    /// duration. `None` until [`MeasurementTracker::MIN_COPY_ROUNDS`]
    /// rounds are recorded; `Some(0)` when rounds copied nothing (or so
    /// little that the rate floors to zero).
    pub fn copy_bandwidth_bytes_per_sec(&self) -> Option<u64> {
        self.rate_bytes_per_sec(self.total_copied_bytes)
    }

    /// Measured dirty rate: total re-dirtied bytes over total round
    /// duration. Same availability rule as
    /// [`MeasurementTracker::copy_bandwidth_bytes_per_sec`].
    pub fn dirty_bytes_per_sec(&self) -> Option<u64> {
        self.rate_bytes_per_sec(self.total_dirty_bytes)
    }

    fn rate_bytes_per_sec(&self, total_bytes: u128) -> Option<u64> {
        if self.copy_rounds < Self::MIN_COPY_ROUNDS || self.total_round_duration_ms == 0 {
            return None;
        }
        let rate = total_bytes.saturating_mul(1_000) / self.total_round_duration_ms;
        Some(u64::try_from(rate).unwrap_or(u64::MAX))
    }

    /// Derive the [`Stage1Measurements`] for the next migration, or
    /// `None` when the samples are insufficient (see module docs), in
    /// which case [`MeasurementTracker::stage1_config`] falls back to
    /// the fixed default.
    ///
    /// - `initial_dirty_extents`: the first recorded round's copied
    ///   count (what a first round had to copy last time), or the
    ///   largest round's count when the first round copied nothing.
    /// - `dirty_bytes_per_sec` / `copy_bandwidth_bytes_per_sec`: the
    ///   measured rates above.
    /// - `extent_size_bytes`: the most recent round's extent size, so a
    ///   volume geometry change is picked up.
    /// - `downtime_budget_ms`: the caller's target, with one bounded
    ///   raise. If the mean re-dirtied extents per round exceed the
    ///   cutover threshold the target budget buys, pre-copy can never
    ///   shrink the dirty set to that threshold and the migration would
    ///   abort `NonConverging`; the budget is then raised just enough
    ///   for the threshold to cover one round's mean re-dirtying,
    ///   capped at [`MeasurementTracker::MAX_DOWNTIME_BUDGET_MULTIPLIER`]
    ///   times the target. A caller with a hard downtime cap can read
    ///   the derived budget here and clamp it before calling
    ///   [`Stage1Config::from_measurements`] itself.
    pub fn stage1_measurements(
        &self,
        target_downtime_budget_ms: u64,
    ) -> Option<Stage1Measurements> {
        if target_downtime_budget_ms == 0 {
            return None;
        }
        let bandwidth = self.copy_bandwidth_bytes_per_sec()?;
        if bandwidth == 0 || self.last_extent_size_bytes == 0 {
            return None;
        }
        let initial_dirty_extents = match self.first_copied_extents {
            Some(first) if first > 0 => first,
            _ => self.max_copied_extents,
        };
        if initial_dirty_extents == 0 {
            return None;
        }

        let extent = self.last_extent_size_bytes as u128;
        let base_threshold = bandwidth as u128 * target_downtime_budget_ms as u128 / 1_000 / extent;
        // Mean re-dirtied extents per round, rounded up: the steady-state
        // dirty set a round leaves behind.
        let mean_dirty_extents = self.total_dirty_extents.div_ceil(self.copy_rounds as u128);
        let downtime_budget_ms = if mean_dirty_extents > base_threshold {
            // Smallest budget whose threshold covers the mean re-dirtying.
            // The +1 ms guards the flooring in from_measurements, so the
            // derived threshold really reaches mean_dirty_extents.
            let needed_ms = (mean_dirty_extents
                .saturating_mul(extent)
                .saturating_mul(1_000)
                / bandwidth as u128)
                .saturating_add(1);
            let cap_ms =
                target_downtime_budget_ms as u128 * Self::MAX_DOWNTIME_BUDGET_MULTIPLIER as u128;
            u64::try_from(needed_ms.min(cap_ms)).unwrap_or(u64::MAX)
        } else {
            target_downtime_budget_ms
        };

        Some(Stage1Measurements {
            initial_dirty_extents,
            dirty_bytes_per_sec: self.dirty_bytes_per_sec().unwrap_or(0),
            extent_size_bytes: self.last_extent_size_bytes,
            copy_bandwidth_bytes_per_sec: bandwidth,
            downtime_budget_ms,
        })
    }

    /// Stage-1 config for the next migration: derived from measurements
    /// when samples suffice, exactly [`Stage1Config::default`] otherwise.
    pub fn stage1_config(&self, target_downtime_budget_ms: u64) -> Stage1Config {
        match self.stage1_measurements(target_downtime_budget_ms) {
            Some(measurements) => Stage1Config::from_measurements(measurements),
            None => Stage1Config::default(),
        }
    }

    /// Stage-2 config for the next migration: derived from the recorded
    /// connection lifetimes when samples suffice, exactly
    /// [`Stage2Config::default`] otherwise.
    pub fn stage2_config(&self) -> Stage2Config {
        if self.connection_lifetimes_ms.len() < Self::MIN_CONNECTION_SAMPLES {
            return Stage2Config::default();
        }
        Stage2Config::from_measurements(&self.connection_lifetimes_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::migration::{Stage1Command, Stage1Event, Stage1Migration};

    fn round(copied: u64, dirty: u64, extent: u64, started: u64, finished: u64) -> CopyRoundSample {
        CopyRoundSample {
            copied_extents: copied,
            dirty_extents: dirty,
            extent_size_bytes: extent,
            started_ms: started,
            finished_ms: finished,
        }
    }

    /// Three identical rounds: 100 extents of 4096 bytes copied per
    /// second (bandwidth 409_600 B/s), `dirty` extents re-dirtied each.
    fn tracker_with_dirty(dirty: u64) -> MeasurementTracker {
        let mut tracker = MeasurementTracker::new();
        for i in 0..3 {
            assert!(tracker.record_copy_round(round(100, dirty, 4096, i * 1_000, (i + 1) * 1_000)));
        }
        tracker
    }

    #[test]
    fn no_samples_reproduce_the_defaults_exactly() {
        let tracker = MeasurementTracker::new();
        assert_eq!(tracker.stage1_measurements(100), None);
        assert_eq!(tracker.stage1_config(100), Stage1Config::default());
        assert_eq!(tracker.stage2_config(), Stage2Config::default());
        assert_eq!(tracker.copy_bandwidth_bytes_per_sec(), None);
        assert_eq!(tracker.dirty_bytes_per_sec(), None);
    }

    #[test]
    fn insufficient_samples_fall_back_to_the_defaults() {
        // One copy round is below MIN_COPY_ROUNDS, however clean it looks.
        let mut tracker = MeasurementTracker::new();
        assert!(tracker.record_copy_round(round(100, 1, 4096, 0, 1_000)));
        assert_eq!(tracker.stage1_config(100), Stage1Config::default());
        assert_eq!(tracker.copy_bandwidth_bytes_per_sec(), None);

        // Four connection lifetimes are below MIN_CONNECTION_SAMPLES;
        // the fifth makes the derivation live.
        for _ in 0..4 {
            assert!(tracker.record_connection(0, 20_000));
        }
        assert_eq!(tracker.stage2_config(), Stage2Config::default());
        assert!(tracker.record_connection(0, 20_000));
        assert_ne!(tracker.stage2_config(), Stage2Config::default());

        // Rounds that copied nothing carry no bandwidth signal.
        let mut idle = MeasurementTracker::new();
        assert!(idle.record_copy_round(round(0, 5, 4096, 0, 1_000)));
        assert!(idle.record_copy_round(round(0, 5, 4096, 1_000, 2_000)));
        assert_eq!(idle.copy_bandwidth_bytes_per_sec(), Some(0));
        assert_eq!(idle.stage1_config(100), Stage1Config::default());

        // A zero target budget is not a measurement; fall back too.
        assert_eq!(
            tracker_with_dirty(1).stage1_config(0),
            Stage1Config::default()
        );
    }

    #[test]
    fn fast_dirtying_yields_a_larger_cutover_threshold_than_slow() {
        // Same copied volume, extent size, round time and 100 ms target
        // budget; only the re-dirtying differs. The budget buys a
        // threshold of floor(409_600 * 0.1 / 4096) = 10 extents.
        let slow = tracker_with_dirty(1).stage1_config(100);
        assert_eq!(slow.cutover_threshold_extents(), 10);
        assert_eq!(slow.max_rounds(), 1);

        // 30 extents re-dirtied per round can never shrink to a
        // threshold of 10, so the budget is raised to cover one round's
        // mean re-dirtying: threshold 30, within the 4x cap (300 ms of
        // the 400 ms cap), and the derived config cuts over in one round
        // instead of aborting NonConverging.
        let fast_tracker = tracker_with_dirty(30);
        let measurements = fast_tracker.stage1_measurements(100).unwrap();
        assert_eq!(measurements.downtime_budget_ms, 301);
        let fast = fast_tracker.stage1_config(100);
        assert_eq!(fast.cutover_threshold_extents(), 30);
        assert!(fast.cutover_threshold_extents() > slow.cutover_threshold_extents());
        assert!(fast.max_rounds() <= slow.max_rounds());

        // The derived config drives the planner: a round leaving exactly
        // the threshold dirty fences for cutover.
        let (mut planner, _) = Stage1Migration::start(fast);
        assert_eq!(
            planner.handle(Stage1Event::DeltaCopied {
                round: 1,
                dirty_extents: 30
            }),
            vec![Stage1Command::FenceSource]
        );
    }

    #[test]
    fn downtime_budget_raise_is_capped() {
        // 1_000 extents re-dirtied per round would need a ~10 s budget
        // to cover; the raise stops at 4x the 100 ms target, giving a
        // threshold of floor(409_600 * 0.4 / 4096) = 40 extents. The
        // migration may still abort NonConverging, explicitly, rather
        // than silently exceeding the cap.
        let tracker = tracker_with_dirty(1_000);
        let measurements = tracker.stage1_measurements(100).unwrap();
        assert_eq!(measurements.downtime_budget_ms, 400);
        assert_eq!(tracker.stage1_config(100).cutover_threshold_extents(), 40);
    }

    #[test]
    fn long_lived_connections_yield_a_larger_drain_budget_than_short() {
        let mut short = MeasurementTracker::new();
        let mut long = MeasurementTracker::new();
        for _ in 0..5 {
            assert!(short.record_connection(1_000, 1_100));
            assert!(long.record_connection(1_000, 21_000));
        }
        // p95 of 100 ms lifetimes scales to 125 ms, floored at 1 s;
        // p95 of 20 s lifetimes scales to a 25 s drain budget.
        assert_eq!(short.stage2_config().drain_timeout_ms(), 1_000);
        assert_eq!(long.stage2_config().drain_timeout_ms(), 25_000);
        assert!(long.stage2_config().drain_timeout_ms() > short.stage2_config().drain_timeout_ms());
    }

    #[test]
    fn derived_measurements_are_exact() {
        // Extent size changes between rounds: bytes are weighted per
        // round, the latest extent size is reported, and the initial
        // dirty set is the first round's copied count.
        let mut tracker = MeasurementTracker::new();
        assert!(tracker.record_copy_round(round(10, 2, 1_000, 0, 1_000)));
        assert!(tracker.record_copy_round(round(10, 4, 2_000, 1_000, 2_000)));
        // Copied 30_000 bytes in 2 s; re-dirtied 10_000 bytes in 2 s.
        assert_eq!(tracker.copy_bandwidth_bytes_per_sec(), Some(15_000));
        assert_eq!(tracker.dirty_bytes_per_sec(), Some(5_000));
        assert_eq!(
            tracker.stage1_measurements(1_000),
            Some(Stage1Measurements {
                initial_dirty_extents: 10,
                dirty_bytes_per_sec: 5_000,
                extent_size_bytes: 2_000,
                copy_bandwidth_bytes_per_sec: 15_000,
                // Mean re-dirtying is 3 extents, under the base
                // threshold floor(15_000 / 2_000) = 7: no raise.
                downtime_budget_ms: 1_000,
            })
        );
    }

    #[test]
    fn invalid_samples_are_rejected_and_do_not_count() {
        let mut tracker = MeasurementTracker::new();
        assert!(!tracker.record_copy_round(round(100, 1, 4096, 1_000, 1_000)));
        assert!(!tracker.record_copy_round(round(100, 1, 4096, 2_000, 1_000)));
        assert!(!tracker.record_copy_round(round(100, 1, 0, 0, 1_000)));
        assert!(!tracker.record_connection(2_000, 1_000));
        assert_eq!(tracker.copy_rounds(), 0);
        assert!(tracker.connection_lifetimes_ms().is_empty());
        assert_eq!(tracker.stage1_config(100), Stage1Config::default());
        assert_eq!(tracker.stage2_config(), Stage2Config::default());

        // A zero-lifetime connection is a real sample, not an error.
        assert!(tracker.record_connection(5_000, 5_000));
        assert_eq!(tracker.connection_lifetimes_ms(), &[0]);

        tracker.reset();
        assert!(tracker.connection_lifetimes_ms().is_empty());
        assert_eq!(tracker.stage2_config(), Stage2Config::default());
    }

    #[test]
    fn extreme_samples_saturate_instead_of_overflowing() {
        // Two rounds whose byte products each nearly fill u128: plain
        // `+=` on the running totals panics here in debug builds and
        // wraps in release. The totals must saturate, and the derived
        // configs must stay inside their documented caps.
        let mut tracker = MeasurementTracker::new();
        for i in 0..2 {
            assert!(tracker.record_copy_round(round(u64::MAX, u64::MAX, u64::MAX, i, i + 1)));
        }
        for _ in 0..5 {
            assert!(tracker.record_connection(0, u64::MAX));
        }
        assert_eq!(tracker.copy_bandwidth_bytes_per_sec(), Some(u64::MAX));
        assert_eq!(tracker.dirty_bytes_per_sec(), Some(u64::MAX));
        let measurements = tracker.stage1_measurements(100).unwrap();
        assert_eq!(
            measurements.downtime_budget_ms,
            100 * MeasurementTracker::MAX_DOWNTIME_BUDGET_MULTIPLIER
        );
        // Deriving the configs themselves must not panic either.
        let _ = tracker.stage1_config(100);
        assert_eq!(
            tracker.stage2_config().drain_timeout_ms(),
            Stage2Config::MAX_DERIVED_DRAIN_TIMEOUT_MS
        );
    }

    #[test]
    fn low_bandwidth_huge_dirty_saturates_needed_budget() {
        // Bandwidth derives to 1 byte/s while the mean re-dirtying times
        // the latest extent size saturates u128: the guard millisecond
        // after the division must saturate too, not overflow (panic in
        // debug, wrap to a 0 ms budget in release). The derived budget
        // must land on the 4x cap.
        let mut tracker = MeasurementTracker::new();
        assert!(tracker.record_copy_round(round(1 << 55, u64::MAX, 1, 0, u64::MAX - 1)));
        assert!(tracker.record_copy_round(round(0, u64::MAX, u64::MAX, 0, 1)));
        assert_eq!(tracker.copy_bandwidth_bytes_per_sec(), Some(1));
        let measurements = tracker.stage1_measurements(100).unwrap();
        assert_eq!(
            measurements.downtime_budget_ms,
            100 * MeasurementTracker::MAX_DOWNTIME_BUDGET_MULTIPLIER
        );
    }

    #[test]
    fn connection_samples_are_bounded_oldest_first() {
        let mut tracker = MeasurementTracker::new();
        for lifetime in 0..=MeasurementTracker::MAX_CONNECTION_SAMPLES as u64 {
            assert!(tracker.record_connection(0, lifetime));
        }
        let lifetimes = tracker.connection_lifetimes_ms();
        assert_eq!(lifetimes.len(), MeasurementTracker::MAX_CONNECTION_SAMPLES);
        // The oldest sample (lifetime 0) was dropped, the newest kept.
        assert_eq!(lifetimes[0], 1);
        assert_eq!(
            *lifetimes.last().unwrap(),
            MeasurementTracker::MAX_CONNECTION_SAMPLES as u64
        );
    }
}
