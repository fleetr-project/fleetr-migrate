//! Sans-IO adapter feeding stage-2 drain observations into a
//! [`MeasurementTracker`].
//!
//! The stage-2 executor shell observes Service/Ingress connections
//! while the source drains after the target switch. It reports each
//! connection as `connection_opened(id, now_ms)` /
//! `connection_closed(id, now_ms)` in caller-supplied logical
//! milliseconds; this adapter pairs the two, records the lifetime
//! through [`MeasurementTracker::record_connection`], and exposes the
//! derived [`Stage2Config`] for the next migration, so the drain
//! budget is tuned from measured connection lifetimes instead of
//! always falling back to the fixed 30 s default. It reads no clock
//! and does no I/O; observing real connections stays in the shell.
//!
//! Malformed observations never panic and never become a sample:
//! a duplicate open for a live id keeps the original open time, a
//! close for an unknown id is ignored, and a close earlier than its
//! open drops the entry without recording. Each case is counted so
//! the shell can surface a buggy observer instead of silently tuning
//! from garbage. Tracked open connections are capped
//! ([`DrainTracker::MAX_OPEN_CONNECTIONS`] by default); opens beyond
//! the cap are refused deterministically and counted, never evicting
//! a connection that is already being tracked.
//!
//! Connections still open when the drain ends (timeout or forced
//! drain) are not recorded as lifetimes: their true lifetime is
//! unknown, and recording the drain-end time as their close would
//! bias the percentile towards the budget that already proved too
//! short. [`DrainTracker::end_drain`] counts and clears them so the
//! shell can surface forced-drain numbers separately.
//!
//! Hypothesis (RULES.md #7): the default open-connection cap is an
//! unmeasured choice. Verify against a real drain's connection count
//! and the dropped-open counter: if legitimate drains drop opens,
//! raise the cap; if tracked state is ever a memory concern at the
//! cap, lower it.

use std::collections::BTreeMap;

use crate::measurement::MeasurementTracker;
use crate::migration::Stage2Config;

/// Outcome of [`DrainTracker::connection_opened`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectionOpened {
    /// The connection is now tracked; its close will be recorded.
    Tracked,
    /// A connection with this id is already tracked. The original
    /// open time is kept and the duplicate is counted.
    DuplicateIgnored,
    /// The open-connection cap is full. The connection is not
    /// tracked (its later close counts as unknown) and the refusal
    /// is counted.
    DroppedAtCap,
}

/// Outcome of [`DrainTracker::connection_closed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectionClosed {
    /// The lifetime was recorded into the measurement tracker.
    Recorded {
        /// `closed_ms - opened_ms`, exactly as recorded.
        lifetime_ms: u64,
    },
    /// No tracked connection has this id (never opened, already
    /// closed, dropped at the cap, or cleared by
    /// [`DrainTracker::end_drain`]). Nothing is recorded.
    UnknownIgnored,
    /// The close time is earlier than the open time, so the pair
    /// cannot carry a lifetime. The entry is dropped (the id is
    /// reusable) and nothing is recorded.
    OutOfOrderIgnored,
}

/// Pairs stage-2 drain connection open/close observations and feeds
/// their lifetimes into an owned [`MeasurementTracker`].
///
/// Connection ids are chosen by the caller and must be unique among
/// live connections; an id may be reused once its connection has
/// closed (or been cleared by [`DrainTracker::end_drain`]). One
/// tracker can serve successive drains: recorded lifetimes and the
/// anomaly counters accumulate, which is what lets the derived
/// [`Stage2Config`] improve across migrations. Use one tracker per
/// Pod, matching [`MeasurementTracker`]'s guidance, so lifetimes from
/// an unrelated workload do not tune the next migration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrainTracker {
    tracker: MeasurementTracker,
    /// Live connection id -> open time (logical ms). A `BTreeMap`
    /// keeps iteration deterministic; only membership matters here.
    open: BTreeMap<u64, u64>,
    max_open_connections: usize,
    recorded_connections: u64,
    duplicate_opens: u64,
    unknown_closes: u64,
    out_of_order_closes: u64,
    dropped_opens: u64,
    still_open_at_drain_end: u64,
}

impl Default for DrainTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl DrainTracker {
    /// Default cap on simultaneously tracked open connections. The
    /// tracker keeps one `(id, opened_ms)` pair per connection, so
    /// the cap bounds that state at a few thousand entries: far
    /// above the [`MeasurementTracker::MAX_CONNECTION_SAMPLES`]
    /// lifetimes retained for the percentile, so a drain that stays
    /// under the cap can always fill the sample window, while a
    /// runaway observer still cannot grow memory without bound.
    pub const MAX_OPEN_CONNECTIONS: usize = 4096;

    /// A tracker with a fresh [`MeasurementTracker`] and the default
    /// open-connection cap.
    pub fn new() -> Self {
        Self::with_tracker(MeasurementTracker::new())
    }

    /// A tracker feeding an existing [`MeasurementTracker`] (for
    /// example one restored from a snapshot at shell startup), with
    /// the default open-connection cap.
    pub fn with_tracker(tracker: MeasurementTracker) -> Self {
        Self::with_tracker_and_cap(tracker, Self::MAX_OPEN_CONNECTIONS)
    }

    /// A tracker with a fresh [`MeasurementTracker`] and a custom
    /// open-connection cap. A cap of zero tracks nothing: every open
    /// is refused and counted.
    pub fn with_cap(max_open_connections: usize) -> Self {
        Self::with_tracker_and_cap(MeasurementTracker::new(), max_open_connections)
    }

    fn with_tracker_and_cap(tracker: MeasurementTracker, max_open_connections: usize) -> Self {
        Self {
            tracker,
            open: BTreeMap::new(),
            max_open_connections,
            recorded_connections: 0,
            duplicate_opens: 0,
            unknown_closes: 0,
            out_of_order_closes: 0,
            dropped_opens: 0,
            still_open_at_drain_end: 0,
        }
    }

    /// Report a connection opening at logical time `now_ms`.
    ///
    /// A duplicate open for a live id keeps the original open time:
    /// the first observation is the connection's real start, and
    /// restarting the clock on a re-report would understate the
    /// lifetime. Opens beyond the cap are refused rather than
    /// evicting an already-tracked connection, so every tracked
    /// connection's lifetime stays exact.
    pub fn connection_opened(&mut self, id: u64, now_ms: u64) -> ConnectionOpened {
        if self.open.contains_key(&id) {
            self.duplicate_opens = self.duplicate_opens.saturating_add(1);
            return ConnectionOpened::DuplicateIgnored;
        }
        if self.open.len() >= self.max_open_connections {
            self.dropped_opens = self.dropped_opens.saturating_add(1);
            return ConnectionOpened::DroppedAtCap;
        }
        self.open.insert(id, now_ms);
        ConnectionOpened::Tracked
    }

    /// Report a connection closing at logical time `now_ms`,
    /// recording its lifetime into the measurement tracker.
    ///
    /// A zero lifetime (open and close in the same logical tick) is
    /// recorded, matching [`MeasurementTracker::record_connection`].
    /// An out-of-order close drops the entry without recording: the
    /// connection is gone either way, and keeping the entry would
    /// pair a later close for a reused id with this stale open.
    pub fn connection_closed(&mut self, id: u64, now_ms: u64) -> ConnectionClosed {
        let Some(opened_ms) = self.open.remove(&id) else {
            self.unknown_closes = self.unknown_closes.saturating_add(1);
            return ConnectionClosed::UnknownIgnored;
        };
        if now_ms < opened_ms {
            self.out_of_order_closes = self.out_of_order_closes.saturating_add(1);
            return ConnectionClosed::OutOfOrderIgnored;
        }
        // record_connection only refuses closed < opened, excluded
        // above, so this always records.
        let recorded = self.tracker.record_connection(opened_ms, now_ms);
        debug_assert!(recorded);
        self.recorded_connections = self.recorded_connections.saturating_add(1);
        ConnectionClosed::Recorded {
            lifetime_ms: now_ms - opened_ms,
        }
    }

    /// End the current drain: count the connections still open, clear
    /// them without recording lifetimes (see the module docs), and
    /// return how many there were. A later close for a cleared id
    /// counts as unknown. Recorded lifetimes and counters are kept,
    /// so the next drain continues from them.
    pub fn end_drain(&mut self) -> u64 {
        let still_open = self.open.len() as u64;
        self.open.clear();
        self.still_open_at_drain_end = self.still_open_at_drain_end.saturating_add(still_open);
        still_open
    }

    /// Stage-2 config for the next migration, derived from the
    /// recorded lifetimes: exactly [`Stage2Config::default`] until
    /// enough samples accumulate, per
    /// [`MeasurementTracker::stage2_config`].
    pub fn stage2_config(&self) -> Stage2Config {
        self.tracker.stage2_config()
    }

    /// The underlying measurement tracker, for example to snapshot
    /// it for persistence across a shell restart.
    pub fn measurement_tracker(&self) -> &MeasurementTracker {
        &self.tracker
    }

    /// Consume the adapter and return the measurement tracker with
    /// every lifetime recorded so far.
    pub fn into_measurement_tracker(self) -> MeasurementTracker {
        self.tracker
    }

    /// Connections currently tracked as open.
    pub fn open_connections(&self) -> usize {
        self.open.len()
    }

    /// Whether a connection with this id is currently tracked.
    pub fn is_open(&self, id: u64) -> bool {
        self.open.contains_key(&id)
    }

    /// The open-connection cap this tracker was built with.
    pub fn max_open_connections(&self) -> usize {
        self.max_open_connections
    }

    /// Lifetimes recorded into the measurement tracker so far.
    pub fn recorded_connections(&self) -> u64 {
        self.recorded_connections
    }

    /// Duplicate opens ignored so far (original open time kept).
    pub fn duplicate_opens(&self) -> u64 {
        self.duplicate_opens
    }

    /// Closes for unknown ids ignored so far.
    pub fn unknown_closes(&self) -> u64 {
        self.unknown_closes
    }

    /// Closes earlier than their open, dropped without recording.
    pub fn out_of_order_closes(&self) -> u64 {
        self.out_of_order_closes
    }

    /// Opens refused because the cap was full.
    pub fn dropped_opens(&self) -> u64 {
        self.dropped_opens
    }

    /// Connections still open across every [`DrainTracker::end_drain`]
    /// so far: the forced-drain total, never recorded as lifetimes.
    pub fn still_open_at_drain_end(&self) -> u64 {
        self.still_open_at_drain_end
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifetimes_are_recorded_exactly() {
        let mut drain = DrainTracker::new();
        // Interleaved connections: each lifetime is its own
        // close - open, not a neighbour's. A wrong-duration
        // implementation (e.g. recording the close time itself, or
        // pairing closes in open order) fails these exact values.
        assert_eq!(drain.connection_opened(1, 1_000), ConnectionOpened::Tracked);
        assert_eq!(drain.connection_opened(2, 2_000), ConnectionOpened::Tracked);
        assert_eq!(drain.connection_opened(3, 2_500), ConnectionOpened::Tracked);
        assert_eq!(drain.open_connections(), 3);
        assert_eq!(
            drain.connection_closed(2, 5_500),
            ConnectionClosed::Recorded { lifetime_ms: 3_500 }
        );
        assert_eq!(
            drain.connection_closed(1, 3_500),
            ConnectionClosed::Recorded { lifetime_ms: 2_500 }
        );
        // Open and close in the same tick is a real zero lifetime.
        assert_eq!(
            drain.connection_closed(3, 2_500),
            ConnectionClosed::Recorded { lifetime_ms: 0 }
        );
        assert_eq!(
            drain.measurement_tracker().connection_lifetimes_ms(),
            &[3_500, 2_500, 0]
        );
        assert_eq!(drain.recorded_connections(), 3);
        assert_eq!(drain.open_connections(), 0);
        assert!(!drain.is_open(1));

        // An id is reusable after its connection closes, and the new
        // lifetime is measured from the new open.
        assert_eq!(
            drain.connection_opened(1, 10_000),
            ConnectionOpened::Tracked
        );
        assert_eq!(
            drain.connection_closed(1, 10_400),
            ConnectionClosed::Recorded { lifetime_ms: 400 }
        );
        assert_eq!(
            drain.measurement_tracker().connection_lifetimes_ms(),
            &[3_500, 2_500, 0, 400]
        );
    }

    #[test]
    fn unknown_duplicate_and_out_of_order_are_counted_not_recorded() {
        let mut drain = DrainTracker::new();
        // Close for a never-opened id.
        assert_eq!(
            drain.connection_closed(9, 1_000),
            ConnectionClosed::UnknownIgnored
        );
        assert_eq!(drain.unknown_closes(), 1);

        // Duplicate open keeps the original open time: the lifetime
        // is measured from the first report, not the re-report.
        assert_eq!(drain.connection_opened(1, 1_000), ConnectionOpened::Tracked);
        assert_eq!(
            drain.connection_opened(1, 4_000),
            ConnectionOpened::DuplicateIgnored
        );
        assert_eq!(drain.duplicate_opens(), 1);
        assert_eq!(
            drain.connection_closed(1, 6_000),
            ConnectionClosed::Recorded { lifetime_ms: 5_000 }
        );
        // A second close for the same id is unknown, not a re-record.
        assert_eq!(
            drain.connection_closed(1, 7_000),
            ConnectionClosed::UnknownIgnored
        );
        assert_eq!(drain.unknown_closes(), 2);

        // Close earlier than its open: dropped, counted, no sample,
        // and the id is immediately reusable.
        assert_eq!(drain.connection_opened(2, 5_000), ConnectionOpened::Tracked);
        assert_eq!(
            drain.connection_closed(2, 4_999),
            ConnectionClosed::OutOfOrderIgnored
        );
        assert_eq!(drain.out_of_order_closes(), 1);
        assert!(!drain.is_open(2));
        assert_eq!(drain.connection_opened(2, 6_000), ConnectionOpened::Tracked);
        assert_eq!(
            drain.connection_closed(2, 6_250),
            ConnectionClosed::Recorded { lifetime_ms: 250 }
        );

        // Only the two well-formed pairs became samples.
        assert_eq!(
            drain.measurement_tracker().connection_lifetimes_ms(),
            &[5_000, 250]
        );
        assert_eq!(drain.recorded_connections(), 2);
    }

    #[test]
    fn cap_refuses_new_opens_without_evicting_tracked_ones() {
        let mut drain = DrainTracker::with_cap(2);
        assert_eq!(drain.max_open_connections(), 2);
        assert_eq!(drain.connection_opened(1, 0), ConnectionOpened::Tracked);
        assert_eq!(drain.connection_opened(2, 100), ConnectionOpened::Tracked);
        // Beyond the cap: refused and counted, tracked pair untouched.
        assert_eq!(
            drain.connection_opened(3, 200),
            ConnectionOpened::DroppedAtCap
        );
        assert_eq!(drain.dropped_opens(), 1);
        assert_eq!(drain.open_connections(), 2);
        assert!(!drain.is_open(3));
        // A duplicate of a tracked id is still a duplicate, not a
        // cap drop, even while the cap is full.
        assert_eq!(
            drain.connection_opened(1, 300),
            ConnectionOpened::DuplicateIgnored
        );
        assert_eq!(drain.dropped_opens(), 1);

        // The dropped connection's close is unknown; the tracked
        // ones still record exact lifetimes (no eviction happened).
        assert_eq!(
            drain.connection_closed(3, 1_000),
            ConnectionClosed::UnknownIgnored
        );
        assert_eq!(
            drain.connection_closed(1, 2_000),
            ConnectionClosed::Recorded { lifetime_ms: 2_000 }
        );
        // A slot freed, so a new open is tracked again.
        assert_eq!(drain.connection_opened(3, 2_000), ConnectionOpened::Tracked);
        assert_eq!(
            drain.connection_closed(2, 2_100),
            ConnectionClosed::Recorded { lifetime_ms: 2_000 }
        );
        assert_eq!(
            drain.connection_closed(3, 2_300),
            ConnectionClosed::Recorded { lifetime_ms: 300 }
        );
        assert_eq!(
            drain.measurement_tracker().connection_lifetimes_ms(),
            &[2_000, 2_000, 300]
        );

        // A zero cap tracks nothing and counts every refusal.
        let mut none = DrainTracker::with_cap(0);
        assert_eq!(none.connection_opened(1, 0), ConnectionOpened::DroppedAtCap);
        assert_eq!(none.dropped_opens(), 1);
        assert_eq!(none.open_connections(), 0);
    }

    #[test]
    fn still_open_at_drain_end_are_counted_not_recorded() {
        let mut drain = DrainTracker::new();
        assert_eq!(drain.connection_opened(1, 0), ConnectionOpened::Tracked);
        assert_eq!(drain.connection_opened(2, 0), ConnectionOpened::Tracked);
        assert_eq!(drain.connection_opened(3, 0), ConnectionOpened::Tracked);
        assert_eq!(
            drain.connection_closed(1, 1_500),
            ConnectionClosed::Recorded { lifetime_ms: 1_500 }
        );
        // Forced drain with two connections still open: counted and
        // cleared, but their unknown lifetimes are not samples.
        assert_eq!(drain.end_drain(), 2);
        assert_eq!(drain.still_open_at_drain_end(), 2);
        assert_eq!(drain.open_connections(), 0);
        assert_eq!(
            drain.measurement_tracker().connection_lifetimes_ms(),
            &[1_500]
        );
        // A late close for a cleared id is unknown, not a lifetime
        // measured across the forced drain.
        assert_eq!(
            drain.connection_closed(2, 99_000),
            ConnectionClosed::UnknownIgnored
        );
        assert_eq!(
            drain.measurement_tracker().connection_lifetimes_ms(),
            &[1_500]
        );

        // The next drain accumulates on the same tracker: the
        // forced-drain total grows, recorded samples are kept.
        assert_eq!(
            drain.connection_opened(4, 100_000),
            ConnectionOpened::Tracked
        );
        assert_eq!(drain.end_drain(), 1);
        assert_eq!(drain.still_open_at_drain_end(), 3);
        assert_eq!(drain.end_drain(), 0);
        assert_eq!(drain.still_open_at_drain_end(), 3);
        assert_eq!(drain.recorded_connections(), 1);
    }

    #[test]
    fn enough_samples_flip_stage2_config_off_the_default() {
        let mut drain = DrainTracker::new();
        // Four 20 s lifetimes are below MIN_CONNECTION_SAMPLES: the
        // derived config is still exactly the fixed 30 s default.
        for id in 0..4 {
            assert_eq!(
                drain.connection_opened(id, 1_000),
                ConnectionOpened::Tracked
            );
            assert_eq!(
                drain.connection_closed(id, 21_000),
                ConnectionClosed::Recorded {
                    lifetime_ms: 20_000
                }
            );
        }
        assert_eq!(drain.stage2_config(), Stage2Config::default());
        assert_eq!(drain.stage2_config().drain_timeout_ms(), 30_000);

        // The fifth sample makes the derivation live: p95 of 20 s
        // lifetimes scales to a 25 s drain budget.
        assert_eq!(drain.connection_opened(4, 1_000), ConnectionOpened::Tracked);
        assert_eq!(
            drain.connection_closed(4, 21_000),
            ConnectionClosed::Recorded {
                lifetime_ms: 20_000
            }
        );
        assert_ne!(drain.stage2_config(), Stage2Config::default());
        assert_eq!(drain.stage2_config().drain_timeout_ms(), 25_000);
        assert_eq!(
            drain.stage2_config(),
            drain.measurement_tracker().stage2_config()
        );
    }

    #[test]
    fn existing_tracker_samples_are_kept_and_returned() {
        // A shell restoring a persisted tracker keeps its samples:
        // four recorded lifetimes plus one through the adapter cross
        // the minimum together.
        let mut tracker = MeasurementTracker::new();
        for _ in 0..4 {
            assert!(tracker.record_connection(0, 20_000));
        }
        let mut drain = DrainTracker::with_tracker(tracker);
        assert_eq!(drain.stage2_config(), Stage2Config::default());
        assert_eq!(drain.connection_opened(1, 0), ConnectionOpened::Tracked);
        assert_eq!(
            drain.connection_closed(1, 20_000),
            ConnectionClosed::Recorded {
                lifetime_ms: 20_000
            }
        );
        assert_eq!(drain.stage2_config().drain_timeout_ms(), 25_000);

        let tracker = drain.into_measurement_tracker();
        assert_eq!(tracker.connection_lifetimes_ms(), &[20_000; 5]);
        assert_eq!(tracker.stage2_config().drain_timeout_ms(), 25_000);
    }
}
