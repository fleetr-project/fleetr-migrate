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
//! The drain state itself (open connections and anomaly counters)
//! snapshots to plain data ([`DrainTracker::snapshot`]) and to
//! versioned, checksummed bytes ([`DrainTracker::snapshot_state`]),
//! mirroring the measurement snapshot, so a drain interrupted by a
//! shell restart resumes instead of restarting empty: a close for
//! a connection opened before the restart still records its
//! lifetime instead of counting as unknown. The measurement
//! tracker is persisted separately through its own snapshot; the
//! shell restores it first ([`DrainTracker::with_tracker`]) and
//! then restores the drain state onto it.
//!
//! Hypothesis (RULES.md #7): the default open-connection cap is an
//! unmeasured choice. Verify against a real drain's connection count
//! and the dropped-open counter: if legitimate drains drop opens,
//! raise the cap; if tracked state is ever a memory concern at the
//! cap, lower it.

use std::collections::BTreeMap;
use std::fmt;

use crate::measurement::{crc32, MeasurementTracker};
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

/// Plain-data snapshot of a [`DrainTracker`]'s own state: the open
/// connections and every anomaly counter. The measurement tracker
/// and the open-connection cap are not part of it: measurements
/// persist through their own snapshot, and the cap is construction
/// configuration that a restore must respect, not state a snapshot
/// may raise. A shell can persist this struct directly, or the
/// versioned bytes from [`DrainSnapshot::encode`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DrainSnapshot {
    /// Live connections as `(id, opened_ms)` pairs. Snapshots taken
    /// from a tracker are sorted by id; a hand-built snapshot may
    /// list them in any order, but ids must be unique.
    pub open_connections: Vec<(u64, u64)>,
    /// Lifetimes recorded into the measurement tracker so far.
    pub recorded_connections: u64,
    /// Duplicate opens ignored so far.
    pub duplicate_opens: u64,
    /// Closes for unknown ids ignored so far.
    pub unknown_closes: u64,
    /// Closes earlier than their open, dropped without recording.
    pub out_of_order_closes: u64,
    /// Opens refused because the cap was full.
    pub dropped_opens: u64,
    /// Connections still open across every drain end so far.
    pub still_open_at_drain_end: u64,
}

impl DrainSnapshot {
    /// Serialize to the versioned snapshot format, so a shell can
    /// persist the drain state across a restart. Deterministic for
    /// a given snapshot value; pairs are written in the order they
    /// are listed, so a snapshot taken from a tracker (sorted by
    /// id) re-encodes byte-identically after a decode/restore
    /// round trip.
    ///
    /// Format v1 (all integers big-endian): magic `FLDR`, version
    /// byte, flags byte (reserved, zero), the six counters (u64
    /// each, in field order), open-connection count (u32, at most
    /// [`MAX_DRAIN_SNAPSHOT_OPEN_CONNECTIONS`]), each connection as
    /// id (u64) and opened_ms (u64), then a CRC-32 of every
    /// preceding byte (u32). Encoding does not validate: a
    /// hand-built snapshot with duplicate ids or more than
    /// [`MAX_DRAIN_SNAPSHOT_OPEN_CONNECTIONS`] open connections
    /// encodes fine but is rejected by [`Self::decode`], exactly as
    /// [`DrainTracker::restore_snapshot`] rejects it.
    pub fn encode(&self) -> Vec<u8> {
        let mut out =
            Vec::with_capacity(DRAIN_SNAPSHOT_HEADER_LEN + self.open_connections.len() * 16 + 4);
        out.extend_from_slice(DRAIN_SNAPSHOT_MAGIC);
        out.push(DRAIN_SNAPSHOT_VERSION);
        out.push(0); // flags: reserved, zero in v1
        for counter in [
            self.recorded_connections,
            self.duplicate_opens,
            self.unknown_closes,
            self.out_of_order_closes,
            self.dropped_opens,
            self.still_open_at_drain_end,
        ] {
            out.extend_from_slice(&counter.to_be_bytes());
        }
        out.extend_from_slice(&(self.open_connections.len() as u32).to_be_bytes());
        for (id, opened_ms) in &self.open_connections {
            out.extend_from_slice(&id.to_be_bytes());
            out.extend_from_slice(&opened_ms.to_be_bytes());
        }
        let crc = crc32(&out);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    /// Parse bytes written by [`Self::encode`]. Fully validated
    /// (hard byte cap, magic, version, flags, declared-count cap,
    /// exact length, CRC-32, unique ids) before any state is
    /// handed back, so corrupt, truncated or oversized input is a
    /// typed [`DrainSnapshotError`] — never a panic and never a
    /// guessed or partial snapshot. The declared count is checked
    /// against [`MAX_DRAIN_SNAPSHOT_OPEN_CONNECTIONS`] before it is
    /// trusted for allocation.
    pub fn decode(bytes: &[u8]) -> Result<Self, DrainSnapshotError> {
        if bytes.len() > MAX_DRAIN_SNAPSHOT_BYTES {
            return Err(DrainSnapshotError::TooLarge { len: bytes.len() });
        }
        if bytes.len() < DRAIN_SNAPSHOT_HEADER_LEN + 4 {
            // Too short for a header plus checksum; if it does not
            // even start with the magic it is not a snapshot at all.
            return Err(if bytes.starts_with(DRAIN_SNAPSHOT_MAGIC) {
                DrainSnapshotError::Truncated
            } else {
                DrainSnapshotError::BadMagic
            });
        }
        if &bytes[..4] != DRAIN_SNAPSHOT_MAGIC {
            return Err(DrainSnapshotError::BadMagic);
        }
        let version = bytes[4];
        if version != DRAIN_SNAPSHOT_VERSION {
            return Err(DrainSnapshotError::UnsupportedVersion(version));
        }
        let flags = bytes[5];
        if flags != 0 {
            return Err(DrainSnapshotError::InvalidFlags(flags));
        }
        let count_offset = DRAIN_SNAPSHOT_HEADER_LEN - 4;
        let count = u32::from_be_bytes(
            bytes[count_offset..DRAIN_SNAPSHOT_HEADER_LEN]
                .try_into()
                .expect("4 bytes"),
        ) as usize;
        if count > MAX_DRAIN_SNAPSHOT_OPEN_CONNECTIONS {
            return Err(DrainSnapshotError::TooManyOpenConnections {
                count,
                cap: MAX_DRAIN_SNAPSHOT_OPEN_CONNECTIONS,
            });
        }
        let expected_len = DRAIN_SNAPSHOT_HEADER_LEN + count * 16 + 4;
        if bytes.len() < expected_len {
            return Err(DrainSnapshotError::Truncated);
        }
        if bytes.len() > expected_len {
            return Err(DrainSnapshotError::TrailingBytes);
        }
        let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
        if crc32(body) != u32::from_be_bytes(crc_bytes.try_into().expect("4 bytes")) {
            return Err(DrainSnapshotError::BadChecksum);
        }

        fn take_u64(body: &[u8], cursor: &mut usize) -> u64 {
            let value = u64::from_be_bytes(body[*cursor..*cursor + 8].try_into().expect("8 bytes"));
            *cursor += 8;
            value
        }
        let mut cursor = 6usize;
        let recorded_connections = take_u64(body, &mut cursor);
        let duplicate_opens = take_u64(body, &mut cursor);
        let unknown_closes = take_u64(body, &mut cursor);
        let out_of_order_closes = take_u64(body, &mut cursor);
        let dropped_opens = take_u64(body, &mut cursor);
        let still_open_at_drain_end = take_u64(body, &mut cursor);
        cursor += 4; // open-connection count, already validated above
        let mut open_connections = Vec::with_capacity(count);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..count {
            let id = take_u64(body, &mut cursor);
            let opened_ms = take_u64(body, &mut cursor);
            if !seen.insert(id) {
                return Err(DrainSnapshotError::DuplicateConnectionId(id));
            }
            open_connections.push((id, opened_ms));
        }
        Ok(Self {
            open_connections,
            recorded_connections,
            duplicate_opens,
            unknown_closes,
            out_of_order_closes,
            dropped_opens,
            still_open_at_drain_end,
        })
    }
}

/// Largest open-connection count a drain snapshot may declare:
/// 16x the default cap, so a shell that raised
/// [`DrainTracker::with_cap`] moderately can still snapshot, while
/// decode allocation stays bounded at about 1 MiB. A tracker built
/// with a cap above this bound can track more connections than a
/// snapshot can carry; restoring such a snapshot is rejected
/// rather than silently truncated.
pub const MAX_DRAIN_SNAPSHOT_OPEN_CONNECTIONS: usize = 65_536;

/// Hard bound on the byte length of a drain snapshot accepted by
/// [`DrainSnapshot::decode`]: exactly the largest snapshot format
/// v1 can validly write (header, the
/// [`MAX_DRAIN_SNAPSHOT_OPEN_CONNECTIONS`] connection pairs,
/// checksum), so anything longer is corrupt or hostile and is
/// rejected before it is parsed.
pub const MAX_DRAIN_SNAPSHOT_BYTES: usize =
    DRAIN_SNAPSHOT_HEADER_LEN + MAX_DRAIN_SNAPSHOT_OPEN_CONNECTIONS * 16 + 4;

/// Magic header of a drain snapshot: "FLDR" (fleetr drain).
const DRAIN_SNAPSHOT_MAGIC: &[u8; 4] = b"FLDR";
/// The only snapshot format version this build writes and reads.
const DRAIN_SNAPSHOT_VERSION: u8 = 1;
/// Header length: magic (4) + version (1) + flags (1) + six u64
/// counters (48) + open-connection count (4), all big-endian.
const DRAIN_SNAPSHOT_HEADER_LEN: usize = 58;

/// Why a drain snapshot was rejected by [`DrainSnapshot::decode`]
/// or [`DrainTracker::restore_snapshot`]. On any of these, the
/// target tracker's state is unchanged: restore never partially
/// applies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DrainSnapshotError {
    /// Input longer than [`MAX_DRAIN_SNAPSHOT_BYTES`].
    TooLarge {
        /// Byte length of the rejected input.
        len: usize,
    },
    /// Input does not start with the snapshot magic header.
    BadMagic,
    /// Snapshot format version this build does not understand.
    UnsupportedVersion(u8),
    /// Input ends before the header, a declared connection pair,
    /// or the checksum is complete.
    Truncated,
    /// Extra bytes after the checksum.
    TrailingBytes,
    /// Reserved flag bits are set.
    InvalidFlags(u8),
    /// Declared or listed open-connection count exceeds the cap it
    /// was checked against: the codec bound on decode, or the
    /// target tracker's own cap on restore.
    TooManyOpenConnections {
        /// Open-connection count in the rejected snapshot.
        count: usize,
        /// Cap the count was checked against.
        cap: usize,
    },
    /// The same connection id is listed twice; a tracker never
    /// holds two live connections under one id, so this is
    /// corruption, not a state to guess at.
    DuplicateConnectionId(u64),
    /// The trailing CRC-32 does not match the snapshot body.
    BadChecksum,
}

impl fmt::Display for DrainSnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DrainSnapshotError::TooLarge { len } => write!(
                f,
                "drain snapshot of {len} bytes exceeds the \
                 {MAX_DRAIN_SNAPSHOT_BYTES}-byte bound"
            ),
            DrainSnapshotError::BadMagic => {
                write!(f, "drain snapshot has a bad magic header")
            }
            DrainSnapshotError::UnsupportedVersion(v) => {
                write!(f, "unsupported drain snapshot version {v}")
            }
            DrainSnapshotError::Truncated => {
                write!(f, "drain snapshot is truncated")
            }
            DrainSnapshotError::TrailingBytes => {
                write!(f, "drain snapshot has trailing bytes")
            }
            DrainSnapshotError::InvalidFlags(flags) => {
                write!(f, "drain snapshot has invalid flags {flags:#04x}")
            }
            DrainSnapshotError::TooManyOpenConnections { count, cap } => write!(
                f,
                "drain snapshot holds {count} open connections, \
                 over the {cap} cap"
            ),
            DrainSnapshotError::DuplicateConnectionId(id) => {
                write!(f, "drain snapshot lists connection id {id} twice")
            }
            DrainSnapshotError::BadChecksum => {
                write!(f, "drain snapshot checksum does not match")
            }
        }
    }
}

impl std::error::Error for DrainSnapshotError {}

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

    /// Plain-data snapshot of this tracker's drain state (open
    /// connections sorted by id, and every counter), for a shell
    /// to persist across a restart. The measurement tracker is
    /// snapshotted separately; see the module docs.
    pub fn snapshot(&self) -> DrainSnapshot {
        DrainSnapshot {
            open_connections: self
                .open
                .iter()
                .map(|(id, opened)| (*id, *opened))
                .collect(),
            recorded_connections: self.recorded_connections,
            duplicate_opens: self.duplicate_opens,
            unknown_closes: self.unknown_closes,
            out_of_order_closes: self.out_of_order_closes,
            dropped_opens: self.dropped_opens,
            still_open_at_drain_end: self.still_open_at_drain_end,
        }
    }

    /// Replace the drain state with a snapshot taken earlier (for
    /// example before a shell restart), so closes for connections
    /// opened before the restart still record their lifetimes and
    /// the anomaly counters continue instead of restarting at zero.
    /// Intended for a fresh tracker at startup, built with the
    /// restored measurement tracker.
    ///
    /// All-or-nothing: the snapshot is fully validated (unique
    /// ids, open count within this tracker's cap) before any state
    /// changes, so an inconsistent snapshot leaves this tracker
    /// unchanged and returns a typed [`DrainSnapshotError`]. The
    /// cap itself is never raised by a restore: a snapshot taken
    /// under a larger cap is rejected whole rather than truncated,
    /// and the shell can rebuild with a larger cap and retry. The
    /// measurement tracker is untouched.
    pub fn restore_snapshot(&mut self, snapshot: DrainSnapshot) -> Result<(), DrainSnapshotError> {
        if snapshot.open_connections.len() > self.max_open_connections {
            return Err(DrainSnapshotError::TooManyOpenConnections {
                count: snapshot.open_connections.len(),
                cap: self.max_open_connections,
            });
        }
        let mut open = BTreeMap::new();
        for (id, opened_ms) in snapshot.open_connections {
            if open.insert(id, opened_ms).is_some() {
                return Err(DrainSnapshotError::DuplicateConnectionId(id));
            }
        }
        self.open = open;
        self.recorded_connections = snapshot.recorded_connections;
        self.duplicate_opens = snapshot.duplicate_opens;
        self.unknown_closes = snapshot.unknown_closes;
        self.out_of_order_closes = snapshot.out_of_order_closes;
        self.dropped_opens = snapshot.dropped_opens;
        self.still_open_at_drain_end = snapshot.still_open_at_drain_end;
        Ok(())
    }

    /// Serialize the drain state to the versioned snapshot format
    /// ([`DrainSnapshot::encode`]), so a shell can persist it
    /// across a restart. Deterministic: the same state always
    /// snapshots to the same bytes, and restoring then
    /// re-snapshotting is byte-identical.
    pub fn snapshot_state(&self) -> Vec<u8> {
        self.snapshot().encode()
    }

    /// Replace the drain state with the state in snapshot bytes
    /// written by [`Self::snapshot_state`]. All-or-nothing like
    /// [`Self::restore_snapshot`]: corrupt, truncated, oversized
    /// or over-cap input leaves this tracker unchanged.
    pub fn restore_state(&mut self, bytes: &[u8]) -> Result<(), DrainSnapshotError> {
        self.restore_snapshot(DrainSnapshot::decode(bytes)?)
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

    /// A drain with every counter nonzero and connections still
    /// open, as it would look mid-drain at a shell restart.
    fn mid_drain() -> DrainTracker {
        let mut drain = DrainTracker::new();
        assert_eq!(drain.connection_opened(1, 1_000), ConnectionOpened::Tracked);
        assert_eq!(
            drain.connection_closed(1, 3_500),
            ConnectionClosed::Recorded { lifetime_ms: 2_500 }
        );
        assert_eq!(drain.connection_opened(2, 2_000), ConnectionOpened::Tracked);
        assert_eq!(
            drain.connection_opened(2, 2_100),
            ConnectionOpened::DuplicateIgnored
        );
        assert_eq!(
            drain.connection_closed(9, 2_200),
            ConnectionClosed::UnknownIgnored
        );
        assert_eq!(drain.connection_opened(3, 5_000), ConnectionOpened::Tracked);
        assert_eq!(
            drain.connection_closed(3, 4_999),
            ConnectionClosed::OutOfOrderIgnored
        );
        assert_eq!(drain.connection_opened(4, 6_000), ConnectionOpened::Tracked);
        assert_eq!(drain.connection_opened(5, 6_500), ConnectionOpened::Tracked);
        // dropped_opens and still_open_at_drain_end are covered
        // with exact nonzero values by the plain-data fixture
        // below; here they are zero.
        drain
    }

    #[test]
    fn snapshot_round_trips_open_connections_and_counters_exactly() {
        let drain = mid_drain();
        let snapshot = drain.snapshot();
        assert_eq!(
            snapshot.open_connections,
            [(2, 2_000), (4, 6_000), (5, 6_500)]
        );
        assert_eq!(snapshot.recorded_connections, 1);
        assert_eq!(snapshot.duplicate_opens, 1);
        assert_eq!(snapshot.unknown_closes, 1);
        assert_eq!(snapshot.out_of_order_closes, 1);
        assert_eq!(snapshot.dropped_opens, 0);
        assert_eq!(snapshot.still_open_at_drain_end, 0);

        // Bytes are deterministic and decode to the same plain data.
        let bytes = drain.snapshot_state();
        assert_eq!(bytes, drain.snapshot_state());
        assert_eq!(bytes, snapshot.encode());
        assert_eq!(DrainSnapshot::decode(&bytes).unwrap(), snapshot);

        // Simulated restart: fresh tracker, measurement restored
        // separately (here: the same samples carried over), then
        // drain state restored from bytes.
        let mut restarted = DrainTracker::with_tracker(drain.measurement_tracker().clone());
        restarted.restore_state(&bytes).unwrap();
        assert_eq!(restarted.snapshot(), snapshot);
        assert_eq!(restarted.snapshot_state(), bytes);
        assert_eq!(restarted.open_connections(), 3);
        assert!(restarted.is_open(2) && restarted.is_open(4) && restarted.is_open(5));

        // A close for a pre-restart open records its exact lifetime
        // (measured from the pre-restart open time, not the
        // restart), instead of counting as unknown.
        assert_eq!(
            restarted.connection_closed(4, 9_000),
            ConnectionClosed::Recorded { lifetime_ms: 3_000 }
        );
        assert_eq!(restarted.unknown_closes(), 1);
        assert_eq!(restarted.recorded_connections(), 2);
        assert_eq!(
            restarted.measurement_tracker().connection_lifetimes_ms(),
            &[2_500, 3_000]
        );
        // A duplicate open after restore still keeps the original
        // pre-restart open time.
        assert_eq!(
            restarted.connection_opened(5, 9_500),
            ConnectionOpened::DuplicateIgnored
        );
        assert_eq!(
            restarted.connection_closed(5, 10_500),
            ConnectionClosed::Recorded { lifetime_ms: 4_000 }
        );
        // And a genuinely unknown close still counts as unknown.
        assert_eq!(
            restarted.connection_closed(42, 11_000),
            ConnectionClosed::UnknownIgnored
        );
        assert_eq!(restarted.unknown_closes(), 2);
    }

    #[test]
    fn plain_snapshot_restores_distinct_counters_and_unsorted_pairs() {
        // Distinct counter values: a codec or restore that swaps
        // two counters fails these exact getters.
        let snapshot = DrainSnapshot {
            open_connections: vec![(9, 2_000), (7, 1_000)],
            recorded_connections: 11,
            duplicate_opens: 22,
            unknown_closes: 33,
            out_of_order_closes: 44,
            dropped_opens: 55,
            still_open_at_drain_end: 66,
        };
        // The byte codec preserves every field exactly.
        assert_eq!(DrainSnapshot::decode(&snapshot.encode()).unwrap(), snapshot);

        let mut drain = DrainTracker::new();
        drain.restore_snapshot(snapshot).unwrap();
        assert_eq!(drain.recorded_connections(), 11);
        assert_eq!(drain.duplicate_opens(), 22);
        assert_eq!(drain.unknown_closes(), 33);
        assert_eq!(drain.out_of_order_closes(), 44);
        assert_eq!(drain.dropped_opens(), 55);
        assert_eq!(drain.still_open_at_drain_end(), 66);
        // Unsorted input is normalized: snapshots come back sorted
        // by id, with each open time still paired to its own id.
        assert_eq!(drain.snapshot().open_connections, [(7, 1_000), (9, 2_000)]);
        assert_eq!(
            drain.connection_closed(7, 1_400),
            ConnectionClosed::Recorded { lifetime_ms: 400 }
        );
        assert_eq!(
            drain.connection_closed(9, 2_900),
            ConnectionClosed::Recorded { lifetime_ms: 900 }
        );

        // The empty snapshot is a valid fresh-start state.
        let mut fresh = DrainTracker::new();
        fresh
            .restore_state(&DrainTracker::new().snapshot_state())
            .unwrap();
        assert_eq!(fresh.snapshot(), DrainSnapshot::default());
    }

    #[test]
    fn restore_respects_the_cap_and_never_partially_applies() {
        let snapshot = DrainSnapshot {
            open_connections: vec![(1, 0), (2, 0), (3, 0)],
            recorded_connections: 7,
            ..DrainSnapshot::default()
        };
        // Over the target's cap: rejected whole, target untouched
        // (its own open connection and counters survive).
        let mut small = DrainTracker::with_cap(2);
        assert_eq!(small.connection_opened(8, 100), ConnectionOpened::Tracked);
        let before = small.snapshot();
        assert_eq!(
            small.restore_snapshot(snapshot.clone()),
            Err(DrainSnapshotError::TooManyOpenConnections { count: 3, cap: 2 })
        );
        assert_eq!(small.snapshot(), before);
        // Same through the byte codec.
        assert_eq!(
            small.restore_state(&snapshot.encode()),
            Err(DrainSnapshotError::TooManyOpenConnections { count: 3, cap: 2 })
        );
        assert_eq!(small.snapshot(), before);
        assert_eq!(small.max_open_connections(), 2);

        // Exactly at the cap succeeds (off-by-one would fail here).
        let mut exact = DrainTracker::with_cap(3);
        exact.restore_snapshot(snapshot).unwrap();
        assert_eq!(exact.open_connections(), 3);
        assert_eq!(exact.recorded_connections(), 7);

        // A zero cap accepts an empty snapshot and rejects one
        // open connection.
        let mut none = DrainTracker::with_cap(0);
        none.restore_snapshot(DrainSnapshot::default()).unwrap();
        assert_eq!(
            none.restore_snapshot(DrainSnapshot {
                open_connections: vec![(1, 0)],
                ..DrainSnapshot::default()
            }),
            Err(DrainSnapshotError::TooManyOpenConnections { count: 1, cap: 0 })
        );
    }

    #[test]
    fn duplicate_ids_are_rejected_in_plain_and_encoded_snapshots() {
        let snapshot = DrainSnapshot {
            open_connections: vec![(1, 0), (2, 0), (1, 500)],
            ..DrainSnapshot::default()
        };
        let mut drain = mid_drain();
        let before = drain.snapshot();
        assert_eq!(
            drain.restore_snapshot(snapshot.clone()),
            Err(DrainSnapshotError::DuplicateConnectionId(1))
        );
        assert_eq!(drain.snapshot(), before);
        // Encoding does not validate, but decoding the same
        // duplicate (with a valid CRC) is rejected, not guessed at
        // by keeping the first or last open time.
        assert_eq!(
            DrainSnapshot::decode(&snapshot.encode()),
            Err(DrainSnapshotError::DuplicateConnectionId(1))
        );
        assert_eq!(
            drain.restore_state(&snapshot.encode()),
            Err(DrainSnapshotError::DuplicateConnectionId(1))
        );
        assert_eq!(drain.snapshot(), before);
    }

    #[test]
    fn corrupt_snapshots_error_without_partial_state() {
        let valid = mid_drain().snapshot_state();

        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 0xFF;
        let mut bad_version = valid.clone();
        bad_version[4] = DRAIN_SNAPSHOT_VERSION + 1;
        let mut bad_flags = valid.clone();
        bad_flags[5] = 0x01;
        let mut bit_flipped = valid.clone();
        bit_flipped[20] ^= 0x01; // inside the counters: checksum catches it
        let mut trailing = valid.clone();
        trailing.push(0);
        // Declared count over the codec bound, patched into an
        // otherwise valid header: rejected on the count, before
        // length or checksum are trusted.
        let mut over_count = valid.clone();
        let count_offset = DRAIN_SNAPSHOT_HEADER_LEN - 4;
        over_count[count_offset..DRAIN_SNAPSHOT_HEADER_LEN]
            .copy_from_slice(&((MAX_DRAIN_SNAPSHOT_OPEN_CONNECTIONS as u32) + 1).to_be_bytes());

        for (name, bytes, expected) in [
            ("empty", Vec::new(), DrainSnapshotError::BadMagic),
            (
                "garbage",
                b"not a snapshot at all".to_vec(),
                DrainSnapshotError::BadMagic,
            ),
            ("bad magic", bad_magic, DrainSnapshotError::BadMagic),
            (
                "bad version",
                bad_version,
                DrainSnapshotError::UnsupportedVersion(DRAIN_SNAPSHOT_VERSION + 1),
            ),
            (
                "bad flags",
                bad_flags,
                DrainSnapshotError::InvalidFlags(0x01),
            ),
            (
                "bit-flipped body",
                bit_flipped,
                DrainSnapshotError::BadChecksum,
            ),
            (
                "truncated",
                valid[..valid.len() - 1].to_vec(),
                DrainSnapshotError::Truncated,
            ),
            (
                "header only",
                valid[..DRAIN_SNAPSHOT_HEADER_LEN].to_vec(),
                DrainSnapshotError::Truncated,
            ),
            ("trailing byte", trailing, DrainSnapshotError::TrailingBytes),
            (
                "declared count over bound",
                over_count,
                DrainSnapshotError::TooManyOpenConnections {
                    count: MAX_DRAIN_SNAPSHOT_OPEN_CONNECTIONS + 1,
                    cap: MAX_DRAIN_SNAPSHOT_OPEN_CONNECTIONS,
                },
            ),
            (
                "oversized",
                vec![0u8; MAX_DRAIN_SNAPSHOT_BYTES + 1],
                DrainSnapshotError::TooLarge {
                    len: MAX_DRAIN_SNAPSHOT_BYTES + 1,
                },
            ),
        ] {
            assert_eq!(
                DrainSnapshot::decode(&bytes),
                Err(expected.clone()),
                "{name}"
            );
            // Restore into a tracker with live state: nothing moves.
            let mut target = mid_drain();
            let before = target.snapshot();
            assert_eq!(target.restore_state(&bytes), Err(expected), "{name}");
            assert_eq!(target.snapshot(), before, "{name}");
            assert_eq!(
                target.measurement_tracker().connection_lifetimes_ms(),
                &[2_500],
                "{name}"
            );
        }
    }
}
