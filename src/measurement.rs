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
//! The aggregates snapshot to versioned, checksummed bytes
//! ([`MeasurementTracker::snapshot_state`]) and restore
//! all-or-nothing, so a shell that persists them keeps its tuning
//! across an executor restart instead of falling back to the fixed
//! defaults. The crate-side drain adapter ([`crate::drain`]) feeds
//! connection lifetimes in; shell wiring that observes real
//! connections and persists samples is not part of this module.
//!
//! Hypothesis (RULES.md #7): the minimum sample counts, the connection
//! sample cap, and the downtime-budget raise below are unmeasured choices.
//! Verify against a real executor's round and drain logs: if derived
//! configs swing between migrations on the same workload, raise the
//! minimums; if migrations still abort `NonConverging` at the raised
//! budget, the multiplier is too small.

use std::fmt;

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
#[derive(Debug, Clone, Default, PartialEq, Eq)]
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

    /// Serialize every aggregated sample to the versioned snapshot
    /// format, so a shell can persist the tracker across an executor
    /// restart instead of falling back to the fixed defaults.
    /// Deterministic: the same state always snapshots to the same
    /// bytes, and restoring then re-snapshotting is byte-identical.
    /// The derived configs are preserved exactly, including the
    /// below-minimum fallback: the aggregates themselves are stored,
    /// not just the derived values, so recording more samples after a
    /// restore continues from the restored totals.
    ///
    /// Format v1 (all integers big-endian): magic `FLMT`, version
    /// byte, flags byte (bit 0: a first copied-extent count is
    /// present; other bits reserved, zero), copy rounds (u64), the
    /// four running totals (u128 each: copied bytes, dirty bytes,
    /// dirty extents, round duration ms), first copied extents (u64,
    /// zero when absent), max copied extents (u64), last extent size
    /// bytes (u64), connection-lifetime count (u32, at most
    /// [`MeasurementTracker::MAX_CONNECTION_SAMPLES`]), each lifetime
    /// (u64), then a CRC-32 of every preceding byte (u32).
    pub fn snapshot_state(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            MEASUREMENT_SNAPSHOT_HEADER_LEN + self.connection_lifetimes_ms.len() * 8 + 4,
        );
        out.extend_from_slice(MEASUREMENT_SNAPSHOT_MAGIC);
        out.push(MEASUREMENT_SNAPSHOT_VERSION);
        out.push(if self.first_copied_extents.is_some() {
            MEASUREMENT_SNAPSHOT_FLAG_FIRST_PRESENT
        } else {
            0
        });
        out.extend_from_slice(&self.copy_rounds.to_be_bytes());
        out.extend_from_slice(&self.total_copied_bytes.to_be_bytes());
        out.extend_from_slice(&self.total_dirty_bytes.to_be_bytes());
        out.extend_from_slice(&self.total_dirty_extents.to_be_bytes());
        out.extend_from_slice(&self.total_round_duration_ms.to_be_bytes());
        out.extend_from_slice(&self.first_copied_extents.unwrap_or(0).to_be_bytes());
        out.extend_from_slice(&self.max_copied_extents.to_be_bytes());
        out.extend_from_slice(&self.last_extent_size_bytes.to_be_bytes());
        out.extend_from_slice(&(self.connection_lifetimes_ms.len() as u32).to_be_bytes());
        for lifetime in &self.connection_lifetimes_ms {
            out.extend_from_slice(&lifetime.to_be_bytes());
        }
        let crc = crc32(&out);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    /// Replace the aggregated samples with the state in a snapshot
    /// written by [`Self::snapshot_state`]. Intended for a fresh
    /// tracker at startup, before new samples are recorded.
    ///
    /// Restore is all-or-nothing: the snapshot is fully validated
    /// (hard byte cap, magic, version, flags, connection-sample cap,
    /// exact length, CRC-32, and the state invariants
    /// [`Self::record_copy_round`] maintains) before any state
    /// changes, so a corrupt, truncated or oversized snapshot leaves
    /// this tracker unchanged and returns a typed
    /// [`MeasurementSnapshotError`] — never a panic and never a
    /// silently emptied tracker. The declared connection count is
    /// checked against
    /// [`MeasurementTracker::MAX_CONNECTION_SAMPLES`] before it is
    /// trusted for allocation, so a crafted snapshot cannot grow
    /// memory without bound.
    pub fn restore_state(&mut self, bytes: &[u8]) -> Result<(), MeasurementSnapshotError> {
        if bytes.len() > MAX_MEASUREMENT_SNAPSHOT_BYTES {
            return Err(MeasurementSnapshotError::TooLarge { len: bytes.len() });
        }
        if bytes.len() < MEASUREMENT_SNAPSHOT_HEADER_LEN + 4 {
            // Too short for a header plus checksum; if it does not
            // even start with the magic it is not a snapshot at all.
            return Err(if bytes.starts_with(MEASUREMENT_SNAPSHOT_MAGIC) {
                MeasurementSnapshotError::Truncated
            } else {
                MeasurementSnapshotError::BadMagic
            });
        }
        if &bytes[..4] != MEASUREMENT_SNAPSHOT_MAGIC {
            return Err(MeasurementSnapshotError::BadMagic);
        }
        let version = bytes[4];
        if version != MEASUREMENT_SNAPSHOT_VERSION {
            return Err(MeasurementSnapshotError::UnsupportedVersion(version));
        }
        let flags = bytes[5];
        if flags & !MEASUREMENT_SNAPSHOT_FLAG_FIRST_PRESENT != 0 {
            return Err(MeasurementSnapshotError::InvalidFlags(flags));
        }
        let count_offset = MEASUREMENT_SNAPSHOT_HEADER_LEN - 4;
        let count = u32::from_be_bytes(
            bytes[count_offset..MEASUREMENT_SNAPSHOT_HEADER_LEN]
                .try_into()
                .expect("4 bytes"),
        ) as usize;
        if count > Self::MAX_CONNECTION_SAMPLES {
            return Err(MeasurementSnapshotError::TooManyConnectionSamples { count });
        }
        let expected_len = MEASUREMENT_SNAPSHOT_HEADER_LEN + count * 8 + 4;
        if bytes.len() < expected_len {
            return Err(MeasurementSnapshotError::Truncated);
        }
        if bytes.len() > expected_len {
            return Err(MeasurementSnapshotError::TrailingBytes);
        }
        let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
        if crc32(body) != u32::from_be_bytes(crc_bytes.try_into().expect("4 bytes")) {
            return Err(MeasurementSnapshotError::BadChecksum);
        }

        // Parse into fresh state first; assign only on full success so
        // a corrupt snapshot never partially applies.
        fn take_u64(body: &[u8], cursor: &mut usize) -> u64 {
            let value = u64::from_be_bytes(body[*cursor..*cursor + 8].try_into().expect("8 bytes"));
            *cursor += 8;
            value
        }
        fn take_u128(body: &[u8], cursor: &mut usize) -> u128 {
            let value =
                u128::from_be_bytes(body[*cursor..*cursor + 16].try_into().expect("16 bytes"));
            *cursor += 16;
            value
        }
        let mut cursor = 6usize;
        let copy_rounds = take_u64(body, &mut cursor);
        let total_copied_bytes = take_u128(body, &mut cursor);
        let total_dirty_bytes = take_u128(body, &mut cursor);
        let total_dirty_extents = take_u128(body, &mut cursor);
        let total_round_duration_ms = take_u128(body, &mut cursor);
        let first_copied_extents = take_u64(body, &mut cursor);
        let max_copied_extents = take_u64(body, &mut cursor);
        let last_extent_size_bytes = take_u64(body, &mut cursor);
        cursor += 4; // connection count, already validated above
        let mut connection_lifetimes_ms = Vec::with_capacity(count);
        for _ in 0..count {
            connection_lifetimes_ms.push(take_u64(body, &mut cursor));
        }

        let first_present = flags & MEASUREMENT_SNAPSHOT_FLAG_FIRST_PRESENT != 0;
        // Invariants record_copy_round maintains, checked even though
        // the CRC passed: a snapshot this tracker wrote never breaks
        // them, so a violation is corruption (or a crafted input),
        // not a state to resume tuning from. Each holds under the
        // saturating totals: saturation only ever raises a total.
        let valid = if copy_rounds == 0 {
            !first_present
                && first_copied_extents == 0
                && max_copied_extents == 0
                && last_extent_size_bytes == 0
                && total_copied_bytes == 0
                && total_dirty_bytes == 0
                && total_dirty_extents == 0
                && total_round_duration_ms == 0
        } else {
            first_present
                && last_extent_size_bytes > 0
                && max_copied_extents >= first_copied_extents
                // Every recorded round lasted at least 1 ms.
                && total_round_duration_ms >= copy_rounds as u128
        };
        if !valid {
            return Err(MeasurementSnapshotError::InvalidState);
        }

        *self = MeasurementTracker {
            copy_rounds,
            total_copied_bytes,
            total_dirty_bytes,
            total_dirty_extents,
            total_round_duration_ms,
            first_copied_extents: first_present.then_some(first_copied_extents),
            max_copied_extents,
            last_extent_size_bytes,
            connection_lifetimes_ms,
        };
        Ok(())
    }
}

/// Hard bound on the byte length of a measurement tracker snapshot
/// accepted by [`MeasurementTracker::restore_state`]: exactly the
/// largest snapshot format v1 can write (header, the
/// [`MeasurementTracker::MAX_CONNECTION_SAMPLES`] connection
/// lifetimes, checksum), so anything longer is corrupt or hostile
/// and is rejected before it is parsed.
pub const MAX_MEASUREMENT_SNAPSHOT_BYTES: usize =
    MEASUREMENT_SNAPSHOT_HEADER_LEN + MeasurementTracker::MAX_CONNECTION_SAMPLES * 8 + 4;

/// Magic header of a measurement tracker snapshot: "FLMT" (fleetr
/// measurement tracker).
const MEASUREMENT_SNAPSHOT_MAGIC: &[u8; 4] = b"FLMT";
/// The only snapshot format version this build writes and reads.
const MEASUREMENT_SNAPSHOT_VERSION: u8 = 1;
/// Header length: magic (4) + version (1) + flags (1) + copy rounds
/// (8) + four u128 totals (64) + first/max copied extents and last
/// extent size (24) + connection count (4), all big-endian.
const MEASUREMENT_SNAPSHOT_HEADER_LEN: usize = 106;
/// Flags bit: a first copied-extent count is present. All other bits
/// are reserved and must be zero in format v1.
const MEASUREMENT_SNAPSHOT_FLAG_FIRST_PRESENT: u8 = 0b0000_0001;

/// Why a measurement tracker snapshot was rejected by
/// [`MeasurementTracker::restore_state`]. On any of these, the
/// tracker's state is unchanged: restore never partially applies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MeasurementSnapshotError {
    /// Input longer than [`MAX_MEASUREMENT_SNAPSHOT_BYTES`].
    TooLarge {
        /// Byte length of the rejected input.
        len: usize,
    },
    /// Input does not start with the snapshot magic header.
    BadMagic,
    /// Snapshot format version this build does not understand.
    UnsupportedVersion(u8),
    /// Input ends before the header, a declared connection lifetime,
    /// or the checksum is complete.
    Truncated,
    /// Extra bytes after the checksum.
    TrailingBytes,
    /// Reserved flag bits are set.
    InvalidFlags(u8),
    /// Declared connection-lifetime count exceeds
    /// [`MeasurementTracker::MAX_CONNECTION_SAMPLES`].
    TooManyConnectionSamples {
        /// Declared count in the rejected input.
        count: usize,
    },
    /// The trailing CRC-32 does not match the snapshot body.
    BadChecksum,
    /// The aggregates break an invariant
    /// [`MeasurementTracker::record_copy_round`] maintains (for
    /// example copy rounds recorded with no extent size); a snapshot
    /// this tracker wrote never contains such a state.
    InvalidState,
}

impl fmt::Display for MeasurementSnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MeasurementSnapshotError::TooLarge { len } => write!(
                f,
                "measurement snapshot of {len} bytes exceeds the \
                 {MAX_MEASUREMENT_SNAPSHOT_BYTES}-byte bound"
            ),
            MeasurementSnapshotError::BadMagic => {
                write!(f, "measurement snapshot has a bad magic header")
            }
            MeasurementSnapshotError::UnsupportedVersion(v) => {
                write!(f, "unsupported measurement snapshot version {v}")
            }
            MeasurementSnapshotError::Truncated => {
                write!(f, "measurement snapshot is truncated")
            }
            MeasurementSnapshotError::TrailingBytes => {
                write!(f, "measurement snapshot has trailing bytes")
            }
            MeasurementSnapshotError::InvalidFlags(flags) => {
                write!(f, "measurement snapshot has invalid flags {flags:#04x}")
            }
            MeasurementSnapshotError::TooManyConnectionSamples { count } => write!(
                f,
                "measurement snapshot declares {count} connection samples, \
                 over the {} bound",
                MeasurementTracker::MAX_CONNECTION_SAMPLES
            ),
            MeasurementSnapshotError::BadChecksum => {
                write!(f, "measurement snapshot checksum does not match")
            }
            MeasurementSnapshotError::InvalidState => {
                write!(f, "measurement snapshot holds an impossible state")
            }
        }
    }
}

impl std::error::Error for MeasurementSnapshotError {}

/// CRC-32 (IEEE 802.3, reflected, polynomial 0xEDB88320), as in
/// fleetr-volume's extent checksums. Table-driven: the 256-entry
/// lookup table is generated at compile time, so there is no build
/// script and no dependency.
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Feed `data` into a running (not yet final-xored) CRC register.
fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc = CRC32_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

pub(crate) fn crc32(data: &[u8]) -> u32 {
    !crc32_update(!0u32, data)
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

    /// A tracker with enough samples to derive non-default configs in
    /// both stages: fast re-dirtying raises the stage-1 threshold to
    /// 30, and 20 s connection lifetimes raise the drain budget.
    fn tuned_tracker() -> MeasurementTracker {
        let mut tracker = tracker_with_dirty(30);
        for _ in 0..5 {
            assert!(tracker.record_connection(1_000, 21_000));
        }
        tracker
    }

    fn assert_same_derivations(a: &MeasurementTracker, b: &MeasurementTracker) {
        for budget in [0, 1, 100, 1_000, u64::MAX] {
            assert_eq!(a.stage1_measurements(budget), b.stage1_measurements(budget));
            assert_eq!(a.stage1_config(budget), b.stage1_config(budget));
        }
        assert_eq!(a.stage2_config(), b.stage2_config());
        assert_eq!(
            a.copy_bandwidth_bytes_per_sec(),
            b.copy_bandwidth_bytes_per_sec()
        );
        assert_eq!(a.dirty_bytes_per_sec(), b.dirty_bytes_per_sec());
    }

    #[test]
    fn snapshot_round_trip_preserves_derived_configs() {
        let tracker = tuned_tracker();
        // The fixture really is tuned away from both defaults, so a
        // restore that silently emptied the tracker would fail here.
        assert_ne!(tracker.stage1_config(100), Stage1Config::default());
        assert_ne!(tracker.stage2_config(), Stage2Config::default());

        let bytes = tracker.snapshot_state();
        let mut restored = MeasurementTracker::new();
        restored.restore_state(&bytes).unwrap();
        assert_eq!(restored, tracker);
        assert_same_derivations(&tracker, &restored);
        // Restoring then re-snapshotting is byte-identical.
        assert_eq!(restored.snapshot_state(), bytes);

        // Restore replaces, rather than merges into, existing samples.
        let mut dirty = tracker_with_dirty(1_000);
        dirty.restore_state(&bytes).unwrap();
        assert_eq!(dirty, tracker);
    }

    #[test]
    fn snapshot_round_trip_below_minimums_still_derives_defaults() {
        // One copy round and four connection lifetimes: both below
        // their minimums, so both configs are the fixed defaults —
        // before and after the round trip.
        let mut tracker = MeasurementTracker::new();
        assert!(tracker.record_copy_round(round(100, 30, 4096, 0, 1_000)));
        for _ in 0..4 {
            assert!(tracker.record_connection(0, 20_000));
        }
        assert_eq!(tracker.stage1_config(100), Stage1Config::default());
        assert_eq!(tracker.stage2_config(), Stage2Config::default());

        let mut restored = MeasurementTracker::new();
        restored.restore_state(&tracker.snapshot_state()).unwrap();
        assert_eq!(restored, tracker);
        assert_same_derivations(&tracker, &restored);
        assert_eq!(restored.stage1_config(100), Stage1Config::default());
        assert_eq!(restored.stage2_config(), Stage2Config::default());

        // The restored samples are really there, not just the derived
        // defaults: one more round and one more lifetime cross both
        // minimums and the tuning goes live.
        assert!(restored.record_copy_round(round(100, 30, 4096, 1_000, 2_000)));
        assert!(restored.record_connection(0, 20_000));
        assert_ne!(restored.stage1_config(100), Stage1Config::default());
        assert_ne!(restored.stage2_config(), Stage2Config::default());

        // The empty tracker round-trips too.
        let mut empty = tuned_tracker();
        empty
            .restore_state(&MeasurementTracker::new().snapshot_state())
            .unwrap();
        assert_eq!(empty, MeasurementTracker::new());
        assert_eq!(empty.stage1_config(100), Stage1Config::default());
        assert_eq!(empty.stage2_config(), Stage2Config::default());
    }

    #[test]
    fn snapshot_at_connection_cap_round_trips() {
        let mut tracker = MeasurementTracker::new();
        for lifetime in 0..MeasurementTracker::MAX_CONNECTION_SAMPLES as u64 {
            assert!(tracker.record_connection(0, lifetime));
        }
        let bytes = tracker.snapshot_state();
        assert_eq!(bytes.len(), MAX_MEASUREMENT_SNAPSHOT_BYTES);
        let mut restored = MeasurementTracker::new();
        restored.restore_state(&bytes).unwrap();
        assert_eq!(restored, tracker);
    }

    #[test]
    fn corrupt_truncated_and_oversized_snapshots_are_rejected() {
        let tracker = tuned_tracker();
        let bytes = tracker.snapshot_state();

        // Every proper prefix is rejected: no truncation restores a
        // partial or empty tracker.
        for len in 0..bytes.len() {
            let mut restored = MeasurementTracker::new();
            assert!(
                restored.restore_state(&bytes[..len]).is_err(),
                "prefix of {len} bytes must be rejected"
            );
            assert_eq!(restored, MeasurementTracker::new());
        }

        let reject = |mutated: Vec<u8>| -> MeasurementSnapshotError {
            // A failed restore leaves the existing state untouched.
            let mut restored = tracker_with_dirty(1);
            let before = restored.clone();
            let error = restored.restore_state(&mutated).unwrap_err();
            assert_eq!(restored, before);
            error
        };

        // A flipped payload byte is caught by the checksum, wherever
        // in the aggregates or lifetimes it lands.
        for offset in [10, 40, 90, bytes.len() - 5] {
            let mut corrupt = bytes.clone();
            corrupt[offset] ^= 0x01;
            assert_eq!(reject(corrupt), MeasurementSnapshotError::BadChecksum);
        }
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert_eq!(reject(bad_magic), MeasurementSnapshotError::BadMagic);
        assert_eq!(
            reject(b"not a snapshot".to_vec()),
            MeasurementSnapshotError::BadMagic
        );
        let mut bad_version = bytes.clone();
        bad_version[4] = MEASUREMENT_SNAPSHOT_VERSION + 1;
        assert_eq!(
            reject(bad_version),
            MeasurementSnapshotError::UnsupportedVersion(MEASUREMENT_SNAPSHOT_VERSION + 1)
        );
        let mut bad_flags = bytes.clone();
        bad_flags[5] |= 0x80;
        assert_eq!(
            reject(bad_flags),
            MeasurementSnapshotError::InvalidFlags(0x81)
        );
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert_eq!(reject(trailing), MeasurementSnapshotError::TrailingBytes);

        // Oversized input is rejected on length alone, before parsing.
        let oversized = vec![0u8; MAX_MEASUREMENT_SNAPSHOT_BYTES + 1];
        assert_eq!(
            reject(oversized),
            MeasurementSnapshotError::TooLarge {
                len: MAX_MEASUREMENT_SNAPSHOT_BYTES + 1
            }
        );

        // A declared connection count over the cap is rejected before
        // the (absent) lifetimes are trusted for allocation.
        let mut over_cap = bytes.clone();
        let count_offset = MEASUREMENT_SNAPSHOT_HEADER_LEN - 4;
        over_cap[count_offset..MEASUREMENT_SNAPSHOT_HEADER_LEN].copy_from_slice(
            &((MeasurementTracker::MAX_CONNECTION_SAMPLES as u32) + 1).to_be_bytes(),
        );
        assert_eq!(
            reject(over_cap),
            MeasurementSnapshotError::TooManyConnectionSamples {
                count: MeasurementTracker::MAX_CONNECTION_SAMPLES + 1
            }
        );
    }

    #[test]
    fn snapshot_with_impossible_state_is_rejected_despite_valid_checksum() {
        // Zeroing the copy-round count of a tuned snapshot (and fixing
        // the checksum, as a crafted input could) leaves nonzero
        // totals with no rounds: a state record_copy_round can never
        // produce, so restore must refuse it rather than resume from
        // inconsistent aggregates.
        let mut bytes = tuned_tracker().snapshot_state();
        bytes[6..14].copy_from_slice(&0u64.to_be_bytes());
        let crc = crc32(&bytes[..bytes.len() - 4]);
        let len = bytes.len();
        bytes[len - 4..].copy_from_slice(&crc.to_be_bytes());

        let mut restored = MeasurementTracker::new();
        assert_eq!(
            restored.restore_state(&bytes),
            Err(MeasurementSnapshotError::InvalidState)
        );
        assert_eq!(restored, MeasurementTracker::new());
    }

    #[test]
    fn crc32_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"a"), 0xE8B7_BE43);
        assert_eq!(
            crc32(b"The quick brown fox jumps over the lazy dog"),
            0x414F_A339
        );
    }

    /// Bitwise oracle: the pre-table implementation, kept only here.
    fn crc32_bitwise(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    #[test]
    fn crc32_table_entries_match_bitwise_generation() {
        // Pinning the table itself: a wrong polynomial, a non-reflected
        // generation, or an off-by-one in the const loop fails here
        // even if a coincidental input still checksums correctly.
        assert_eq!(CRC32_TABLE[0], 0x0000_0000);
        assert_eq!(CRC32_TABLE[1], 0x7707_3096);
        assert_eq!(CRC32_TABLE[255], 0x2D02_EF8D);
        for (i, &entry) in CRC32_TABLE.iter().enumerate() {
            // Independent bitwise generation of entry i.
            let mut expected = i as u32;
            for _ in 0..8 {
                expected = if expected & 1 != 0 {
                    (expected >> 1) ^ 0xEDB8_8320
                } else {
                    expected >> 1
                };
            }
            assert_eq!(entry, expected, "entry {i}");
        }
    }

    #[test]
    fn crc32_table_matches_bitwise_oracle_on_pseudo_random_buffers() {
        // Deterministic xorshift64*; varied lengths including empty,
        // single byte, table-boundary sizes, and snapshot-scale data.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
        };
        for len in [
            0usize, 1, 2, 3, 7, 8, 9, 31, 32, 33, 255, 256, 257, 1024, 8192,
        ] {
            let buf: Vec<u8> = (0..len).map(|_| next()).collect();
            assert_eq!(crc32(&buf), crc32_bitwise(&buf), "len {len}");
            // Chunked updates at several split points must agree with
            // the one-shot result.
            for split in [0, 1, len / 2, len.saturating_sub(1), len] {
                let split = split.min(len);
                let crc = crc32_update(!0u32, &buf[..split]);
                let crc = crc32_update(crc, &buf[split..]);
                assert_eq!(!crc, crc32_bitwise(&buf), "len {len} split {split}");
            }
        }
        // All single bytes and all two-byte inputs with a fixed prefix.
        for b in 0..=255u8 {
            assert_eq!(crc32(&[b]), crc32_bitwise(&[b]));
            assert_eq!(crc32(&[0xA5, b]), crc32_bitwise(&[0xA5, b]));
        }
    }
}
