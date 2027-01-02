//! Durable file store for the measurement tracker snapshot
//! (fleetr-migrate#31).
//!
//! [`MeasurementTracker`] is sans-IO: it serializes its aggregated
//! samples to versioned, checksummed bytes
//! ([`MeasurementTracker::snapshot_state`]) and restores them
//! all-or-nothing ([`MeasurementTracker::restore_state`]), but the
//! bytes have to live somewhere across an agent restart or tuning
//! falls back to the fixed defaults until enough new samples
//! accumulate. This module is that somewhere: a single file holding
//! exactly one snapshot, mirroring [`crate::executor_store`] (the
//! stage-1 copy executor's store, fleetr-migrate#27). The
//! integration shell picks the path and the save cadence; this
//! crate owns the format, so the store lives next to it.
//!
//! Durability: [`MeasurementSnapshotStore::save`] writes a temp
//! file in the same directory, fsyncs it, renames it over the
//! target, then fsyncs the directory (where the platform allows
//! opening one), so a crash leaves either the old snapshot or the
//! new one, never a torn mix. Rename within one directory is
//! atomic on POSIX, which is why the temp file is not in
//! `$TMPDIR`. A crash-shaped leftover temp file beside the target
//! is ignored by [`MeasurementSnapshotStore::load`]: only the
//! target path is read.
//!
//! Corruption: `load` validates the bytes through the real restore
//! path before handing them back, so a torn, truncated, oversized
//! or bit-flipped file surfaces as
//! [`MeasurementStoreError::Corrupt`] — never a panic and never a
//! silently empty (or partially restored) tracker. The accepted
//! file size is capped at [`MAX_MEASUREMENT_SNAPSHOT_BYTES`],
//! checked from the file length before reading, and the read
//! itself is bounded to one byte past the cap, so a corrupt or
//! hostile file cannot force a large allocation. A missing file is
//! a distinct outcome ([`MeasurementSnapshotStore::load`] returns
//! `Ok(None)`: fresh start) from a corrupt one (operator-visible
//! corruption). A corrupt file is left in place rather than
//! quarantined: the next successful save atomically replaces it,
//! so quarantine would only accumulate dead files for an operator
//! to clean up.

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::measurement::{
    MeasurementSnapshotError, MeasurementTracker, MAX_MEASUREMENT_SNAPSHOT_BYTES,
};

/// Why saving or loading a measurement snapshot failed.
#[derive(Debug)]
pub enum MeasurementStoreError {
    /// Filesystem failure (create/write/fsync/rename/read).
    Io(io::Error),
    /// The stored bytes are not a valid measurement snapshot. The
    /// caller should log this and start with an empty tracker
    /// (fixed default configs); the file is left in place and the
    /// next save replaces it.
    Corrupt(MeasurementSnapshotError),
}

impl std::fmt::Display for MeasurementStoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MeasurementStoreError::Io(e) => {
                write!(f, "measurement snapshot store I/O error: {e}")
            }
            MeasurementStoreError::Corrupt(e) => {
                write!(f, "stored measurement snapshot is corrupt: {e}")
            }
        }
    }
}

impl std::error::Error for MeasurementStoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            MeasurementStoreError::Io(e) => Some(e),
            MeasurementStoreError::Corrupt(e) => Some(e),
        }
    }
}

impl From<io::Error> for MeasurementStoreError {
    fn from(e: io::Error) -> Self {
        MeasurementStoreError::Io(e)
    }
}

impl From<MeasurementSnapshotError> for MeasurementStoreError {
    fn from(e: MeasurementSnapshotError) -> Self {
        MeasurementStoreError::Corrupt(e)
    }
}

/// One snapshot file on disk. Cheap to construct; holds only the
/// path, so the shell can keep one around or build it per call.
#[derive(Debug, Clone)]
pub struct MeasurementSnapshotStore {
    path: PathBuf,
}

impl MeasurementSnapshotStore {
    /// Store the snapshot at `path`. The parent directory is
    /// created on [`save`](Self::save) if it does not exist yet.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// The snapshot file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Persist `bytes` atomically and durably: temp file in the
    /// same directory, fsync, rename over the target, fsync the
    /// directory. The bytes are validated first, so a caller bug
    /// cannot replace a good snapshot with one `load` would reject.
    /// On failure the previous snapshot (if any) is untouched and
    /// no temp file is left behind.
    pub fn save(&self, bytes: &[u8]) -> Result<(), MeasurementStoreError> {
        validate(bytes)?;
        let dir = parent_dir(&self.path);
        std::fs::create_dir_all(dir)?;
        let tmp = temp_path(&self.path);
        let result = write_and_rename(&tmp, &self.path, bytes, dir);
        if result.is_err() {
            // Best effort: a leftover temp file is harmless (the
            // next save uses a fresh name) but untidy.
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    /// Load the stored snapshot, or `None` when no snapshot file
    /// exists yet (first boot). Bytes are validated through the
    /// restore path, so anything returned here restores cleanly; a
    /// corrupt file is [`MeasurementStoreError::Corrupt`], left in
    /// place for the next save to replace.
    pub fn load(&self) -> Result<Option<Vec<u8>>, MeasurementStoreError> {
        let mut file = match File::open(&self.path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        // Cap the accepted size from the file length before
        // allocating anything from it: an oversized file (corrupt
        // or hostile) is rejected without being read.
        if let Ok(metadata) = file.metadata() {
            let len = metadata.len();
            if len > MAX_MEASUREMENT_SNAPSHOT_BYTES as u64 {
                return Err(MeasurementSnapshotError::TooLarge {
                    len: usize::try_from(len).unwrap_or(usize::MAX),
                }
                .into());
            }
        }
        // Still read at most one byte past the bound, in case the
        // file grows between the length check and the read; the
        // extra byte lets validation report TooLarge instead of a
        // truncated parse.
        let mut bytes = Vec::new();
        Read::by_ref(&mut file)
            .take(MAX_MEASUREMENT_SNAPSHOT_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        validate(&bytes)?;
        Ok(Some(bytes))
    }

    /// Snapshot `tracker`'s aggregated samples and save them; see
    /// [`save`](Self::save).
    pub fn save_tracker(&self, tracker: &MeasurementTracker) -> Result<(), MeasurementStoreError> {
        self.save(&tracker.snapshot_state())
    }

    /// Load the stored snapshot into `tracker`. Returns `false`
    /// when no snapshot exists yet (tracker untouched, tuning
    /// starts from the fixed defaults) and `true` when one was
    /// restored. On a corrupt file the tracker is untouched, so
    /// the caller can log the error and start empty.
    pub fn load_into(
        &self,
        tracker: &mut MeasurementTracker,
    ) -> Result<bool, MeasurementStoreError> {
        match self.load()? {
            None => Ok(false),
            Some(bytes) => {
                // `load` already validated through this same path,
                // so this cannot fail; map it anyway rather than
                // unwrapping.
                tracker.restore_state(&bytes)?;
                Ok(true)
            }
        }
    }
}

/// Validate snapshot bytes through the real restore path (into a
/// scratch tracker), so store validation can never drift from
/// what restore accepts.
fn validate(bytes: &[u8]) -> Result<(), MeasurementSnapshotError> {
    MeasurementTracker::new().restore_state(bytes)
}

/// The directory a rename must stay inside: the path's parent, or
/// `.` for a bare file name.
fn parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    }
}

/// A unique temp path next to the target: same directory (rename
/// atomicity), pid + counter so concurrent savers in one process
/// and across processes do not collide.
fn temp_path(path: &Path) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "measurement-snapshot".to_string());
    parent_dir(path).join(format!(".{name}.tmp-{}-{n}", std::process::id()))
}

fn write_and_rename(
    tmp: &Path,
    target: &Path,
    bytes: &[u8],
    dir: &Path,
) -> Result<(), MeasurementStoreError> {
    {
        // create_new: the name is unique, so an existing file means
        // a collision or a planted symlink; fail instead of
        // following it.
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    std::fs::rename(tmp, target)?;
    // Fsync the directory so the rename itself survives power
    // loss. Opening a directory works on Unix; where it does not,
    // the rename is still atomic, just not power-loss durable.
    if let Ok(dir_file) = File::open(dir) {
        dir_file.sync_all()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measurement::CopyRoundSample;
    use crate::migration::{Stage1Config, Stage2Config};

    /// A unique scratch directory, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "fleetr-migrate-measurement-store-{}-{name}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn store(&self) -> MeasurementSnapshotStore {
            MeasurementSnapshotStore::new(self.0.join("measurement.snapshot"))
        }

        fn file_names(&self) -> Vec<String> {
            let mut names: Vec<String> = std::fs::read_dir(&self.0)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            names.sort();
            names
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A tracker with enough samples to derive non-default configs
    /// in both stages (mirrors the fixture in measurement.rs): fast
    /// re-dirtying raises the stage-1 threshold, and 20 s
    /// connection lifetimes raise the drain budget.
    fn tuned_tracker() -> MeasurementTracker {
        let mut tracker = MeasurementTracker::new();
        for i in 0..3 {
            assert!(tracker.record_copy_round(CopyRoundSample {
                copied_extents: 100,
                dirty_extents: 30,
                extent_size_bytes: 4096,
                started_ms: i * 1_000,
                finished_ms: (i + 1) * 1_000,
            }));
        }
        for _ in 0..5 {
            assert!(tracker.record_connection(1_000, 21_000));
        }
        tracker
    }

    #[test]
    fn save_load_round_trip_reproduces_derived_configs_after_restart() {
        let scratch = Scratch::new("round-trip");
        let store = scratch.store();
        let tracker = tuned_tracker();
        // The fixture really is tuned away from both defaults, so a
        // load that silently emptied the tracker would fail below.
        assert_ne!(tracker.stage1_config(100), Stage1Config::default());
        assert_ne!(tracker.stage2_config(), Stage2Config::default());
        store.save_tracker(&tracker).unwrap();

        // Simulated restart: a fresh tracker that only sees the
        // file derives exactly the same stage-1/stage-2 configs.
        let mut restarted = MeasurementTracker::new();
        assert!(store.load_into(&mut restarted).unwrap());
        assert_eq!(restarted, tracker);
        for budget in [0, 1, 100, 1_000, u64::MAX] {
            assert_eq!(
                restarted.stage1_measurements(budget),
                tracker.stage1_measurements(budget)
            );
            assert_eq!(
                restarted.stage1_config(budget),
                tracker.stage1_config(budget)
            );
        }
        assert_eq!(restarted.stage2_config(), tracker.stage2_config());
        assert_eq!(
            restarted.copy_bandwidth_bytes_per_sec(),
            tracker.copy_bandwidth_bytes_per_sec()
        );
        assert_eq!(
            restarted.dirty_bytes_per_sec(),
            tracker.dirty_bytes_per_sec()
        );

        // The raw bytes round-trip too.
        assert_eq!(store.load().unwrap(), Some(tracker.snapshot_state()));
    }

    #[test]
    fn missing_file_loads_as_none_and_leaves_tracker_untouched() {
        let scratch = Scratch::new("missing");
        let store = scratch.store();
        assert_eq!(store.load().unwrap(), None);
        // Even a tracker with samples is untouched: missing is not
        // a silently empty restore reported as success.
        let mut tracker = tuned_tracker();
        assert!(!store.load_into(&mut tracker).unwrap());
        assert_eq!(tracker, tuned_tracker());
    }

    #[test]
    fn corrupt_files_error_and_leave_tracker_untouched() {
        let scratch = Scratch::new("corrupt");
        let store = scratch.store();
        let valid = tuned_tracker().snapshot_state();

        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 0xFF;
        let mut bad_flags = valid.clone();
        bad_flags[5] |= 0x80; // reserved flag bit (bit 0 is set in the fixture)
        let mut bit_flipped = valid.clone();
        bit_flipped[20] ^= 0x01; // inside the running totals: checksum catches it
        let mut trailing = valid.clone();
        trailing.push(0);
        for (name, bytes, expected) in [
            ("empty", Vec::new(), MeasurementSnapshotError::BadMagic),
            (
                "garbage",
                b"not a snapshot at all".to_vec(),
                MeasurementSnapshotError::BadMagic,
            ),
            (
                "bit-flipped magic",
                bad_magic,
                MeasurementSnapshotError::BadMagic,
            ),
            (
                "bit-flipped flags",
                bad_flags,
                MeasurementSnapshotError::InvalidFlags(0x81),
            ),
            (
                "bit-flipped body",
                bit_flipped,
                MeasurementSnapshotError::BadChecksum,
            ),
            (
                "truncated",
                valid[..valid.len() - 1].to_vec(),
                MeasurementSnapshotError::Truncated,
            ),
            (
                "trailing byte",
                trailing,
                MeasurementSnapshotError::TrailingBytes,
            ),
            (
                "oversized",
                vec![0u8; MAX_MEASUREMENT_SNAPSHOT_BYTES + 1],
                MeasurementSnapshotError::TooLarge {
                    len: MAX_MEASUREMENT_SNAPSHOT_BYTES + 1,
                },
            ),
        ] {
            std::fs::write(store.path(), &bytes).unwrap();
            match store.load() {
                Err(MeasurementStoreError::Corrupt(e)) => {
                    assert_eq!(e, expected, "{name}")
                }
                other => panic!("{name}: expected Corrupt, got {other:?}"),
            }
            // load_into must not partially apply anything: a tuned
            // target tracker keeps its exact state, never a
            // silently emptied or half-restored one.
            let mut target = tuned_tracker();
            assert!(
                matches!(
                    store.load_into(&mut target),
                    Err(MeasurementStoreError::Corrupt(_))
                ),
                "{name}"
            );
            assert_eq!(target, tuned_tracker(), "{name}");
            // Documented policy: the corrupt file is left in place,
            // byte for byte, for the next save to replace.
            assert_eq!(std::fs::read(store.path()).unwrap(), bytes, "{name}");
        }

        // The next save atomically replaces the corrupt file.
        store.save(&valid).unwrap();
        assert_eq!(store.load().unwrap(), Some(valid));
    }

    #[test]
    fn leftover_temp_file_beside_target_does_not_affect_load() {
        let scratch = Scratch::new("leftover-temp");
        let store = scratch.store();
        // Crash-shaped leftover: a save that died before rename.
        let leftover = scratch.0.join(".measurement.snapshot.tmp-999999-0");
        std::fs::write(&leftover, b"torn garbage").unwrap();

        // With no target yet, the leftover is not a snapshot: this
        // is still the distinct missing-file outcome.
        assert_eq!(store.load().unwrap(), None);

        let tracker = tuned_tracker();
        store.save_tracker(&tracker).unwrap();
        assert_eq!(store.load().unwrap(), Some(tracker.snapshot_state()));
        let mut restarted = MeasurementTracker::new();
        assert!(store.load_into(&mut restarted).unwrap());
        assert_eq!(restarted, tracker);
    }

    #[test]
    fn second_save_replaces_first_without_leftover_temp_files() {
        let scratch = Scratch::new("replace");
        let store = scratch.store();
        let empty = MeasurementTracker::new().snapshot_state();
        store.save(&empty).unwrap();
        assert_eq!(store.load().unwrap(), Some(empty));

        // Saving over an existing snapshot replaces it whole: the
        // loaded bytes are exactly the second snapshot, no torn
        // mix of old and new, and no temp file is left behind.
        let fuller = tuned_tracker().snapshot_state();
        assert_ne!(
            fuller.len(),
            MeasurementTracker::new().snapshot_state().len()
        );
        store.save(&fuller).unwrap();
        assert_eq!(store.load().unwrap(), Some(fuller));
        assert_eq!(
            std::fs::read(store.path()).unwrap(),
            store.load().unwrap().unwrap()
        );
        assert_eq!(scratch.file_names(), ["measurement.snapshot"]);
    }

    #[test]
    fn save_rejects_invalid_bytes_and_keeps_previous_snapshot() {
        let scratch = Scratch::new("reject");
        let store = scratch.store();
        let valid = tuned_tracker().snapshot_state();
        store.save(&valid).unwrap();

        assert!(matches!(
            store.save(b"garbage"),
            Err(MeasurementStoreError::Corrupt(_))
        ));
        assert_eq!(store.load().unwrap(), Some(valid));
        assert_eq!(scratch.file_names(), ["measurement.snapshot"]);
    }

    #[test]
    fn save_creates_parent_directory() {
        let scratch = Scratch::new("parent");
        let store =
            MeasurementSnapshotStore::new(scratch.0.join("state").join("measurement.snapshot"));
        let valid = tuned_tracker().snapshot_state();
        store.save(&valid).unwrap();
        assert_eq!(store.load().unwrap(), Some(valid));
    }
}
