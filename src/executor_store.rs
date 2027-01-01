//! Durable file store for the stage-1 copy executor snapshot
//! (fleetr-migrate#27).
//!
//! [`Stage1CopyExecutor`] is sans-IO: it serializes its dedupe state
//! to versioned bytes ([`Stage1CopyExecutor::snapshot_state`]) and
//! restores it all-or-nothing ([`Stage1CopyExecutor::restore_state`]),
//! but the bytes have to live somewhere across a restart or dedupe
//! restarts empty and only the target-divergence check prevents
//! overwriting a moved-on target. This module is that somewhere: a
//! single file holding exactly one snapshot, mirroring
//! fleetr-agent's `DedupeSnapshotStore` (fleetr-agent#65). The
//! integration shell picks the path and the save cadence; this crate
//! owns the format, so the store lives next to it.
//!
//! Durability: [`ExecutorSnapshotStore::save`] writes a temp file in
//! the same directory, fsyncs it, renames it over the target, then
//! fsyncs the directory (where the platform allows opening one), so
//! a crash leaves either the old snapshot or the new one, never a
//! torn mix. Rename within one directory is atomic on POSIX, which
//! is why the temp file is not in `$TMPDIR`. A crash-shaped leftover
//! temp file beside the target is ignored by
//! [`ExecutorSnapshotStore::load`]: only the target path is read.
//!
//! Corruption: `load` validates the bytes through the real restore
//! path before handing them back, so a torn, truncated, oversized or
//! bit-flipped file surfaces as [`ExecutorStoreError::Corrupt`] —
//! never a panic and never a silently empty restore. The accepted
//! file size is capped at [`MAX_EXECUTOR_SNAPSHOT_BYTES`], checked
//! from the file length before reading, and the read itself is
//! bounded to one byte past the cap, so a corrupt or hostile file
//! cannot force a large allocation. A missing file is a distinct
//! outcome ([`ExecutorSnapshotStore::load`] returns `Ok(None)`:
//! fresh start) from a corrupt one (operator-visible corruption).
//! A corrupt file is left in place rather than quarantined: the
//! next successful save atomically replaces it, so quarantine would
//! only accumulate dead files for an operator to clean up.

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::executor::{ExecutorSnapshotError, Stage1CopyExecutor, MAX_EXECUTOR_SNAPSHOT_BYTES};

/// Why saving or loading an executor snapshot failed.
#[derive(Debug)]
pub enum ExecutorStoreError {
    /// Filesystem failure (create/write/fsync/rename/read).
    Io(io::Error),
    /// The stored bytes are not a valid executor snapshot. The
    /// caller should log this and start with empty dedupe; the
    /// file is left in place and the next save replaces it.
    Corrupt(ExecutorSnapshotError),
}

impl std::fmt::Display for ExecutorStoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExecutorStoreError::Io(e) => {
                write!(f, "executor snapshot store I/O error: {e}")
            }
            ExecutorStoreError::Corrupt(e) => {
                write!(f, "stored executor snapshot is corrupt: {e}")
            }
        }
    }
}

impl std::error::Error for ExecutorStoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ExecutorStoreError::Io(e) => Some(e),
            ExecutorStoreError::Corrupt(e) => Some(e),
        }
    }
}

impl From<io::Error> for ExecutorStoreError {
    fn from(e: io::Error) -> Self {
        ExecutorStoreError::Io(e)
    }
}

impl From<ExecutorSnapshotError> for ExecutorStoreError {
    fn from(e: ExecutorSnapshotError) -> Self {
        ExecutorStoreError::Corrupt(e)
    }
}

/// One snapshot file on disk. Cheap to construct; holds only the
/// path, so the shell can keep one around or build it per call.
#[derive(Debug, Clone)]
pub struct ExecutorSnapshotStore {
    path: PathBuf,
}

impl ExecutorSnapshotStore {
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
    pub fn save(&self, bytes: &[u8]) -> Result<(), ExecutorStoreError> {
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
    /// corrupt file is [`ExecutorStoreError::Corrupt`], left in
    /// place for the next save to replace.
    pub fn load(&self) -> Result<Option<Vec<u8>>, ExecutorStoreError> {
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
            if len > MAX_EXECUTOR_SNAPSHOT_BYTES as u64 {
                return Err(ExecutorSnapshotError::TooLarge {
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
            .take(MAX_EXECUTOR_SNAPSHOT_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        validate(&bytes)?;
        Ok(Some(bytes))
    }

    /// Snapshot `executor`'s dedupe state and save it; see
    /// [`save`](Self::save).
    pub fn save_executor(&self, executor: &Stage1CopyExecutor) -> Result<(), ExecutorStoreError> {
        self.save(&executor.snapshot_state())
    }

    /// Load the stored snapshot into `executor`. Returns `false`
    /// when no snapshot exists yet (executor untouched, dedupe
    /// starts empty) and `true` when one was restored. On a
    /// corrupt file the executor is untouched, so the caller can
    /// log the error and start empty.
    pub fn load_into(&self, executor: &mut Stage1CopyExecutor) -> Result<bool, ExecutorStoreError> {
        match self.load()? {
            None => Ok(false),
            Some(bytes) => {
                // `load` already validated through this same path,
                // so this cannot fail; map it anyway rather than
                // unwrapping.
                executor.restore_state(&bytes)?;
                Ok(true)
            }
        }
    }
}

/// Validate snapshot bytes through the real restore path (into a
/// scratch executor), so store validation can never drift from
/// what restore accepts.
fn validate(bytes: &[u8]) -> Result<(), ExecutorSnapshotError> {
    Stage1CopyExecutor::new().restore_state(bytes)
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
        .unwrap_or_else(|| "executor-snapshot".to_string());
    parent_dir(path).join(format!(".{name}.tmp-{}-{n}", std::process::id()))
}

fn write_and_rename(
    tmp: &Path,
    target: &Path,
    bytes: &[u8],
    dir: &Path,
) -> Result<(), ExecutorStoreError> {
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
    use crate::executor::CopyDisposition;
    use crate::migration::Stage1Command;
    use fleetr_volume::extent::{ExtentStore, MemBackend};

    /// A unique scratch directory, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "fleetr-migrate-executor-store-{}-{name}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn store(&self) -> ExecutorSnapshotStore {
            ExecutorSnapshotStore::new(self.0.join("executor.snapshot"))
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

    fn store() -> ExtentStore<MemBackend> {
        ExtentStore::with_extent_size(MemBackend::new(), 8).unwrap()
    }

    /// An executor that has completed pre-copy round 1 (copied
    /// generation 1), with its source and target.
    fn executor_with_completed_round() -> (
        Stage1CopyExecutor,
        ExtentStore<MemBackend>,
        ExtentStore<MemBackend>,
    ) {
        let mut source = store();
        source.write(0, &[1; 8]).unwrap(); // generation 1
        let mut target = store();
        let mut executor = Stage1CopyExecutor::new();
        let outcome = executor
            .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap();
        assert_eq!(outcome.disposition, CopyDisposition::Applied);
        (executor, source, target)
    }

    #[test]
    fn save_load_round_trip_restores_dedupe_after_restart() {
        let scratch = Scratch::new("round-trip");
        let store = scratch.store();
        let (executor, source, mut target) = executor_with_completed_round();
        store.save_executor(&executor).unwrap();

        // Simulated restart: a fresh executor that only sees the
        // file must dedupe the re-delivered completed step, even
        // over a target that has since gone live.
        let mut restarted = Stage1CopyExecutor::new();
        assert!(store.load_into(&mut restarted).unwrap());
        assert_eq!(restarted.copied_generation(), 1);
        target.write(0, &[7; 8]).unwrap();
        let outcome = restarted
            .execute_batched(Stage1Command::CopyDelta { round: 1 }, &source, &mut target)
            .unwrap();
        assert_eq!(outcome.disposition, CopyDisposition::Duplicate);
        assert_eq!(outcome.copied_extents, 0);
        assert_eq!(target.read(0, 8).unwrap(), vec![7; 8]);

        // The raw bytes round-trip too.
        assert_eq!(store.load().unwrap(), Some(executor.snapshot_state()));
    }

    #[test]
    fn missing_file_loads_as_none_and_leaves_executor_untouched() {
        let scratch = Scratch::new("missing");
        let store = scratch.store();
        assert_eq!(store.load().unwrap(), None);
        let mut executor = Stage1CopyExecutor::new();
        assert!(!store.load_into(&mut executor).unwrap());
        assert_eq!(executor.copied_generation(), 0);
        assert_eq!(
            executor.snapshot_state(),
            Stage1CopyExecutor::new().snapshot_state()
        );
    }

    #[test]
    fn corrupt_files_error_and_are_left_untouched() {
        let scratch = Scratch::new("corrupt");
        let store = scratch.store();
        let (executor, _, _) = executor_with_completed_round();
        let valid = executor.snapshot_state();

        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 0xFF;
        let mut bad_flags = valid.clone();
        bad_flags[5] |= 0x80; // reserved flag bit
        for (name, bytes, expected) in [
            ("empty", Vec::new(), ExecutorSnapshotError::BadMagic),
            (
                "garbage",
                b"not a snapshot at all".to_vec(),
                ExecutorSnapshotError::BadMagic,
            ),
            (
                "bit-flipped magic",
                bad_magic,
                ExecutorSnapshotError::BadMagic,
            ),
            (
                "bit-flipped flags",
                bad_flags,
                ExecutorSnapshotError::InvalidFlags(0x80),
            ),
            (
                "truncated",
                valid[..valid.len() - 1].to_vec(),
                ExecutorSnapshotError::Truncated,
            ),
            (
                "oversized",
                vec![0u8; MAX_EXECUTOR_SNAPSHOT_BYTES + 1],
                ExecutorSnapshotError::TooLarge {
                    len: MAX_EXECUTOR_SNAPSHOT_BYTES + 1,
                },
            ),
        ] {
            std::fs::write(store.path(), &bytes).unwrap();
            match store.load() {
                Err(ExecutorStoreError::Corrupt(e)) => {
                    assert_eq!(e, expected, "{name}")
                }
                other => panic!("{name}: expected Corrupt, got {other:?}"),
            }
            // load_into must not partially apply anything: the
            // executor stays at the empty state, never a silently
            // empty restore reported as success.
            let mut restarted = Stage1CopyExecutor::new();
            assert!(
                matches!(
                    store.load_into(&mut restarted),
                    Err(ExecutorStoreError::Corrupt(_))
                ),
                "{name}"
            );
            assert_eq!(
                restarted.snapshot_state(),
                Stage1CopyExecutor::new().snapshot_state(),
                "{name}"
            );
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
        let leftover = scratch.0.join(".executor.snapshot.tmp-999999-0");
        std::fs::write(&leftover, b"torn garbage").unwrap();

        // With no target yet, the leftover is not a snapshot: this
        // is still the distinct missing-file outcome.
        assert_eq!(store.load().unwrap(), None);

        let (executor, _, _) = executor_with_completed_round();
        store.save_executor(&executor).unwrap();
        assert_eq!(store.load().unwrap(), Some(executor.snapshot_state()));
        let mut restarted = Stage1CopyExecutor::new();
        assert!(store.load_into(&mut restarted).unwrap());
        assert_eq!(restarted.copied_generation(), 1);
    }

    #[test]
    fn second_save_replaces_first_without_leftover_temp_files() {
        let scratch = Scratch::new("replace");
        let store = scratch.store();
        let empty = Stage1CopyExecutor::new().snapshot_state();
        store.save(&empty).unwrap();
        assert_eq!(store.load().unwrap(), Some(empty));

        let (executor, _, _) = executor_with_completed_round();
        let fuller = executor.snapshot_state();
        store.save(&fuller).unwrap();
        assert_eq!(store.load().unwrap(), Some(fuller));
        assert_eq!(scratch.file_names(), ["executor.snapshot"]);
    }

    #[test]
    fn save_rejects_invalid_bytes_and_keeps_previous_snapshot() {
        let scratch = Scratch::new("reject");
        let store = scratch.store();
        let (executor, _, _) = executor_with_completed_round();
        let valid = executor.snapshot_state();
        store.save(&valid).unwrap();

        assert!(matches!(
            store.save(b"garbage"),
            Err(ExecutorStoreError::Corrupt(_))
        ));
        assert_eq!(store.load().unwrap(), Some(valid));
        assert_eq!(scratch.file_names(), ["executor.snapshot"]);
    }

    #[test]
    fn save_creates_parent_directory() {
        let scratch = Scratch::new("parent");
        let store = ExecutorSnapshotStore::new(scratch.0.join("state").join("executor.snapshot"));
        let valid = Stage1CopyExecutor::new().snapshot_state();
        store.save(&valid).unwrap();
        assert_eq!(store.load().unwrap(), Some(valid));
    }
}
