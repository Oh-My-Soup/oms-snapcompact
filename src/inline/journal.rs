//! Atomic, owner-private, bounded NDJSON token-savings journal (`SavingsJournal`, `SavingsEntry`).
//!
//! Persists one record per unique `(session_id, tool_call_id)` pair using
//! `oms_platform_user::private::replace_file` (`0600` private permissions, flush + atomic rename,
//! symlink refusal) and enforces hard entry-count and byte-size ceilings (`CS-37`, `CS-49`).

use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{ErrorKind, Read},
    path::{Path, PathBuf},
};

use oms_platform_fs_safe::{WorkspaceBoundary, check_path_text};
use oms_platform_user::private::{create_trusted_dir, replace_file};
use oms_sdk::{Clock, sanitize_terminal_text};
use serde::{Deserialize, Serialize};

use crate::error::SnapcompactError;

/// Default maximum number of deduplicated entries retained in a [`SavingsJournal`].
pub const DEFAULT_MAX_JOURNAL_ENTRIES: usize = 4_096;

/// Hard upper bound on configured journal entries (`CS-37`).
pub const MAX_JOURNAL_ENTRIES_LIMIT: usize = 65_536;

/// Default maximum persisted file size of a [`SavingsJournal`] (`2 MiB`, `CS-37`).
pub const DEFAULT_MAX_JOURNAL_BYTES: usize = 2 * 1024 * 1024;

/// Hard upper bound on persisted [`SavingsJournal`] file size (`8 MiB`, `CS-37`).
pub const MAX_JOURNAL_BYTES_LIMIT: usize = 8 * 1024 * 1024;

/// One deduplicated token-savings entry recorded when a tool result is swapped for PNG frames.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavingsEntry {
    /// Unix epoch milliseconds when the swap was applied.
    pub timestamp_ms: u64,
    /// Stable session identifier or session path key.
    pub session_id: String,
    /// Model provider identifier (e.g. `"anthropic"`, `"openai"`, `"google"`).
    pub provider: String,
    /// Model identifier that consumed the frames.
    pub model: String,
    /// Logical or native tool call identifier (deduped per `session_id`).
    pub tool_call_id: String,
    /// Net tokens kept off the wire (`text_tokens - frame_tokens`, strictly > 0).
    pub saved_tokens: u64,
    /// Number of PNG frames rendered for this tool result.
    pub frame_count: usize,
}

/// Retention bounds for [`SavingsJournal`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavingsJournalConfig {
    /// Maximum deduplicated entries kept in the journal (`1..=MAX_JOURNAL_ENTRIES_LIMIT`).
    pub max_entries: usize,
    /// Maximum persisted file size in bytes (`256..=MAX_JOURNAL_BYTES_LIMIT`).
    pub max_bytes: usize,
}

impl Default for SavingsJournalConfig {
    fn default() -> Self {
        Self {
            max_entries: DEFAULT_MAX_JOURNAL_ENTRIES,
            max_bytes: DEFAULT_MAX_JOURNAL_BYTES,
        }
    }
}

impl SavingsJournalConfig {
    /// Validate retention limits fail-closed prior to file I/O (`CS-37`).
    pub fn validate(&self) -> Result<(), SnapcompactError> {
        if self.max_entries == 0 || self.max_entries > MAX_JOURNAL_ENTRIES_LIMIT {
            return Err(SnapcompactError::InvalidConfig {
                field: "max_entries",
                reason: format!(
                    "must be within 1..={MAX_JOURNAL_ENTRIES_LIMIT}, got {}",
                    self.max_entries
                ),
            });
        }
        if self.max_bytes < 256 || self.max_bytes > MAX_JOURNAL_BYTES_LIMIT {
            return Err(SnapcompactError::InvalidConfig {
                field: "max_bytes",
                reason: format!(
                    "must be within 256..={MAX_JOURNAL_BYTES_LIMIT}, got {}",
                    self.max_bytes
                ),
            });
        }
        Ok(())
    }
}

/// Aggregated savings statistics across all deduplicated entries in a [`SavingsJournal`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavingsSummary {
    pub unique_entries: usize,
    pub total_saved_tokens: u64,
    pub total_frames: usize,
}

/// Bounded, deduplicated, owner-private NDJSON journal of inline `SnapCompact` token savings.
#[derive(Debug, Clone)]
pub struct SavingsJournal {
    path: PathBuf,
    config: SavingsJournalConfig,
    entries: Vec<SavingsEntry>,
    seen_keys: BTreeSet<(String, String)>,
    persisted_bytes: usize,
}

impl SavingsJournal {
    /// Open or initialize a private [`SavingsJournal`] at `path`.
    ///
    /// Rejects symlinks and files exceeding `config.max_bytes` prior to parsing (`CS-37`, `CS-49`).
    pub fn open(path: PathBuf, config: SavingsJournalConfig) -> Result<Self, SnapcompactError> {
        config.validate()?;
        if path.as_os_str().is_empty() {
            return Err(SnapcompactError::InvalidConfig {
                field: "journal_path",
                reason: "path must not be empty".to_owned(),
            });
        }

        let loaded = load_existing_journal(&path, &config)?;
        Ok(Self {
            path,
            config,
            entries: loaded.entries,
            seen_keys: loaded.seen_keys,
            persisted_bytes: loaded.persisted_bytes,
        })
    }

    /// Open or initialize a private [`SavingsJournal`] strictly confined inside a
    /// [`WorkspaceBoundary`] (`CS-48`).
    pub fn open_confined(
        boundary: &WorkspaceBoundary,
        relative_path: &str,
        config: SavingsJournalConfig,
    ) -> Result<Self, SnapcompactError> {
        check_path_text(relative_path)
            .map_err(|err| SnapcompactError::PathConfinement(err.to_string()))?;
        let contained = boundary
            .resolve(Path::new(relative_path))
            .map_err(|err| SnapcompactError::PathConfinement(err.to_string()))?;
        Self::open(contained.absolute, config)
    }

    /// Record a single [`SavingsEntry`], deduplicating by `(session_id, tool_call_id)` and
    /// atomically persisting the bounded journal via `oms_platform_user::private::replace_file`.
    ///
    /// Returns `Ok(true)` if the entry was newly added, or `Ok(false)` if skipped (duplicate key,
    /// empty session/tool ID, or `saved_tokens == 0`).
    pub fn record_entry(&mut self, entry: SavingsEntry) -> Result<bool, SnapcompactError> {
        let recorded = self.record_batch(&[entry])?;
        Ok(recorded > 0)
    }

    /// Record a batch of [`SavingsEntry`] items in a single atomic `replace_file` commit.
    pub fn record_batch(&mut self, batch: &[SavingsEntry]) -> Result<usize, SnapcompactError> {
        let mut added: usize = 0;
        let mut staged = self.entries.clone();
        let mut staged_keys = self.seen_keys.clone();

        for raw_entry in batch {
            let entry = sanitize_entry(raw_entry);
            if entry.saved_tokens == 0
                || entry.session_id.is_empty()
                || entry.tool_call_id.is_empty()
            {
                continue;
            }
            let dedup_key = (entry.session_id.clone(), entry.tool_call_id.clone());
            if staged_keys.contains(&dedup_key) {
                continue;
            }
            staged_keys.insert(dedup_key);
            staged.push(entry);
            added = added.saturating_add(1);
        }

        if added == 0 {
            return Ok(0);
        }

        let (bounded_entries, encoded_bytes) = encode_bounded_ndjson(staged, &self.config)?;
        persist_private_atomic(&self.path, &encoded_bytes)?;

        let mut new_keys = BTreeSet::new();
        for entry in &bounded_entries {
            new_keys.insert((entry.session_id.clone(), entry.tool_call_id.clone()));
        }
        self.entries = bounded_entries;
        self.seen_keys = new_keys;
        self.persisted_bytes = encoded_bytes.len();

        Ok(added)
    }

    /// Record one savings entry stamped with `clock.now_unix_ms()`.
    pub fn record_with_clock(
        &mut self,
        clock: &dyn Clock,
        mut entry: SavingsEntry,
    ) -> Result<bool, SnapcompactError> {
        entry.timestamp_ms = clock.now_unix_ms();
        self.record_entry(entry)
    }

    /// Borrow all currently retained deduplicated entries in chronological order.
    pub fn entries(&self) -> &[SavingsEntry] {
        &self.entries
    }

    /// Compute cumulative token and frame savings across retained entries.
    pub fn summary(&self) -> SavingsSummary {
        let mut total_saved_tokens: u64 = 0;
        let mut total_frames: usize = 0;
        for entry in &self.entries {
            total_saved_tokens = total_saved_tokens.saturating_add(entry.saved_tokens);
            total_frames = total_frames.saturating_add(entry.frame_count);
        }
        SavingsSummary {
            unique_entries: self.entries.len(),
            total_saved_tokens,
            total_frames,
        }
    }

    /// Path of the persisted journal file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Size in bytes of the most recently loaded or persisted journal file.
    pub const fn persisted_bytes(&self) -> usize {
        self.persisted_bytes
    }

    /// Configured journal bounds.
    pub const fn config(&self) -> &SavingsJournalConfig {
        &self.config
    }
}

fn sanitize_entry(entry: &SavingsEntry) -> SavingsEntry {
    SavingsEntry {
        timestamp_ms: entry.timestamp_ms,
        session_id: sanitize_terminal_text(entry.session_id.trim())
            .trim()
            .to_owned(),
        provider: sanitize_terminal_text(entry.provider.trim())
            .trim()
            .to_owned(),
        model: sanitize_terminal_text(entry.model.trim()).trim().to_owned(),
        tool_call_id: sanitize_terminal_text(entry.tool_call_id.trim())
            .trim()
            .to_owned(),
        saved_tokens: entry.saved_tokens,
        frame_count: entry.frame_count,
    }
}

struct LoadedJournal {
    entries: Vec<SavingsEntry>,
    seen_keys: BTreeSet<(String, String)>,
    persisted_bytes: usize,
}

fn load_existing_journal(
    path: &Path,
    config: &SavingsJournalConfig,
) -> Result<LoadedJournal, SnapcompactError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return Ok(LoadedJournal {
                entries: Vec::new(),
                seen_keys: BTreeSet::new(),
                persisted_bytes: 0,
            });
        }
        Err(err) => {
            return Err(SnapcompactError::JournalIo {
                operation: "stat",
                reason: err.to_string(),
            });
        }
    };

    if meta.file_type().is_symlink() {
        return Err(SnapcompactError::PathConfinement(
            "savings journal path must not be a symlink".to_owned(),
        ));
    }
    if !meta.file_type().is_file() {
        return Err(SnapcompactError::JournalIo {
            operation: "open",
            reason: "savings journal path is not a regular file".to_owned(),
        });
    }

    let max_bytes_u64 = u64::try_from(config.max_bytes).unwrap_or(u64::MAX);
    if meta.len() > max_bytes_u64 {
        let actual = usize::try_from(meta.len()).unwrap_or(usize::MAX);
        return Err(SnapcompactError::JournalLimitExceeded {
            actual,
            max: config.max_bytes,
        });
    }

    let file = File::open(path).map_err(|err| SnapcompactError::JournalIo {
        operation: "open",
        reason: err.to_string(),
    })?;
    let read_limit = max_bytes_u64.saturating_add(1);
    let mut raw = Vec::new();
    file.take(read_limit)
        .read_to_end(&mut raw)
        .map_err(|err| SnapcompactError::JournalIo {
            operation: "read",
            reason: err.to_string(),
        })?;
    if raw.len() > config.max_bytes {
        return Err(SnapcompactError::JournalLimitExceeded {
            actual: raw.len(),
            max: config.max_bytes,
        });
    }

    let text = String::from_utf8(raw).map_err(|err| SnapcompactError::JournalCorrupted {
        line: 1,
        reason: format!("invalid UTF-8: {err}"),
    })?;
    let persisted_bytes = text.len();

    let mut entries = Vec::new();
    let mut seen_keys = BTreeSet::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: SavingsEntry =
            serde_json::from_str(trimmed).map_err(|err| SnapcompactError::JournalCorrupted {
                line: idx.saturating_add(1),
                reason: err.to_string(),
            })?;
        let sanitized = sanitize_entry(&parsed);
        if sanitized.session_id.is_empty() || sanitized.tool_call_id.is_empty() {
            return Err(SnapcompactError::JournalCorrupted {
                line: idx.saturating_add(1),
                reason: "empty session_id or tool_call_id after sanitization".to_owned(),
            });
        }
        if sanitized.saved_tokens == 0 {
            continue;
        }
        let key = (sanitized.session_id.clone(), sanitized.tool_call_id.clone());
        if seen_keys.insert(key) {
            entries.push(sanitized);
        }
    }

    if entries.len() > config.max_entries {
        let drop_count = entries.len().saturating_sub(config.max_entries);
        entries.drain(..drop_count);
        seen_keys.clear();
        for entry in &entries {
            seen_keys.insert((entry.session_id.clone(), entry.tool_call_id.clone()));
        }
    }

    Ok(LoadedJournal {
        entries,
        seen_keys,
        persisted_bytes,
    })
}

fn encode_bounded_ndjson(
    mut entries: Vec<SavingsEntry>,
    config: &SavingsJournalConfig,
) -> Result<(Vec<SavingsEntry>, Vec<u8>), SnapcompactError> {
    if entries.len() > config.max_entries {
        let drop_count = entries.len().saturating_sub(config.max_entries);
        entries.drain(..drop_count);
    }

    let mut serialized_lines: Vec<String> = Vec::with_capacity(entries.len());
    let mut total_bytes: usize = 0;
    for entry in &entries {
        let mut line = serde_json::to_string(entry).map_err(|err| SnapcompactError::JournalIo {
            operation: "serialize",
            reason: err.to_string(),
        })?;
        line.push('\n');
        if line.len() > config.max_bytes {
            return Err(SnapcompactError::JournalLimitExceeded {
                actual: line.len(),
                max: config.max_bytes,
            });
        }
        total_bytes =
            total_bytes
                .checked_add(line.len())
                .ok_or(SnapcompactError::ArithmeticOverflow {
                    context: "savings journal total bytes",
                })?;
        serialized_lines.push(line);
    }

    // Evict oldest entries first so the newest savings stay persisted within `max_bytes`,
    // never wiping the final entry (already verified `<= config.max_bytes` above).
    let max_evict = serialized_lines.len().saturating_sub(1);
    let mut start_idx: usize = 0;
    while total_bytes > config.max_bytes && start_idx < max_evict {
        if let Some(dropped) = serialized_lines.get(start_idx) {
            total_bytes = total_bytes.saturating_sub(dropped.len());
        }
        start_idx = start_idx.saturating_add(1);
    }
    if total_bytes > config.max_bytes {
        return Err(SnapcompactError::JournalLimitExceeded {
            actual: total_bytes,
            max: config.max_bytes,
        });
    }
    if start_idx > 0 {
        entries.drain(..start_idx);
        serialized_lines.drain(..start_idx);
    }

    let mut bytes = Vec::with_capacity(total_bytes);
    for line in &serialized_lines {
        bytes.extend_from_slice(line.as_bytes());
    }
    Ok((entries, bytes))
}

fn persist_private_atomic(path: &Path, content: &[u8]) -> Result<(), SnapcompactError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            create_trusted_dir(parent).map_err(|err| SnapcompactError::JournalIo {
                operation: "create_trusted_dir",
                reason: err.to_string(),
            })?;
        }
    }
    replace_file(path, content).map_err(|err| SnapcompactError::JournalIo {
        operation: "replace_file",
        reason: err.to_string(),
    })
}
