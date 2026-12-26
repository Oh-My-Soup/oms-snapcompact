//! Deterministic smolscan session ledger (`SmolscanLedger`).
//!
//! Summarizes touched files, verification/build/commit shell commands with observed outcomes, and
//! recent tool errors across compacted cells using pure deterministic extraction.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::smolscan::cell::{
    SmolscanCell, SmolscanRecordKind, clip_chars, collapse_ws, first_nonempty_line,
};

/// Maximum read or modified files stored in a [`SmolscanLedger`].
pub const MAX_LISTED_FILES: usize = 80;

/// Maximum check/build/commit command outcomes retained in the ledger.
pub const MAX_LEDGER_CHECKS: usize = 10;

/// Maximum recent tool errors retained in the ledger.
pub const MAX_LEDGER_ERRORS: usize = 5;

/// Recorded shell verification, build, lint, or VCS command and its observed outcome line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LedgerCheckOutcome {
    pub turn_index: usize,
    pub command: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<String>,
}

/// Recorded tool error summary preserved inside the deterministic ledger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LedgerErrorNote {
    pub turn_index: usize,
    pub tool_name: String,
    pub summary: String,
}

/// Deterministic ledger extracted across compacted [`SmolscanCell`]s.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmolscanLedger {
    pub read_files: Vec<String>,
    pub modified_files: Vec<String>,
    pub checks: Vec<LedgerCheckOutcome>,
    pub recent_errors: Vec<LedgerErrorNote>,
}

impl SmolscanLedger {
    /// Extract a deterministic [`SmolscanLedger`] from chronological redacted `cells`.
    pub fn from_cells(cells: &[SmolscanCell]) -> Self {
        let mut read_ordered: Vec<String> = Vec::new();
        let mut read_seen: BTreeSet<String> = BTreeSet::new();
        let mut modified_ordered: Vec<String> = Vec::new();
        let mut modified_seen: BTreeSet<String> = BTreeSet::new();
        let mut checks: Vec<LedgerCheckOutcome> = Vec::new();
        let mut recent_errors: Vec<LedgerErrorNote> = Vec::new();

        for cell in cells {
            let records = &cell.records;
            for (rec_idx, rec) in records.iter().enumerate() {
                if rec.kind == SmolscanRecordKind::ToolCall {
                    if let Some(read_path) = &rec.read_path {
                        if read_seen.insert(read_path.clone()) {
                            read_ordered.push(read_path.clone());
                        }
                    }
                    for mod_path in &rec.modified_paths {
                        if modified_seen.insert(mod_path.clone()) {
                            modified_ordered.push(mod_path.clone());
                        }
                    }
                    if let Some(cmd) = &rec.bash_command {
                        let normalized_cmd = collapse_ws(cmd);
                        if is_check_command(&normalized_cmd) {
                            let outcome = records
                                .get(rec_idx.saturating_add(1))
                                .filter(|next| next.kind == SmolscanRecordKind::ToolResult)
                                .and_then(|next| extract_outcome_line(&next.text));
                            checks.push(LedgerCheckOutcome {
                                turn_index: cell.turn_index,
                                command: clip_chars(&normalized_cmd, 110),
                                outcome,
                            });
                        }
                    }
                } else if rec.kind == SmolscanRecordKind::ToolResult && rec.is_error {
                    let line = first_nonempty_line(&rec.text);
                    if !line.is_empty() {
                        recent_errors.push(LedgerErrorNote {
                            turn_index: cell.turn_index,
                            tool_name: rec.tool_name.clone().unwrap_or_else(|| "tool".to_owned()),
                            summary: clip_chars(&line, 150),
                        });
                    }
                }
            }
        }

        if read_ordered.len() > MAX_LISTED_FILES {
            let drop_count = read_ordered.len().saturating_sub(MAX_LISTED_FILES);
            read_ordered.drain(..drop_count);
        }
        if modified_ordered.len() > MAX_LISTED_FILES {
            modified_ordered.truncate(MAX_LISTED_FILES);
        }
        if checks.len() > MAX_LEDGER_CHECKS {
            let drop_count = checks.len().saturating_sub(MAX_LEDGER_CHECKS);
            checks.drain(..drop_count);
        }
        if recent_errors.len() > MAX_LEDGER_ERRORS {
            let drop_count = recent_errors.len().saturating_sub(MAX_LEDGER_ERRORS);
            recent_errors.drain(..drop_count);
        }

        Self {
            read_files: read_ordered,
            modified_files: modified_ordered,
            checks,
            recent_errors,
        }
    }

    /// Render this ledger as Markdown suitable for prepending to a marked compaction summary.
    pub fn render_markdown(&self) -> String {
        let mut lines = vec![
            "## Session Ledger".to_owned(),
            format!(
                "- **Modified files ({}):** {}",
                self.modified_files.len(),
                format_grouped_file_list(&self.modified_files)
            ),
        ];

        let recent_reads = if self.read_files.is_empty() {
            "(none)".to_owned()
        } else {
            let start = self.read_files.len().saturating_sub(40);
            self.read_files
                .iter()
                .skip(start)
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        };
        lines.push(format!(
            "- **Read files ({}, most recent):** {recent_reads}",
            self.read_files.len()
        ));

        if !self.checks.is_empty() {
            lines.push("- **Checks & commits:**".to_owned());
            for check in &self.checks {
                if let Some(outcome) = &check.outcome {
                    lines.push(format!(
                        "  - Turn #{}: `{}` -> {outcome}",
                        check.turn_index, check.command
                    ));
                } else {
                    lines.push(format!(
                        "  - Turn #{}: `{}`",
                        check.turn_index, check.command
                    ));
                }
            }
        }

        if !self.recent_errors.is_empty() {
            lines.push("- **Recent tool errors:**".to_owned());
            for err in &self.recent_errors {
                lines.push(format!(
                    "  - Turn #{} ({}): {}",
                    err.turn_index, err.tool_name, err.summary
                ));
            }
        }

        lines.join("\n")
    }
}

fn format_grouped_file_list(files: &[String]) -> String {
    if files.is_empty() {
        return "(none)".to_owned();
    }
    if files.len() <= 35 {
        return files.join(", ");
    }
    let mut by_dir: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for file in files {
        let (dir, name) = match file.rsplit_once('/') {
            Some((parent, leaf)) if !parent.is_empty() => (parent, leaf),
            _ => (".", file.as_str()),
        };
        by_dir.entry(dir).or_default().push(name);
    }
    by_dir
        .into_iter()
        .map(|(dir, names)| {
            if names.len() <= 5 {
                format!("{dir}/{{{}}}", names.join(","))
            } else {
                let prefix = names.iter().take(5).copied().collect::<Vec<_>>().join(",");
                let remaining = names.len().saturating_sub(5);
                format!("{dir}/{{{prefix},+{remaining}}}")
            }
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn is_check_command(cmd: &str) -> bool {
    const KEYWORDS: [&str; 9] = [
        "test", "check", "build", "bench", "lint", "commit", "push", "deploy", "release",
    ];
    cmd.split(|ch: char| !ch.is_ascii_alphanumeric())
        .any(|word| {
            let lower = word.to_ascii_lowercase();
            KEYWORDS.contains(&lower.as_str())
        })
}

fn extract_outcome_line(result_text: &str) -> Option<String> {
    const OUTCOME_KEYWORDS: [&str; 6] = [
        "passed",
        "failed",
        "error",
        "exit code",
        "commit",
        "checkout",
    ];
    let mut matched_last: Option<&str> = None;
    let mut first_line: Option<&str> = None;

    for line in result_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if first_line.is_none() {
            first_line = Some(trimmed);
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.contains("test result:") || OUTCOME_KEYWORDS.iter().any(|kw| lower.contains(kw)) {
            matched_last = Some(trimmed);
        }
    }

    let chosen = matched_last.or(first_line)?;
    Some(clip_chars(&collapse_ws(chosen), 140))
}
