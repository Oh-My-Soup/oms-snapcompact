//! Smolscan transcript cell model, deterministic anchor mining, and line-protocol mark parser.
//!
//! Splits redacted conversation turns into bounded cells (`<= MAX_SMOLSCAN_CELLS`), extracts
//! deterministic anchors (tools, touched files, commands, metrics, identifiers, errors), and
//! parses `@smol` keep/note lines without panicking or splitting `(ToolCall, ToolResult)` pairs.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::SnapcompactError;

/// Hard pre-allocation bound on cells produced during one smolscan pass (`CS-37`).
pub const MAX_SMOLSCAN_CELLS: usize = 512;

/// Default character threshold separating open whole-turn cells from split dialogue/tools cells.
pub const DEFAULT_OPEN_CELL_CHARS: usize = 10_000;

/// Character threshold above which large tool runs halve into two cells at call/result boundaries.
pub const DEFAULT_SPLIT_TOOLS_CHARS: usize = 240_000;

/// Minimum tool records required before halving a large tool cell.
pub const SPLIT_TOOLS_MIN_RECORDS: usize = 20;

/// Hard character limit per rewritten cell note.
pub const MAX_NOTE_CHARS: usize = 1_600;

/// Length of Crockford base32 cell keys.
pub const CELL_KEY_LEN: usize = 6;

const KEY_ALPHABET: &[u8; 32] = b"0123456789abcdefghjkmnpqrstvwxyz";

/// Granularity classification of a [`SmolscanCell`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmolscanCellKind {
    Turn,
    Dialogue,
    Tools,
}

impl SmolscanCellKind {
    /// Canonical lowercase label rendered in `<cell kind="...">` tags.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Turn => "turn",
            Self::Dialogue => "dialogue",
            Self::Tools => "tools",
        }
    }
}

/// Flattened transcript item kind inside a [`SmolscanCell`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmolscanRecordKind {
    User,
    Assistant,
    ToolCall,
    ToolResult,
}

/// One redacted, terminal-sanitized transcript record inside a [`SmolscanCell`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmolscanRecord {
    pub entry_id: u64,
    pub exchange_group_id: u64,
    pub kind: SmolscanRecordKind,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logical_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_path: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modified_paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bash_command: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args_summary: Option<String>,
    pub is_error: bool,
    pub char_count: usize,
}

/// Deterministic facts extracted from a cell's records for collapsed prompts and ranking.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellAnchors {
    pub tool_summary: String,
    pub modified_files: Vec<String>,
    pub read_files: Vec<String>,
    pub mentioned_paths: Vec<String>,
    pub commands: Vec<String>,
    pub metrics: Vec<String>,
    pub identifiers: Vec<String>,
    pub errors: Vec<String>,
}

/// One markable unit shown to a [`crate::smolscan::SmolscanSelectorPort`] or ranked locally.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmolscanCell {
    /// 1-based chronological cell index.
    pub id: usize,
    /// Collision-free 6-character Crockford base32 cell key.
    pub key: String,
    /// Chronological user turn index (`0` for pre-user preamble).
    pub turn_index: usize,
    /// Cell granularity (`Turn`, `Dialogue`, or `Tools`).
    pub kind: SmolscanCellKind,
    /// Canonical message entry IDs covered by this cell.
    pub entry_ids: Vec<u64>,
    /// Non-zero atomic exchange group IDs covered by this cell.
    pub exchange_group_ids: Vec<u64>,
    /// Redacted transcript records inside this cell.
    pub records: Vec<SmolscanRecord>,
    /// Total character volume across `records`.
    pub char_count: usize,
    /// Conservative integer token estimate (`ceil(char_count * 2 / 7)`).
    pub estimated_tokens: u64,
    /// `true` when `char_count > open_cell_chars` and the selector sees extracted anchors.
    pub collapsed: bool,
    /// Deterministic anchors mined from `records`.
    pub anchors: CellAnchors,
}

impl SmolscanCell {
    /// Render this cell into its `<cell id="..." turn="..." kind="..." tok="...">` prompt view.
    pub fn render_for_selector(&self, open_char_cap: usize) -> String {
        let header = format!(
            "<cell id=\"{}\" turn=\"{}\" kind=\"{}\" tok=\"{}\">",
            self.key,
            self.turn_index,
            self.kind.as_str(),
            self.estimated_tokens
        );
        if !self.collapsed {
            let mut lines = Vec::with_capacity(self.records.len());
            for rec in &self.records {
                match rec.kind {
                    SmolscanRecordKind::User => lines.push(format!("U: {}", rec.text)),
                    SmolscanRecordKind::Assistant => lines.push(format!("A: {}", rec.text.trim())),
                    SmolscanRecordKind::ToolCall => lines.push(format_call_line(rec, 220)),
                    SmolscanRecordKind::ToolResult => {
                        let err_tag = if rec.is_error { " ERR" } else { "" };
                        let tool_label = rec.tool_name.as_deref().unwrap_or("tool");
                        lines.push(format!(
                            "R({tool_label}{err_tag}): {}",
                            head_tail_chars(&rec.text, 1_700, 65)
                        ));
                    }
                }
            }
            let joined = lines.join("\n");
            let body = head_tail_chars(&joined, open_char_cap, 58);
            return format!("{header}\n{body}\n</cell>");
        }

        if self.kind != SmolscanCellKind::Tools {
            let joined = self
                .records
                .iter()
                .map(|rec| {
                    let prefix = if rec.kind == SmolscanRecordKind::User {
                        "U"
                    } else {
                        "A"
                    };
                    format!("{prefix}: {}", rec.text)
                })
                .collect::<Vec<_>>()
                .join("\n");
            return format!(
                "{header}\n[COLLAPSED DIALOGUE]\n{}\n</cell>",
                head_tail_chars(&joined, 6_400, 56)
            );
        }

        let call_count = self
            .records
            .iter()
            .filter(|rec| rec.kind == SmolscanRecordKind::ToolCall)
            .count();
        let anchors = &self.anchors;
        let mut lines = vec![format!(
            "[COLLAPSED TOOLS - {call_count} calls: {}]",
            anchors.tool_summary
        )];
        if !anchors.modified_files.is_empty() {
            lines.push(format!(
                "Modified: {}",
                join_prefix(&anchors.modified_files, 20, ", ")
            ));
        }
        if !anchors.read_files.is_empty() {
            lines.push(format!(
                "Read: {}",
                join_prefix(&anchors.read_files, 16, ", ")
            ));
        }
        if !anchors.mentioned_paths.is_empty() {
            lines.push(format!(
                "Paths in output: {}",
                join_prefix(&anchors.mentioned_paths, 12, ", ")
            ));
        }
        if !anchors.commands.is_empty() {
            lines.push(format!(
                "Commands: {}",
                join_prefix(&anchors.commands, 5, " ; ")
            ));
        }
        if !anchors.metrics.is_empty() {
            lines.push(format!("Numbers: {}", anchors.metrics.join(", ")));
        }
        if !anchors.identifiers.is_empty() {
            lines.push(format!("Flags/IDs: {}", anchors.identifiers.join(", ")));
        }
        if !anchors.errors.is_empty() {
            lines.push(format!("Errors: {}", anchors.errors.join(" | ")));
        }
        format!("{header}\n{}\n</cell>", lines.join("\n"))
    }
}

/// Selector decision for one cell: `note: None` keeps verbatim, `note: Some(..)` replaces with a
/// dense factual note.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmolscanMark {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Grouped chronological user turn prior to cell splitting.
#[derive(Debug, Clone)]
pub(crate) struct SmolscanTurn {
    pub turn_index: usize,
    pub records: Vec<SmolscanRecord>,
    pub char_count: usize,
}

/// Split chronological turns into bounded [`SmolscanCell`]s without ever splitting a
/// `(ToolCall, ToolResult)` pair across cells (`CS-37`, `CS-41`).
pub(crate) fn build_cells_from_turns(
    turns: &[SmolscanTurn],
    open_cell_chars: usize,
    max_cells: usize,
    key_seed: u64,
) -> Result<Vec<SmolscanCell>, SnapcompactError> {
    if max_cells == 0 || max_cells > MAX_SMOLSCAN_CELLS {
        return Err(SnapcompactError::CellLimitExceeded {
            actual: max_cells,
            max: MAX_SMOLSCAN_CELLS,
        });
    }

    let mut cells = Vec::new();
    let mut used_keys = BTreeSet::new();
    let mut prng_state = key_seed ^ 0x9E37_79B9_7F4A_7C15;

    let mut push_cell = |turn_index: usize,
                         kind: SmolscanCellKind,
                         records: Vec<SmolscanRecord>|
     -> Result<(), SnapcompactError> {
        if cells.len() >= max_cells {
            return Err(SnapcompactError::CellLimitExceeded {
                actual: cells.len().saturating_add(1),
                max: max_cells,
            });
        }
        let char_count = records
            .iter()
            .fold(0usize, |acc, rec| acc.saturating_add(rec.char_count));
        let entry_ids = collect_unique_entry_ids(&records);
        let exchange_group_ids = collect_unique_group_ids(&records);
        let anchors = mine_anchors(&records);
        let id = cells.len().saturating_add(1);
        let key = next_cell_key(&mut prng_state, &mut used_keys);
        let estimated_tokens = estimate_tokens_from_chars(char_count);
        cells.push(SmolscanCell {
            id,
            key,
            turn_index,
            kind,
            entry_ids,
            exchange_group_ids,
            records,
            char_count,
            estimated_tokens,
            collapsed: char_count > open_cell_chars,
            anchors,
        });
        Ok(())
    };

    for turn in turns {
        if turn.char_count <= open_cell_chars {
            push_cell(
                turn.turn_index,
                SmolscanCellKind::Turn,
                turn.records.clone(),
            )?;
            continue;
        }
        let dialogue: Vec<SmolscanRecord> = turn
            .records
            .iter()
            .filter(|rec| {
                matches!(
                    rec.kind,
                    SmolscanRecordKind::User | SmolscanRecordKind::Assistant
                )
            })
            .cloned()
            .collect();
        let tools: Vec<SmolscanRecord> = turn
            .records
            .iter()
            .filter(|rec| {
                matches!(
                    rec.kind,
                    SmolscanRecordKind::ToolCall | SmolscanRecordKind::ToolResult
                )
            })
            .cloned()
            .collect();

        if !dialogue.is_empty() {
            push_cell(turn.turn_index, SmolscanCellKind::Dialogue, dialogue)?;
        }
        if tools.is_empty() {
            continue;
        }

        let tools_chars = tools
            .iter()
            .fold(0usize, |acc, rec| acc.saturating_add(rec.char_count));
        if tools_chars > DEFAULT_SPLIT_TOOLS_CHARS && tools.len() >= SPLIT_TOOLS_MIN_RECORDS {
            let split_idx = choose_atomic_tool_split(&tools);
            let first_half = tools.iter().take(split_idx).cloned().collect::<Vec<_>>();
            let second_half = tools.iter().skip(split_idx).cloned().collect::<Vec<_>>();
            if !first_half.is_empty() {
                push_cell(turn.turn_index, SmolscanCellKind::Tools, first_half)?;
            }
            if !second_half.is_empty() {
                push_cell(turn.turn_index, SmolscanCellKind::Tools, second_half)?;
            }
        } else {
            push_cell(turn.turn_index, SmolscanCellKind::Tools, tools)?;
        }
    }

    Ok(cells)
}

/// Choose a split index near the midpoint of `tools` that never separates two records sharing a
/// non-zero `exchange_group_id` or `logical_call_id`.
fn choose_atomic_tool_split(tools: &[SmolscanRecord]) -> usize {
    let target = tools.len().checked_div(2).unwrap_or(0);
    for candidate in target..tools.len() {
        if !splits_tool_pair(tools, candidate) {
            return candidate;
        }
    }
    for candidate in (1..target).rev() {
        if !splits_tool_pair(tools, candidate) {
            return candidate;
        }
    }
    tools.len()
}

fn splits_tool_pair(tools: &[SmolscanRecord], split_idx: usize) -> bool {
    if split_idx == 0 || split_idx >= tools.len() {
        return false;
    }
    if tools
        .get(split_idx)
        .is_some_and(|rec| rec.kind == SmolscanRecordKind::ToolResult)
    {
        return true;
    }
    for left in tools.iter().take(split_idx) {
        for right in tools.iter().skip(split_idx) {
            if left.exchange_group_id != 0 && left.exchange_group_id == right.exchange_group_id {
                return true;
            }
            if left.logical_call_id.is_some() && left.logical_call_id == right.logical_call_id {
                return true;
            }
        }
    }
    false
}

/// Parse `@smol` keep/note output lines into `cell_id -> SmolscanMark`.
///
/// Tolerates bullets, backticks, echoed `<cell id="...">` wrappers, and case variations. Unlisted
/// cells are absent (dropped); the first mark per cell wins.
pub fn parse_smolscan_marks(
    raw_text: &str,
    cell_id_by_key: &BTreeMap<String, usize>,
) -> BTreeMap<usize, SmolscanMark> {
    let mut marks = BTreeMap::new();
    for raw_line in raw_text.lines() {
        let line = strip_echoed_cell_tag(raw_line);
        let first_equals = line.find('=');
        let Some((cell_id, rest_start)) = find_first_known_key(line, first_equals, cell_id_by_key)
        else {
            continue;
        };
        if marks.contains_key(&cell_id) {
            continue;
        }
        let rest_slice = line
            .split_at_checked(rest_start)
            .map_or("", |(_, tail)| tail);
        let rest = rest_slice
            .trim_start_matches(['"', '\'', '`', ']', '>'])
            .trim();
        let raw_note = if let Some(after_eq) = rest.strip_prefix('=') {
            after_eq.trim()
        } else if rest.starts_with('"') {
            rest
        } else {
            ""
        };
        let mut note = raw_note.to_owned();
        if raw_note.starts_with('"') {
            if let Ok(parsed) = serde_json::from_str::<String>(raw_note) {
                note = parsed;
            }
        }
        let trimmed = note.trim();
        let final_note = if trimmed.is_empty() {
            None
        } else {
            Some(clip_chars(trimmed, MAX_NOTE_CHARS))
        };
        marks.insert(cell_id, SmolscanMark { note: final_note });
    }
    marks
}

fn strip_echoed_cell_tag(raw_line: &str) -> &str {
    let trimmed = raw_line.trim_start();
    let Some(after_cell) = trimmed
        .strip_prefix("<cell")
        .or_else(|| trimmed.strip_prefix("<CELL"))
    else {
        return raw_line;
    };
    let after_ws = after_cell.trim_start();
    let Some(after_id) = after_ws
        .strip_prefix("id")
        .or_else(|| after_ws.strip_prefix("ID"))
    else {
        return raw_line;
    };
    let after_id_ws = after_id.trim_start();
    after_id_ws.strip_prefix('=').unwrap_or(raw_line)
}

fn find_first_known_key(
    line: &str,
    first_equals: Option<usize>,
    cell_id_by_key: &BTreeMap<String, usize>,
) -> Option<(usize, usize)> {
    let bytes = line.as_bytes();
    let mut idx: usize = 0;
    while idx < bytes.len() {
        if let Some(eq_pos) = first_equals {
            if idx > eq_pos {
                break;
            }
        }
        let is_alnum = bytes.get(idx).is_some_and(u8::is_ascii_alphanumeric);
        if !is_alnum {
            idx = idx.saturating_add(1);
            continue;
        }
        let token_start = idx;
        while bytes.get(idx).is_some_and(u8::is_ascii_alphanumeric) {
            idx = idx.saturating_add(1);
        }
        let token_len = idx.saturating_sub(token_start);
        if token_len == CELL_KEY_LEN {
            if let Some(token) = line.get(token_start..idx) {
                let lowered = token.to_ascii_lowercase();
                if let Some(&cell_id) = cell_id_by_key.get(&lowered) {
                    return Some((cell_id, idx));
                }
            }
        }
    }
    None
}

/// Extract deterministic factual anchors from `records` in linear time.
pub(crate) fn mine_anchors(records: &[SmolscanRecord]) -> CellAnchors {
    let mut tool_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut modified_set: BTreeSet<String> = BTreeSet::new();
    let mut read_set: BTreeSet<String> = BTreeSet::new();
    let mut path_set: BTreeSet<String> = BTreeSet::new();
    let mut metric_set: BTreeSet<String> = BTreeSet::new();
    let mut ident_set: BTreeSet<String> = BTreeSet::new();
    let mut commands: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();

    for rec in records {
        match rec.kind {
            SmolscanRecordKind::ToolCall => {
                let tool = rec.tool_name.as_deref().unwrap_or("tool");
                let count = tool_counts.entry(tool.to_owned()).or_insert(0);
                *count = count.saturating_add(1);
                if let Some(read_path) = &rec.read_path {
                    read_set.insert(read_path.clone());
                }
                for mod_path in &rec.modified_paths {
                    modified_set.insert(mod_path.clone());
                }
                if let Some(cmd) = &rec.bash_command {
                    if commands.len() < 6 {
                        commands.push(clip_chars(&collapse_ws(cmd), 140));
                    }
                }
                if let Some(args) = &rec.args_summary {
                    extract_paths(args, &mut path_set, 25);
                    extract_identifiers(args, &mut ident_set, 18);
                }
            }
            SmolscanRecordKind::ToolResult => {
                let sample = sample_result_text(&rec.text);
                if rec.is_error && errors.len() < 4 {
                    let first = first_nonempty_line(&sample);
                    if !first.is_empty() {
                        let tool = rec.tool_name.as_deref().unwrap_or("tool");
                        errors.push(format!("{tool}: {}", clip_chars(&first, 160)));
                    }
                }
                extract_paths(&sample, &mut path_set, 25);
                extract_metrics(&sample, &mut metric_set, 14);
                extract_identifiers(&sample, &mut ident_set, 18);
            }
            SmolscanRecordKind::Assistant => {
                extract_paths(&rec.text, &mut path_set, 25);
                extract_metrics(&rec.text, &mut metric_set, 14);
            }
            SmolscanRecordKind::User => {}
        }
    }

    for path in &modified_set {
        path_set.remove(path);
    }
    for path in &read_set {
        path_set.remove(path);
    }

    let mut ranked_tools: Vec<(String, usize)> = tool_counts.into_iter().collect();
    ranked_tools.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    let tool_summary = ranked_tools
        .into_iter()
        .take(6)
        .map(|(name, count)| format!("{name}x{count}"))
        .collect::<Vec<_>>()
        .join(", ");

    CellAnchors {
        tool_summary,
        modified_files: modified_set.into_iter().collect(),
        read_files: read_set.into_iter().collect(),
        mentioned_paths: path_set.into_iter().collect(),
        commands,
        metrics: metric_set.into_iter().collect(),
        identifiers: ident_set.into_iter().collect(),
        errors,
    }
}

fn next_cell_key(state: &mut u64, used: &mut BTreeSet<String>) -> String {
    loop {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = *state;
        mixed = (mixed ^ mixed.wrapping_shr(30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ mixed.wrapping_shr(27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^= mixed.wrapping_shr(31);

        let mut key = String::with_capacity(CELL_KEY_LEN);
        for slot in 0..CELL_KEY_LEN {
            let shift = u32::try_from(slot.saturating_mul(5)).unwrap_or(0);
            let idx = usize::try_from((mixed.wrapping_shr(shift)) & 31).unwrap_or(0);
            let ch = char::from(KEY_ALPHABET.get(idx).copied().unwrap_or(b'0'));
            key.push(ch);
        }
        if used.insert(key.clone()) {
            return key;
        }
    }
}

fn collect_unique_entry_ids(records: &[SmolscanRecord]) -> Vec<u64> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for rec in records {
        if seen.insert(rec.entry_id) {
            out.push(rec.entry_id);
        }
    }
    out
}

fn collect_unique_group_ids(records: &[SmolscanRecord]) -> Vec<u64> {
    let mut seen = BTreeSet::new();
    for rec in records {
        if rec.exchange_group_id != 0 {
            seen.insert(rec.exchange_group_id);
        }
    }
    seen.into_iter().collect()
}

pub(crate) fn format_call_line(rec: &SmolscanRecord, max_chars: usize) -> String {
    let tool = rec.tool_name.as_deref().unwrap_or("tool");
    let args = rec.args_summary.as_deref().unwrap_or("");
    format!("[CALL {tool}({})]", clip_chars(args, max_chars))
}

pub(crate) fn estimate_tokens_from_chars(chars: usize) -> u64 {
    let chars_u64 = u64::try_from(chars).unwrap_or(u64::MAX);
    chars_u64.saturating_mul(2).div_ceil(7)
}

pub(crate) fn collapse_ws(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_ws = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !prev_ws && !out.is_empty() {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    out.trim_end().to_owned()
}

pub(crate) fn first_nonempty_line(text: &str) -> String {
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            return collapse_ws(trimmed);
        }
    }
    String::new()
}

pub(crate) fn clip_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push('\u{2026}');
    out
}

/// Keep head and tail of `text` within `cap` Unicode scalars, marking the elided middle.
pub(crate) fn head_tail_chars(text: &str, cap: usize, head_percent: usize) -> String {
    let total = text.chars().count();
    if total <= cap {
        return text.to_owned();
    }
    let head_len = cap
        .saturating_mul(head_percent.min(100))
        .checked_div(100)
        .unwrap_or(0);
    let tail_len = cap.saturating_sub(head_len);
    let elided = total.saturating_sub(cap);
    let head: String = text.chars().take(head_len).collect();
    let tail: String = text.chars().skip(total.saturating_sub(tail_len)).collect();
    format!("{head}\n...[+{elided} chars]...\n{tail}")
}

fn sample_result_text(text: &str) -> String {
    let total = text.chars().count();
    if total <= 24_000 {
        return text.to_owned();
    }
    let head: String = text.chars().take(14_000).collect();
    let tail: String = text.chars().skip(total.saturating_sub(10_000)).collect();
    format!("{head}\n{tail}")
}

fn join_prefix(items: &[String], limit: usize, sep: &str) -> String {
    items
        .iter()
        .take(limit)
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(sep)
}

fn extract_paths(text: &str, dest: &mut BTreeSet<String>, limit: usize) {
    if dest.len() >= limit {
        return;
    }
    for raw_token in text.split(|ch: char| {
        ch.is_whitespace()
            || matches!(
                ch,
                '"' | '\'' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}'
            )
    }) {
        if dest.len() >= limit {
            break;
        }
        let cleaned = raw_token.trim_matches(|ch: char| matches!(ch, ':' | '`' | '<' | '>'));
        if cleaned.len() < 4 || cleaned.len() >= 110 || !cleaned.contains('/') {
            continue;
        }
        if cleaned.starts_with("//") || cleaned.contains("://") {
            continue;
        }
        let valid_chars = cleaned
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '/' | '.' | '_' | '-'));
        let has_extension = cleaned
            .rsplit_once('/')
            .is_some_and(|(_, file)| file.contains('.'));
        let slash_count = cleaned.chars().filter(|&ch| ch == '/').count();
        if valid_chars && (has_extension || slash_count >= 2) {
            dest.insert(cleaned.to_owned());
        }
    }
}

fn extract_metrics(text: &str, dest: &mut BTreeSet<String>, limit: usize) {
    const UNITS: [&str; 12] = [
        "ms", "us", "ns", "%", "pp", "mb", "gb", "kb", "mib", "gib", "passed", "failed",
    ];
    if dest.len() >= limit {
        return;
    }
    let tokens: Vec<&str> = text.split_whitespace().collect();
    for (idx, &token) in tokens.iter().enumerate() {
        if dest.len() >= limit {
            break;
        }
        let cleaned = token.trim_matches(|ch: char| matches!(ch, ',' | ';' | '(' | ')' | '.'));
        let lower = cleaned.to_ascii_lowercase();
        let has_digit = cleaned.chars().any(|ch| ch.is_ascii_digit());
        if !has_digit {
            continue;
        }
        if UNITS
            .iter()
            .any(|unit| lower.ends_with(unit) && lower.len() > unit.len())
        {
            dest.insert(cleaned.to_owned());
            continue;
        }
        if let Some(&next_tok) = tokens.get(idx.saturating_add(1)) {
            let next_clean =
                next_tok.trim_matches(|ch: char| matches!(ch, ',' | ';' | '(' | ')' | '.'));
            let next_lower = next_clean.to_ascii_lowercase();
            if UNITS.contains(&next_lower.as_str()) {
                dest.insert(format!("{cleaned} {next_clean}"));
            }
        }
    }
}

fn extract_identifiers(text: &str, dest: &mut BTreeSet<String>, limit: usize) {
    if dest.len() >= limit {
        return;
    }
    for raw_token in text.split(|ch: char| {
        ch.is_whitespace()
            || matches!(
                ch,
                '"' | '\'' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}'
            )
    }) {
        if dest.len() >= limit {
            break;
        }
        let cleaned = raw_token.trim_matches('`');
        if cleaned.starts_with("--")
            && cleaned.len() >= 5
            && cleaned
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '-')
        {
            dest.insert(cleaned.to_owned());
            continue;
        }
        if (7..=10).contains(&cleaned.len())
            && cleaned.bytes().all(|byte| byte.is_ascii_hexdigit())
            && cleaned.bytes().any(|byte| byte.is_ascii_digit())
            && cleaned.bytes().any(|byte| byte.is_ascii_alphabetic())
        {
            dest.insert(cleaned.to_owned());
        }
    }
}
