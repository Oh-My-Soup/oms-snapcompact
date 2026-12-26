//! Kernel span construction, exchange-atomic cut location, and mandatory **redact-before-summarize**
//! record extraction for smolscan (`CS-41`, `CS-55`).

use std::collections::{BTreeMap, BTreeSet};

use oms_compaction_kernel::{
    CompactionKernelError, ShakeSpanItem, ShakeStage, find_valid_middle_cut,
};
use oms_contracts::{
    CanonicalMessage, ContentBlock, MessageRole, ProjectionConstraints, ToolOutcome, ToolOutput,
};
use oms_sdk::sanitize_terminal_text;

use crate::{
    error::SnapcompactError,
    redaction::SnapRedactor,
    smolscan::cell::{
        SmolscanRecord, SmolscanRecordKind, SmolscanTurn, estimate_tokens_from_chars,
    },
};

/// Assign deterministic non-zero exchange group IDs linking explicit
/// `ProjectionConstraints::atomic_exchange_groups` and auto-detected `(ToolCall, ToolResult)`
/// pairs sharing a `LogicalCallId`.
pub(crate) fn assign_exchange_group_ids(
    messages: &[CanonicalMessage],
    constraints: &ProjectionConstraints,
) -> BTreeMap<u64, u64> {
    let mut parent: BTreeMap<u64, u64> = BTreeMap::new();
    for msg in messages {
        parent.insert(msg.entry_id, msg.entry_id);
    }

    let mut link = |first: u64, second: u64| {
        if !parent.contains_key(&first) || !parent.contains_key(&second) {
            return;
        }
        let root_a = find_root(&mut parent, first);
        let root_b = find_root(&mut parent, second);
        if root_a != root_b {
            let min_root = root_a.min(root_b);
            let max_root = root_a.max(root_b);
            parent.insert(max_root, min_root);
        }
    };

    for group in &constraints.atomic_exchange_groups {
        if let Some(&anchor) = group.first() {
            for &member in group.iter().skip(1) {
                link(anchor, member);
            }
        }
    }

    let mut call_entries: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for msg in messages {
        for block in &msg.content {
            match block {
                ContentBlock::ToolCall(call) => {
                    call_entries
                        .entry(call.logical_call_id.as_u64())
                        .or_default()
                        .push(msg.entry_id);
                }
                ContentBlock::ToolResult(result) => {
                    call_entries
                        .entry(result.logical_call_id.as_u64())
                        .or_default()
                        .push(msg.entry_id);
                }
                _ => {}
            }
        }
    }
    for members in call_entries.values() {
        if let Some(&anchor) = members.first() {
            for &member in members.iter().skip(1) {
                link(anchor, member);
            }
        }
    }

    let mut root_members: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for msg in messages {
        let root = find_root(&mut parent, msg.entry_id);
        root_members.entry(root).or_default().push(msg.entry_id);
    }

    let mut group_id_by_entry = BTreeMap::new();
    let mut next_group_id: u64 = 1;
    for members in root_members.values() {
        if members.len() > 1 {
            let gid = next_group_id;
            next_group_id = next_group_id.saturating_add(1);
            for &eid in members {
                group_id_by_entry.insert(eid, gid);
            }
        }
    }
    group_id_by_entry
}

fn find_root(parent: &mut BTreeMap<u64, u64>, mut node: u64) -> u64 {
    let mut visited = Vec::new();
    while let Some(&next) = parent.get(&node) {
        if next == node {
            break;
        }
        visited.push(node);
        node = next;
    }
    for item in visited {
        parent.insert(item, node);
    }
    node
}

pub(crate) fn collect_protected_entries(
    messages: &[CanonicalMessage],
    constraints: &ProjectionConstraints,
    group_map: &BTreeMap<u64, u64>,
) -> BTreeSet<u64> {
    let mut protected = BTreeSet::new();
    for msg in messages {
        if constraints
            .protected_spans
            .iter()
            .any(|span| msg.entry_id >= span.start_entry && msg.entry_id <= span.end_entry)
        {
            protected.insert(msg.entry_id);
        }
    }

    // Propagate protection across whole atomic exchange groups so protected exchanges cannot split.
    let mut protected_groups = BTreeSet::new();
    for &eid in &protected {
        if let Some(&gid) = group_map.get(&eid) {
            protected_groups.insert(gid);
        }
    }
    if !protected_groups.is_empty() {
        for (&eid, &gid) in group_map {
            if protected_groups.contains(&gid) {
                protected.insert(eid);
            }
        }
    }
    protected
}

pub(crate) fn build_kernel_span_items(
    messages: &[CanonicalMessage],
    group_map: &BTreeMap<u64, u64>,
    protected_entries: &BTreeSet<u64>,
) -> Result<(Vec<ShakeSpanItem>, u64), SnapcompactError> {
    let mut items = Vec::with_capacity(messages.len());
    let mut total_tokens: u64 = 0;

    for (idx, msg) in messages.iter().enumerate() {
        let base_tokens = estimate_canonical_message_tokens(msg);
        total_tokens =
            total_tokens
                .checked_add(base_tokens)
                .ok_or(SnapcompactError::ArithmeticOverflow {
                    context: "total transcript tokens",
                })?;
        let protected = protected_entries.contains(&msg.entry_id);
        let (stage1, stage2, stage3) = if protected {
            (base_tokens, base_tokens, base_tokens)
        } else {
            let s1 = base_tokens.saturating_mul(3).checked_div(4).unwrap_or(0);
            let s2 = base_tokens.checked_div(2).unwrap_or(0).min(s1);
            let s3 = base_tokens.checked_div(4).unwrap_or(0).min(s2);
            (s1, s2, s3)
        };
        items.push(ShakeSpanItem {
            turn_idx: idx,
            exchange_group_id: group_map.get(&msg.entry_id).copied().unwrap_or(0),
            protected,
            base_tokens,
            stage1_tokens: stage1,
            stage2_tokens: stage2,
            stage3_tokens: stage3,
        });
    }

    Ok((items, total_tokens))
}

pub(crate) fn locate_atomic_tail_cut(
    messages: &[CanonicalMessage],
    span_items: &[ShakeSpanItem],
    protected_entries: &BTreeSet<u64>,
    min_kept_tail_turns: usize,
) -> Result<Option<usize>, SnapcompactError> {
    let user_positions: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(idx, msg)| (msg.role == MessageRole::User).then_some(idx))
        .collect();

    let desired_cut = if user_positions.len() > min_kept_tail_turns {
        let keep_idx = user_positions.len().saturating_sub(min_kept_tail_turns);
        user_positions.get(keep_idx).copied().unwrap_or(0)
    } else if user_positions.len() >= 2 {
        user_positions.last().copied().unwrap_or(0)
    } else {
        messages.len().saturating_sub(1)
    };

    // Never compact any protected entry or any entry inside the live tail (`min_kept_tail_turns`).
    let first_protected_idx = messages
        .iter()
        .position(|msg| protected_entries.contains(&msg.entry_id))
        .unwrap_or(messages.len().saturating_sub(1));

    let max_cut = first_protected_idx
        .min(desired_cut)
        .min(messages.len().saturating_sub(1));
    if max_cut == 0 {
        return Ok(None);
    }

    match find_valid_middle_cut(span_items, 1, max_cut, max_cut) {
        Ok(cut_idx) => Ok(Some(cut_idx)),
        Err(CompactionKernelError::NoAtomicCutInBounds) => Ok(None),
        Err(other) => Err(SnapcompactError::CompactionInvariant(format!(
            "failed to locate atomic compaction cut: {other:?}"
        ))),
    }
}

pub(crate) fn group_redacted_turns(
    messages: &[CanonicalMessage],
    group_map: &BTreeMap<u64, u64>,
    redactor: &SnapRedactor,
) -> Result<(Vec<SmolscanTurn>, bool), SnapcompactError> {
    let mut turns: Vec<SmolscanTurn> = Vec::new();
    let mut redaction_applied = false;
    let mut call_sources: BTreeMap<u64, String> = BTreeMap::new();

    for msg in messages {
        let opens_turn = msg.role == MessageRole::User;
        if opens_turn || turns.is_empty() {
            let next_turn_idx = if opens_turn {
                turns
                    .last()
                    .map_or(1, |prev| prev.turn_index.saturating_add(1))
            } else {
                0
            };
            turns.push(SmolscanTurn {
                turn_index: next_turn_idx,
                records: Vec::new(),
                char_count: 0,
            });
        }

        let group_id = group_map.get(&msg.entry_id).copied().unwrap_or(0);
        let (records, msg_redacted) =
            extract_redacted_records(msg, group_id, &mut call_sources, redactor)?;
        redaction_applied |= msg_redacted;

        if let Some(current) = turns.last_mut() {
            for rec in records {
                current.char_count = current.char_count.saturating_add(rec.char_count);
                current.records.push(rec);
            }
        }
    }

    Ok((turns, redaction_applied))
}

fn extract_redacted_records(
    msg: &CanonicalMessage,
    exchange_group_id: u64,
    call_sources: &mut BTreeMap<u64, String>,
    redactor: &SnapRedactor,
) -> Result<(Vec<SmolscanRecord>, bool), SnapcompactError> {
    let mut out = Vec::new();
    let mut redacted_any = false;

    let mut clean_text = |raw: &str| -> Result<String, SnapcompactError> {
        let first = redactor.redact_text(raw)?;
        let sanitized = sanitize_terminal_text(&first.redacted_text);
        let second = redactor.redact_text(&sanitized)?;
        redacted_any |= first.redacted() || second.redacted();
        Ok(sanitize_terminal_text(&second.redacted_text))
    };

    match msg.role {
        MessageRole::User | MessageRole::System | MessageRole::Developer => {
            let joined = join_message_text(&msg.content, None);
            if !joined.trim().is_empty() {
                let text = clean_text(&joined)?;
                let char_count = text.chars().count();
                out.push(SmolscanRecord {
                    entry_id: msg.entry_id,
                    exchange_group_id,
                    kind: SmolscanRecordKind::User,
                    text,
                    tool_name: None,
                    logical_call_id: None,
                    read_path: None,
                    modified_paths: Vec::new(),
                    bash_command: None,
                    args_summary: None,
                    is_error: false,
                    char_count,
                });
            }
        }
        MessageRole::Assistant => {
            let prose = join_message_text(&msg.content, None);
            if !prose.trim().is_empty() {
                let text = clean_text(&prose)?;
                let char_count = text.chars().count();
                out.push(SmolscanRecord {
                    entry_id: msg.entry_id,
                    exchange_group_id,
                    kind: SmolscanRecordKind::Assistant,
                    text,
                    tool_name: None,
                    logical_call_id: None,
                    read_path: None,
                    modified_paths: Vec::new(),
                    bash_command: None,
                    args_summary: None,
                    is_error: false,
                    char_count,
                });
            }
            for block in &msg.content {
                let ContentBlock::ToolCall(call) = block else {
                    continue;
                };
                let raw_args = serde_json::to_string(&call.arguments_json).unwrap_or_default();
                let args_summary = clean_text(&raw_args)?;
                let meta = extract_tool_call_metadata(
                    &call.tool_name,
                    &call.arguments_json,
                    &mut clean_text,
                )?;
                if let Some(src) = meta
                    .read_path
                    .clone()
                    .or_else(|| meta.modified_paths.first().cloned())
                {
                    call_sources.insert(call.logical_call_id.as_u64(), src);
                }
                let clean_tool_name = clean_text(&call.tool_name)?;
                let char_count = args_summary.chars().count();
                out.push(SmolscanRecord {
                    entry_id: msg.entry_id,
                    exchange_group_id,
                    kind: SmolscanRecordKind::ToolCall,
                    text: String::new(),
                    tool_name: Some(clean_tool_name),
                    logical_call_id: Some(call.logical_call_id.to_string()),
                    read_path: meta.read_path,
                    modified_paths: meta.modified_paths,
                    bash_command: meta.bash_command,
                    args_summary: Some(args_summary),
                    is_error: false,
                    char_count,
                });
            }
        }
        MessageRole::Tool => {
            for block in &msg.content {
                let ContentBlock::ToolResult(result) = block else {
                    continue;
                };
                let source_hint = call_sources
                    .get(&result.logical_call_id.as_u64())
                    .map(String::as_str);
                let (raw_body, is_error) = extract_outcome_body(&result.outcome, source_hint);
                let text = clean_text(&raw_body)?;
                let clean_tool_name = clean_text(&result.tool_name)?;
                let char_count = text.chars().count();
                out.push(SmolscanRecord {
                    entry_id: msg.entry_id,
                    exchange_group_id,
                    kind: SmolscanRecordKind::ToolResult,
                    text,
                    tool_name: Some(clean_tool_name),
                    logical_call_id: Some(result.logical_call_id.to_string()),
                    read_path: None,
                    modified_paths: Vec::new(),
                    bash_command: None,
                    args_summary: None,
                    is_error,
                    char_count,
                });
            }
        }
    }

    Ok((out, redacted_any))
}

#[derive(Default)]
struct ToolCallMetadata {
    read_path: Option<String>,
    modified_paths: Vec<String>,
    bash_command: Option<String>,
}

fn extract_tool_call_metadata<F>(
    tool_name: &str,
    args_json: &serde_json::Value,
    clean_text: &mut F,
) -> Result<ToolCallMetadata, SnapcompactError>
where
    F: FnMut(&str) -> Result<String, SnapcompactError>,
{
    let Some(obj) = args_json.as_object() else {
        return Ok(ToolCallMetadata::default());
    };
    let path_arg = obj
        .get("path")
        .or_else(|| obj.get("file_path"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty());

    let read_path = if tool_name == "read" {
        if let Some(raw_path) = path_arg {
            let base = raw_path.split(':').next().unwrap_or(raw_path);
            Some(clean_text(base)?)
        } else {
            None
        }
    } else {
        None
    };

    let mut modified_paths = Vec::new();
    if matches!(tool_name, "write" | "edit") {
        if let Some(raw_path) = path_arg {
            modified_paths.push(clean_text(raw_path)?);
        }
    }

    let bash_command = if matches!(tool_name, "bash" | "shell") {
        if let Some(cmd) = obj.get("command").and_then(serde_json::Value::as_str) {
            Some(clean_text(cmd)?)
        } else {
            None
        }
    } else {
        None
    };

    Ok(ToolCallMetadata {
        read_path,
        modified_paths,
        bash_command,
    })
}

fn extract_outcome_body(outcome: &ToolOutcome, source_hint: Option<&str>) -> (String, bool) {
    match outcome {
        ToolOutcome::Completed { output } => {
            (join_tool_output_text(output, source_hint), output.is_error)
        }
        ToolOutcome::Failed {
            error_code,
            message,
            ..
        } => (format!("[{error_code}] {message}"), true),
        ToolOutcome::Denied { reason, .. } => (format!("[denied] {reason}"), true),
        ToolOutcome::Cancelled { reason, .. } => (format!("[cancelled] {reason}"), true),
        ToolOutcome::OutcomeUnknown { reason, .. } => (format!("[outcome_unknown] {reason}"), true),
    }
}

fn join_tool_output_text(output: &ToolOutput, source_hint: Option<&str>) -> String {
    join_message_text(&output.content_blocks, source_hint)
}

fn join_message_text(blocks: &[ContentBlock], image_source: Option<&str>) -> String {
    let mut parts = Vec::new();
    for block in blocks {
        match block {
            ContentBlock::Text { text } if !text.is_empty() => parts.push(text.clone()),
            ContentBlock::ImageRef { media_type, .. } => {
                if let Some(src) = image_source {
                    parts.push(format!("[image: {src}]"));
                } else {
                    parts.push(format!("[image omitted: {media_type}]"));
                }
            }
            ContentBlock::ArtifactRef {
                label, media_type, ..
            } => {
                if let Some(name) = label {
                    parts.push(format!("[artifact: {name} ({media_type})]"));
                } else {
                    parts.push(format!("[artifact: {media_type}]"));
                }
            }
            ContentBlock::Redacted { reason, .. } => {
                parts.push(format!("[redacted: {reason}]"));
            }
            _ => {}
        }
    }
    parts.join("\n")
}

pub(crate) fn estimate_canonical_message_tokens(msg: &CanonicalMessage) -> u64 {
    let mut chars: usize = 0;
    for block in &msg.content {
        match block {
            ContentBlock::Text { text } | ContentBlock::Reasoning { text, .. } => {
                chars = chars.saturating_add(text.chars().count());
            }
            ContentBlock::ToolCall(call) => {
                let args = serde_json::to_string(&call.arguments_json).unwrap_or_default();
                chars = chars
                    .saturating_add(call.tool_name.chars().count())
                    .saturating_add(args.chars().count());
            }
            ContentBlock::ToolResult(result) => {
                let (body, _) = extract_outcome_body(&result.outcome, None);
                chars = chars.saturating_add(body.chars().count());
            }
            ContentBlock::ImageRef { .. } => {
                chars = chars.saturating_add(6_400);
            }
            ContentBlock::ArtifactRef { label, .. } => {
                chars = chars.saturating_add(label.as_deref().map_or(32, str::len));
            }
            ContentBlock::Redacted { reason, .. } => {
                chars = chars.saturating_add(reason.chars().count());
            }
        }
    }
    estimate_tokens_from_chars(chars).max(1)
}

pub(crate) fn format_kernel_stage(stage: ShakeStage) -> String {
    let label = match stage {
        ShakeStage::Stage0None => "stage0_none",
        ShakeStage::Stage1PruneOldToolOutputs => "stage1_prune_old_tool_outputs",
        ShakeStage::Stage2FoldThinkingTraces => "stage2_fold_thinking_traces",
        ShakeStage::Stage3SummarizeMiddleSpan => "stage3_summarize_middle_span",
        ShakeStage::Stage4AggressiveTailOnly => "stage4_aggressive_tail_only",
    };
    label.to_owned()
}
