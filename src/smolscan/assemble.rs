//! Selector prompt rendering and budget-capped marked-transcript assembly for smolscan.

use std::collections::BTreeMap;

use crate::smolscan::{
    cell::{
        SmolscanCell, SmolscanCellKind, SmolscanMark, SmolscanRecordKind, SmolscanTurn, clip_chars,
        estimate_tokens_from_chars, format_call_line, head_tail_chars,
    },
    ledger::SmolscanLedger,
};

pub(crate) fn build_selector_prompt(
    cells: &[SmolscanCell],
    ledger: &SmolscanLedger,
    tail_turns: &[SmolscanTurn],
    query: Option<&str>,
    summary_budget_tokens: u64,
) -> String {
    let open_cap = if cells.len() > 48 { 4_500 } else { 7_500 };
    let mut sections = vec![
        "Select cell keys to keep verbatim (`<key>`) or as factual notes (`<key>=\"note\"`)."
            .to_owned(),
    ];
    if let Some(query_text) = query {
        sections.push(format!("<followup_query>\n{query_text}\n</followup_query>"));
    }
    sections.push(format!("<ledger>\n{}\n</ledger>", ledger.render_markdown()));

    let live_dialogue: Vec<String> = tail_turns
        .iter()
        .flat_map(|turn| turn.records.iter())
        .filter(|rec| {
            matches!(
                rec.kind,
                SmolscanRecordKind::User | SmolscanRecordKind::Assistant
            )
        })
        .map(|rec| {
            let prefix = if rec.kind == SmolscanRecordKind::User {
                "U"
            } else {
                "A"
            };
            format!("{prefix}: {}", rec.text)
        })
        .collect();
    if !live_dialogue.is_empty() {
        let live_joined = live_dialogue.join("\n");
        sections.push(format!(
            "<live_turn>\n{}\n</live_turn>",
            head_tail_chars(&live_joined, 6_000, 40)
        ));
    }

    let rendered_cells = cells
        .iter()
        .map(|cell| cell.render_for_selector(open_cap))
        .collect::<Vec<_>>()
        .join("\n\n");
    sections.push(format!(
        "<cells count=\"{}\" keep_tokens=\"{}\">\n{rendered_cells}\n</cells>",
        cells.len(),
        summary_budget_tokens
            .saturating_mul(80)
            .checked_div(100)
            .unwrap_or(summary_budget_tokens)
    ));

    sections.join("\n\n")
}

pub(crate) fn assemble_marked_summary(
    cells: &[SmolscanCell],
    marks: &BTreeMap<usize, SmolscanMark>,
    header: &str,
    char_budget: usize,
    query_terms: &[String],
    recover_hint: &str,
) -> (String, Vec<usize>, Vec<usize>) {
    let mut fixed_sections: BTreeMap<usize, String> = BTreeMap::new();
    let mut kept_cells: Vec<&SmolscanCell> = Vec::new();
    let mut rewritten_ids: Vec<usize> = Vec::new();

    let mut idx: usize = 0;
    while idx < cells.len() {
        let Some(cell) = cells.get(idx) else {
            break;
        };
        if let Some(mark) = marks.get(&cell.id) {
            if let Some(note) = &mark.note {
                rewritten_ids.push(cell.id);
                fixed_sections.insert(
                    cell.id,
                    format!(
                        "### Turn #{} - {} [cell #{}, rewritten]\n{note}",
                        cell.turn_index,
                        cell.kind.as_str(),
                        cell.id
                    ),
                );
            } else {
                kept_cells.push(cell);
            }
            idx = idx.saturating_add(1);
            continue;
        }

        let mut end_idx = idx;
        let mut dropped_chars = cell.char_count;
        while let Some(next_cell) = cells.get(end_idx.saturating_add(1)) {
            if marks.contains_key(&next_cell.id) {
                break;
            }
            end_idx = end_idx.saturating_add(1);
            dropped_chars = dropped_chars.saturating_add(next_cell.char_count);
        }
        let last_cell = cells.get(end_idx).unwrap_or(cell);
        let label = if idx == end_idx {
            format!(
                "Cell #{} (turn #{} {})",
                cell.id,
                cell.turn_index,
                cell.kind.as_str()
            )
        } else {
            format!(
                "Cells #{}..#{} (turns #{}..#{})",
                cell.id, last_cell.id, cell.turn_index, last_cell.turn_index
            )
        };
        let omitted_tokens = estimate_tokens_from_chars(dropped_chars);
        fixed_sections.insert(
            cell.id,
            format!("- [{label} omitted, ~{omitted_tokens} tok{recover_hint}]"),
        );
        idx = end_idx.saturating_add(1);
    }

    let head = format!("{header}\n\n## Marked Transcript");
    let fixed_chars = fixed_sections
        .values()
        .fold(head.chars().count(), |acc, text| {
            acc.saturating_add(text.chars().count()).saturating_add(2)
        });
    let pool = char_budget
        .saturating_sub(fixed_chars)
        .saturating_sub(120)
        .max(2_000);

    let mut rendered_kept: BTreeMap<usize, String> = BTreeMap::new();
    let mut dialogue_used: usize = 0;

    for cell in &kept_cells {
        if cell.kind == SmolscanCellKind::Tools {
            continue;
        }
        let cap = pool
            .saturating_sub(dialogue_used)
            .saturating_mul(60)
            .checked_div(100)
            .unwrap_or(4_000)
            .clamp(2_000, 28_000);
        let kind_suffix = if cell.kind == SmolscanCellKind::Dialogue {
            " - dialogue"
        } else {
            ""
        };
        let label = format!(
            "### Turn #{}{kind_suffix} [cell #{}, verbatim]",
            cell.turn_index, cell.id
        );
        let text = render_cell_verbatim(cell, cap, &label, query_terms);
        dialogue_used = dialogue_used
            .saturating_add(text.chars().count())
            .saturating_add(2);
        rendered_kept.insert(cell.id, text);
    }

    let tool_cells: Vec<&SmolscanCell> = kept_cells
        .iter()
        .copied()
        .filter(|cell| cell.kind == SmolscanCellKind::Tools)
        .collect();
    let tool_pool = pool.saturating_sub(dialogue_used).max(2_000);
    let total_weight: usize = tool_cells
        .iter()
        .map(|cell| cell.char_count.clamp(3_000, 40_000))
        .fold(0usize, usize::saturating_add)
        .max(1);

    for cell in tool_cells {
        let weight = cell.char_count.clamp(3_000, 40_000);
        let cap = tool_pool
            .saturating_mul(weight)
            .checked_div(total_weight)
            .unwrap_or(1_800)
            .max(1_800);
        let label = format!(
            "### Turn #{} - tools [cell #{}, verbatim]",
            cell.turn_index, cell.id
        );
        let text = render_cell_verbatim(cell, cap, &label, query_terms);
        rendered_kept.insert(cell.id, text);
    }

    let mut ordered_sections = Vec::new();
    for cell in cells {
        if let Some(text) = rendered_kept
            .get(&cell.id)
            .or_else(|| fixed_sections.get(&cell.id))
        {
            ordered_sections.push(text.clone());
        }
    }

    let mut summary = format!("{head}\n\n{}", ordered_sections.join("\n\n"));
    if summary.chars().count() > char_budget {
        summary = clip_chars(&summary, char_budget);
    }

    let kept_ids: Vec<usize> = kept_cells.into_iter().map(|cell| cell.id).collect();
    (summary, kept_ids, rewritten_ids)
}

fn render_cell_verbatim(
    cell: &SmolscanCell,
    budget: usize,
    label: &str,
    query_terms: &[String],
) -> String {
    let mut parts = Vec::new();
    let mut remaining = budget.saturating_sub(label.chars().count()).max(256);

    for rec in &cell.records {
        let rendered = match rec.kind {
            SmolscanRecordKind::User => {
                format!(
                    "[USER]\n{}",
                    head_tail_chars(&rec.text, remaining.min(8_000), 60)
                )
            }
            SmolscanRecordKind::Assistant => {
                format!(
                    "[ASSISTANT]\n{}",
                    head_tail_chars(&rec.text, remaining.min(8_000), 60)
                )
            }
            SmolscanRecordKind::ToolCall => format_call_line(rec, 320),
            SmolscanRecordKind::ToolResult => {
                let heading = if rec.is_error {
                    "[RESULT ERROR]"
                } else {
                    "[RESULT]"
                };
                let body = trim_result_with_query(&rec.text, remaining.min(4_000), query_terms);
                format!("{heading}\n{body}")
            }
        };
        let len = rendered.chars().count();
        parts.push(rendered);
        remaining = remaining.saturating_sub(len).max(220);
    }

    format!("{label}\n{}", parts.join("\n\n"))
}

fn trim_result_with_query(text: &str, cap: usize, query_terms: &[String]) -> String {
    let total = text.chars().count();
    if total <= cap {
        return text.to_owned();
    }
    let lower = text.to_ascii_lowercase();
    let mut match_snippet = String::new();
    for term in query_terms {
        if let Some(byte_pos) = lower.find(term.as_str()) {
            let char_pos = text
                .split_at_checked(byte_pos)
                .map_or(0, |(prefix, _)| prefix.chars().count());
            let mid_start = cap.checked_div(2).unwrap_or(0);
            let mid_end =
                total.saturating_sub(cap.saturating_mul(35).checked_div(100).unwrap_or(0));
            if char_pos > mid_start && char_pos < mid_end {
                let win_start = char_pos.saturating_sub(180);
                let excerpt: String = text.chars().skip(win_start).take(420).collect();
                match_snippet = format!("\n...[match {term}]...\n{excerpt}");
                break;
            }
        }
    }
    let room = cap
        .saturating_sub(match_snippet.chars().count())
        .saturating_sub(40)
        .max(160);
    let head_len = room.saturating_mul(62).checked_div(100).unwrap_or(0);
    let tail_len = room.saturating_sub(head_len);
    let head: String = text.chars().take(head_len).collect();
    let tail: String = text.chars().skip(total.saturating_sub(tail_len)).collect();
    let trimmed = total.saturating_sub(room);
    format!("{head}{match_snippet}\n...[trimmed {trimmed} chars]...\n{tail}")
}
