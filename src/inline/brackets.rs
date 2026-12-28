//! Lossless leading-indentation count-bracket encoding for imaged `read` tool results.
//!
//! Because `SnapCompact` frames collapse whitespace runs, each line's leading tabs and spaces are
//! encoded into unambiguous count brackets (`[»2·4]` = 2 tabs then 4 spaces; `[0]` escapes lines
//! whose own text opens with a count bracket) while lifting canonical `[path#TAG]` snapshot
//! headers out to crisp text.

use oms_sdk::hashline::is_snapshot_tag;
use serde::{Deserialize, Serialize};

/// Base notice attached beside imaged tool-result frames.
pub const TOOL_RESULT_FRAME_NOTE: &str = "[Tool result text: compacted PNG frame(s) immediately below; read as verbatim output except labeled source-image position markers. Matching original images follow the frames. Image delivery: deliberate harness context-saving behavior, not malfunction. NEVER re-run call or report tool issue.]";

/// Legend explaining count-bracket indentation when one or more rows were encoded.
const INDENT_BRACKET_LEGEND: &str = "[Indentation: frames do not print whitespace, so each line's leading indentation is drawn as one or more consecutive count brackets after its line-number prefix (`N:`, `N|`, `N-M:`, `N-M|`), or at line start: `[»3]` = 3 tab characters, `[·8]` = 8 spaces, `[»1·2]` = 1 tab then 2 spaces (long runs split into bounded chunks, e.g. `[·4096][·4]`), `[0]` = end of indentation / no indentation (escapes a line whose own text starts with a count bracket, `[0]`, or a number and `:`/`|` before one). Only leading brackets immediately after the prefix (before any `[0]` terminator or text) are indentation; lines without one have none. Write real tabs/spaces in edits, never the bracket.]";

/// Elision marker emitted between non-contiguous line blocks in `read` output.
const BRACKET_CONTEXT_ELLIPSIS: &str = "...";

/// Symmetric ceiling on total leading whitespace characters encoded into or decoded from a single
/// indentation count bracket (`CS-37`).
///
/// Leading whitespace runs exceeding this ceiling are encoded end to end as consecutive bounded
/// bracket chunks of at most `MAX_INDENT_BRACKET_CHARS` characters each, so every emitted bracket
/// stays strictly bounded while preserving arbitrary indentation through raster normalization and
/// lossless round-trip decoding.
pub const MAX_INDENT_BRACKET_CHARS: usize = 4_096;

/// Hard cumulative ceiling on total indentation whitespace characters decoded across a single
/// [`decode_indented_read_brackets`] call (`CS-37`).
///
/// Prevents single-line consecutive-chunk and multi-line count-bracket amplification bombs from
/// allocating unbounded memory. If decoding a line's leading bracket chain would exceed the
/// remaining budget, that line fails closed atomically and remains completely literal (including
/// any trailing `[0]` marker) without allocating expanded whitespace.
pub const MAX_TOTAL_DECODED_INDENT_CHARS: usize = 1_048_576;

/// Output of [`encode_indented_read_brackets`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodedReadBrackets {
    /// Snapshot header (`[path#TAG]` and any preceding suffix-resolution notice) lifted to text.
    pub lifted_header: Option<String>,
    /// Frame-ready body text with leading tabs/spaces encoded into count brackets.
    pub body: String,
    /// Companion text note (tool-result notice, indentation legend if used, and lifted header).
    pub note: String,
    /// `true` when at least one row received an indentation or `[0]` escape bracket.
    pub indented: bool,
    /// `true` when lines carried numbered row prefixes (`N:`, `N|`, `N-M:`, `N-M|`).
    pub numbered_rows: bool,
}

/// Encode leading indentation in a `read` tool result as bounded count brackets (`[»T·S]` / `[0]`)
/// and lift any canonical `[path#TAG]` snapshot header out to text.
///
/// Leading whitespace runs of any length are split end to end into consecutive count-bracket
/// chunks of at most [`MAX_INDENT_BRACKET_CHARS`] characters each (`CS-37`), terminating with `[0]`
/// whenever the remaining line content itself opens with a count bracket or `[0]`, so downstream
/// raster normalization never trims deep indentation and [`decode_indented_read_brackets`]
/// round-trips losslessly.
///
/// Pass `row_prefixes = Some(false)` for raw/unnumbered reads so leading `[path#TAG]` or `200:`
/// lines are treated strictly as file content rather than read metadata.
pub fn encode_indented_read_brackets(
    text: &str,
    row_prefixes: Option<bool>,
) -> EncodedReadBrackets {
    let (lifted_header, rest) = if row_prefixes == Some(false) {
        (None, text)
    } else {
        extract_read_header(text)
    };

    let numbered_rows = match row_prefixes {
        Some(flag) => flag,
        None => lifted_header.is_some() || detect_numbered_rows(rest),
    };

    let mut body = String::with_capacity(rest.len());
    let mut indented = false;

    for (line_idx, line) in rest.split('\n').enumerate() {
        if line_idx > 0 {
            body.push('\n');
        }
        let (prefix, after_prefix) = if numbered_rows {
            split_row_prefix(line).unwrap_or(("", line))
        } else {
            ("", line)
        };
        body.push_str(prefix);

        let indent_bytes = leading_indent_bytes(after_prefix);
        if indent_bytes > 0 {
            if let Some((indent, remainder)) = after_prefix.split_at_checked(indent_bytes) {
                append_chunked_indent_brackets(&mut body, indent);
                if starts_with_count_bracket(remainder) {
                    body.push_str("[0]");
                }
                body.push_str(remainder);
                indented = true;
            } else {
                body.push_str(after_prefix);
            }
        } else if needs_zero_bracket_escape(after_prefix) {
            body.push_str("[0]");
            body.push_str(after_prefix);
            indented = true;
        } else {
            body.push_str(after_prefix);
        }
    }

    let mut note = String::from(TOOL_RESULT_FRAME_NOTE);
    if indented {
        note.push('\n');
        note.push_str(INDENT_BRACKET_LEGEND);
    }
    if let Some(header) = &lifted_header {
        note.push('\n');
        note.push_str(header);
    }

    EncodedReadBrackets {
        lifted_header,
        body,
        note,
        indented,
        numbered_rows,
    }
}

/// Decode a count-bracket-encoded `read` body back into exact leading tabs and spaces while
/// enforcing the cumulative [`MAX_TOTAL_DECODED_INDENT_CHARS`] anti-amplification ceiling
/// (`CS-37`).
///
/// Each line's leading bracket chain is pre-scanned without allocation before reserving output
/// capacity; if expanding a line's chain would exceed the remaining ceiling, that line fails
/// closed atomically by leaving its content after the row prefix completely literal.
pub fn decode_indented_read_brackets(body: &str, numbered_rows: bool) -> String {
    let mut out = String::with_capacity(body.len());
    let mut total_decoded: usize = 0;

    for (line_idx, line) in body.split('\n').enumerate() {
        if line_idx > 0 {
            out.push('\n');
        }
        let (prefix, after_prefix) = if numbered_rows {
            split_row_prefix(line).unwrap_or(("", line))
        } else {
            ("", line)
        };
        out.push_str(prefix);

        let remaining_budget = MAX_TOTAL_DECODED_INDENT_CHARS.saturating_sub(total_decoded);
        let mut scan_rest = after_prefix;
        let mut line_decoded: usize = 0;
        let mut budget_exceeded = false;

        while let Some((chunk_chars, next_rest)) = scan_leading_count_bracket(scan_rest) {
            match line_decoded.checked_add(chunk_chars) {
                Some(next_total) if next_total <= remaining_budget => {
                    line_decoded = next_total;
                    scan_rest = next_rest;
                }
                _ => {
                    budget_exceeded = true;
                    break;
                }
            }
        }

        if budget_exceeded {
            out.push_str(after_prefix);
            continue;
        }

        if line_decoded > 0 {
            out.reserve(line_decoded);
            total_decoded = total_decoded.saturating_add(line_decoded);
            let mut emit_rest = after_prefix;
            while emit_rest.len() > scan_rest.len() {
                let Some((_, next_rest)) =
                    parse_leading_count_bracket_with(emit_rest, |fill_char, count| {
                        for _ in 0..count {
                            out.push(fill_char);
                        }
                    })
                else {
                    break;
                };
                emit_rest = next_rest;
            }
        }

        let tail = scan_rest.strip_prefix("[0]").unwrap_or(scan_rest);
        out.push_str(tail);
    }
    out
}

fn extract_read_header(text: &str) -> (Option<String>, &str) {
    let Some((first_line, after_first)) = text.split_once('\n') else {
        return (None, text);
    };
    if is_snapshot_header_line(first_line) {
        return (Some(first_line.to_owned()), after_first);
    }
    if first_line.starts_with('[') && first_line.ends_with(']') {
        if let Some((second_line, after_second)) = after_first.split_once('\n') {
            if is_snapshot_header_line(second_line) {
                let combined = format!("{first_line}\n{second_line}");
                return (Some(combined), after_second);
            }
        }
    }
    (None, text)
}

fn is_snapshot_header_line(line: &str) -> bool {
    let Some(inner) = line
        .strip_prefix('[')
        .and_then(|trimmed| trimmed.strip_suffix(']'))
    else {
        return false;
    };
    let Some((path_part, tag_part)) = inner.rsplit_once('#') else {
        return false;
    };
    !path_part.is_empty() && is_snapshot_tag(tag_part)
}

fn detect_numbered_rows(rest: &str) -> bool {
    let mut lines = rest.split('\n');
    let Some(mut first) = lines.next() else {
        return false;
    };
    if first.starts_with('[') && first.ends_with(']') && parse_row_number_bounds(first).is_none() {
        let Some(next_line) = lines.next() else {
            return false;
        };
        first = next_line;
    }
    let Some((_, first_end)) = parse_row_number_bounds(first) else {
        return false;
    };
    let Some(mut second) = lines.next() else {
        return false;
    };
    let mut saw_ellipsis = false;
    if second == BRACKET_CONTEXT_ELLIPSIS {
        saw_ellipsis = true;
        let Some(next_line) = lines.next() else {
            return false;
        };
        second = next_line;
    }
    let Some((second_start, _)) = parse_row_number_bounds(second) else {
        return false;
    };
    if saw_ellipsis {
        second_start > first_end.saturating_add(1)
    } else {
        second_start == first_end.saturating_add(1)
    }
}

fn parse_row_number_bounds(line: &str) -> Option<(u64, u64)> {
    let (prefix, _) = split_row_prefix(line)?;
    let digits_only = prefix
        .strip_suffix(':')
        .or_else(|| prefix.strip_suffix('|'))?;
    if let Some((start_str, end_str)) = digits_only.split_once('-') {
        let start = start_str.parse::<u64>().ok()?;
        let end = end_str.parse::<u64>().ok()?;
        Some((start, end))
    } else {
        let num = digits_only.parse::<u64>().ok()?;
        Some((num, num))
    }
}

fn split_row_prefix(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    let mut idx: usize = 0;
    while bytes.get(idx).is_some_and(u8::is_ascii_digit) {
        idx = idx.saturating_add(1);
    }
    if idx == 0 {
        return None;
    }
    if bytes.get(idx) == Some(&b'-') {
        idx = idx.saturating_add(1);
        let second_start = idx;
        while bytes.get(idx).is_some_and(u8::is_ascii_digit) {
            idx = idx.saturating_add(1);
        }
        if idx == second_start {
            return None;
        }
    }
    if !matches!(bytes.get(idx), Some(b':' | b'|')) {
        return None;
    }
    idx = idx.saturating_add(1);
    line.split_at_checked(idx)
}

fn leading_indent_bytes(text: &str) -> usize {
    let mut len: usize = 0;
    for byte in text.bytes() {
        if byte == b' ' || byte == b'\t' {
            len = len.saturating_add(1);
        } else {
            break;
        }
    }
    len
}

fn append_chunked_indent_brackets(out: &mut String, indent: &str) {
    let mut rest = indent;
    while !rest.is_empty() {
        let chunk_len = rest.len().min(MAX_INDENT_BRACKET_CHARS);
        let Some((chunk, tail)) = rest.split_at_checked(chunk_len) else {
            break;
        };
        append_indent_bracket(out, chunk);
        rest = tail;
    }
}

fn append_indent_bracket(out: &mut String, indent: &str) {
    out.push('[');
    let mut chars = indent.chars().peekable();
    while let Some(ch) = chars.next() {
        let mut run_len: usize = 1;
        while chars.peek() == Some(&ch) {
            chars.next();
            run_len = run_len.saturating_add(1);
        }
        let symbol = if ch == '\t' { '\u{00BB}' } else { '\u{00B7}' };
        out.push(symbol);
        out.push_str(&run_len.to_string());
    }
    out.push(']');
}

fn needs_zero_bracket_escape(text: &str) -> bool {
    if starts_with_count_bracket(text) {
        return true;
    }
    if let Some((_, after_inner_prefix)) = split_row_prefix(text) {
        return starts_with_count_bracket(after_inner_prefix);
    }
    false
}

fn starts_with_count_bracket(text: &str) -> bool {
    if text.starts_with("[0]") {
        return true;
    }
    scan_leading_count_bracket(text).is_some()
}

fn scan_leading_count_bracket(text: &str) -> Option<(usize, &str)> {
    parse_leading_count_bracket_with(text, |_, _| {})
}

fn parse_leading_count_bracket_with<F>(text: &str, mut on_run: F) -> Option<(usize, &str)>
where
    F: FnMut(char, usize),
{
    let inner_and_rest = text.strip_prefix('[')?;
    let close_pos = inner_and_rest.find(']')?;
    let (inner, after_close) = inner_and_rest.split_at_checked(close_pos)?;
    let remainder = after_close.strip_prefix(']')?;
    if inner.is_empty() {
        return None;
    }

    let mut total_chars: usize = 0;
    let mut chars = inner.chars().peekable();
    while let Some(marker) = chars.next() {
        let fill_char = match marker {
            '\u{00BB}' => '\t',
            '\u{00B7}' => ' ',
            _ => return None,
        };
        let mut count: usize = 0;
        let mut saw_digit = false;
        while let Some(&digit_ch) = chars.peek() {
            if digit_ch.is_ascii_digit() {
                let digit = digit_ch.to_digit(10)?;
                let digit_usize = usize::try_from(digit).ok()?;
                count = count.checked_mul(10)?.checked_add(digit_usize)?;
                if count > MAX_INDENT_BRACKET_CHARS {
                    return None;
                }
                saw_digit = true;
                chars.next();
            } else {
                break;
            }
        }
        if !saw_digit || count == 0 {
            return None;
        }
        total_chars = total_chars.checked_add(count)?;
        if total_chars > MAX_INDENT_BRACKET_CHARS {
            return None;
        }
        on_run(fill_char, count);
    }

    Some((total_chars, remainder))
}
