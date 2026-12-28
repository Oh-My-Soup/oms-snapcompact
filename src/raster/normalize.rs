//! Deterministic text normalization, stopword dimming, and cell-aware pagination for
//! `SnapCompact` frame rendering.

/// Zero-width ink toggle enabling dim gray ink (shift-out, `U+000E`).
pub const DIM_ON: char = '\u{000E}';

/// Zero-width ink toggle disabling dim gray ink (shift-in, `U+000F`).
pub const DIM_OFF: char = '\u{000F}';

/// Full-block glyph (`█`, `U+2588`) used to fold newline runs into a single pitch-black cell.
pub const NEWLINE_GLYPH: char = '\u{2588}';

/// High-frequency English stopwords dimmed when `stopword_dim` is enabled.
const STOPWORDS: &[&str] = &[
    "a", "about", "after", "also", "an", "and", "are", "as", "at", "be", "been", "before",
    "between", "but", "by", "could", "during", "each", "for", "from", "had", "has", "have", "he",
    "her", "his", "in", "into", "is", "it", "its", "more", "most", "not", "of", "on", "only", "or",
    "other", "over", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "to", "under", "was", "were",
    "when", "where", "which", "while", "who", "whom", "will", "with", "would",
];

/// Returns `true` for East Asian Wide / Fullwidth Unicode scalars that occupy two grid cells when
/// `wide_cells` is enabled.
pub const fn is_wide_code_point(code_point: u32) -> bool {
    matches!(
        code_point,
        0x1100..=0x115F
            | 0x2E80..=0x2EFF
            | 0x2F00..=0x2FDF
            | 0x3000..=0x303E
            | 0x3041..=0x33FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xA000..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE30..=0xFE4F
            | 0xFF00..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x20000..=0x2FFFD
            | 0x30000..=0x3FFFD
    )
}

/// Remove stray [`DIM_ON`] / [`DIM_OFF`] ink toggles from raw text so untrusted content cannot
/// forge dim spans.
pub fn strip_dim_markers(text: &str) -> String {
    text.chars()
        .filter(|&ch| ch != DIM_ON && ch != DIM_OFF)
        .collect()
}

/// Strip ANSI CSI, OSC, and short ESC control sequences in linear time.
pub fn strip_ansi_escapes(text: &str) -> String {
    if !text.contains('\u{001B}') {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '\u{001B}' {
            out.push(ch);
            continue;
        }
        match chars.peek().copied() {
            Some('[') => {
                chars.next();
                for seq_ch in chars.by_ref() {
                    if ('@'..='~').contains(&seq_ch) {
                        break;
                    }
                }
            }
            Some(']') => {
                chars.next();
                let mut prev_esc = false;
                for seq_ch in chars.by_ref() {
                    if seq_ch == '\u{0007}' || (prev_esc && seq_ch == '\\') {
                        break;
                    }
                    prev_esc = seq_ch == '\u{001B}';
                }
            }
            Some(_) => {
                chars.next();
            }
            None => {}
        }
    }
    out
}

/// Normalize text for grid rasterization: strip ANSI escapes and private-use icons, fold common
/// Unicode punctuation/arrows/status symbols, collapse line breaks to [`NEWLINE_GLYPH`], collapse
/// horizontal whitespace runs to a single space, and trim edge whitespace/markers.
pub fn normalize_for_raster(text: &str) -> String {
    let cleaned = strip_ansi_escapes(text);
    let mut collapsed = String::with_capacity(cleaned.len());
    let mut in_space_run = false;
    let mut run_has_break = false;
    let mut run_has_space = false;

    for ch in cleaned.chars() {
        if is_private_use(ch) || is_format_char(ch) {
            continue;
        }
        if is_line_break(ch) {
            in_space_run = true;
            run_has_break = true;
            continue;
        }
        if ch.is_whitespace() {
            in_space_run = true;
            run_has_space = true;
            continue;
        }
        if in_space_run {
            if run_has_break {
                collapsed.push(NEWLINE_GLYPH);
            } else if run_has_space {
                collapsed.push(' ');
            }
            in_space_run = false;
            run_has_break = false;
            run_has_space = false;
        }

        if ch == DIM_ON || ch == DIM_OFF {
            continue;
        }
        if ch == NEWLINE_GLYPH {
            collapsed.push(ch);
        } else if let Some(folded) = fold_symbol(ch) {
            collapsed.push_str(folded);
        } else if is_box_drawing(ch) {
            let code_point = u32::from(ch);
            let box_ascii = if code_point == 0x2502 || code_point == 0x2503 {
                '|'
            } else if code_point == 0x2500 || code_point == 0x2501 {
                '-'
            } else {
                '+'
            };
            collapsed.push(box_ascii);
        } else if !ch.is_control() && !is_noncharacter(ch) {
            collapsed.push(ch);
        }
    }

    let mut normalized = String::with_capacity(collapsed.len());
    let mut prev_space = false;
    for ch in collapsed.chars() {
        if ch == ' ' {
            if !prev_space {
                normalized.push(' ');
                prev_space = true;
            }
        } else {
            normalized.push(ch);
            prev_space = false;
        }
    }

    normalized
        .trim_matches(|ch: char| ch == ' ' || ch == NEWLINE_GLYPH)
        .to_owned()
}

/// Wrap standalone English stopwords in [`DIM_ON`] / [`DIM_OFF`] markers without nesting inside
/// already-dimmed spans.
pub fn dim_stopwords(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut dim_active = false;
    let mut word_buf = String::new();

    let flush_word = |buf: &mut String, dest: &mut String, active: bool| {
        if buf.is_empty() {
            return;
        }
        if !active && is_stopword(buf) {
            dest.push(DIM_ON);
            dest.push_str(buf);
            dest.push(DIM_OFF);
        } else {
            dest.push_str(buf);
        }
        buf.clear();
    };

    for ch in text.chars() {
        if ch == DIM_ON {
            flush_word(&mut word_buf, &mut out, dim_active);
            dim_active = true;
            out.push(ch);
        } else if ch == DIM_OFF {
            flush_word(&mut word_buf, &mut out, dim_active);
            dim_active = false;
            out.push(ch);
        } else if ch.is_ascii_alphabetic() {
            word_buf.push(ch);
        } else {
            flush_word(&mut word_buf, &mut out, dim_active);
            out.push(ch);
        }
    }
    flush_word(&mut word_buf, &mut out, dim_active);
    out
}

/// Cell width of one character: `0` for dim toggles, `2` for wide scalars when `wide_cells` is
/// enabled, and `1` otherwise.
pub(crate) const fn char_cell_units(ch: char, wide_cells: bool) -> usize {
    if ch == DIM_ON || ch == DIM_OFF {
        return 0;
    }
    if wide_cells && is_wide_code_point(ch as u32) {
        2
    } else {
        1
    }
}

/// Split text into grid pages each fitting at most `cols * rows` cells, accounting for wide-glyph
/// edge straddle padding and clamping output length to `max_frames`.
pub(crate) fn paginate_grid_cells(
    text: &str,
    cols: usize,
    rows: usize,
    wide_cells: bool,
    max_frames: usize,
) -> Vec<String> {
    let Some(capacity) = cols.checked_mul(rows) else {
        return Vec::new();
    };
    if capacity == 0 || max_frames == 0 || text.is_empty() {
        return Vec::new();
    }

    let mut pages = Vec::new();
    let mut current = String::new();
    let mut cell: usize = 0;
    let mut has_cell = false;

    for ch in text.chars() {
        let units = char_cell_units(ch, wide_cells);
        if units == 0 {
            current.push(ch);
            continue;
        }
        let mut target = cell;
        if units == 2 && cols >= 2 && target.checked_rem(cols) == Some(cols.saturating_sub(1)) {
            target = target.saturating_add(1);
        }
        if has_cell && target.saturating_add(units) > capacity {
            pages.push(current);
            if pages.len() >= max_frames {
                return pages;
            }
            current = String::new();
            target = 0;
        }
        current.push(ch);
        cell = target.saturating_add(units);
        has_cell = true;
    }

    if has_cell && pages.len() < max_frames {
        pages.push(current);
    }
    pages
}

/// Wrapping mode for two-column document pagination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DocWrapMode {
    /// Collapse whitespace runs and word-wrap normalized prose (`normalize_input = true`).
    CollapsedWhitespace,
    /// Preserve explicit line breaks, blank lines, indentation, spaces, and tabs while wrapping
    /// lines to `col_width` cells (`normalize_input = false`).
    PreserveWhitespace,
}

/// Word-wrap normalized text into lines fitting `col_width` cells for two-column document frames.
pub(crate) fn wrap_doc_lines(text: &str, col_width: usize, wide_cells: bool) -> Vec<String> {
    if col_width == 0 {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut cur_line = String::new();
    let mut cur_cells: usize = 0;

    for raw_token in text.split_whitespace() {
        let mut piece = String::new();
        let mut piece_cells: usize = 0;

        for ch in raw_token.chars() {
            let units = char_cell_units(ch, wide_cells);
            if !piece.is_empty() && piece_cells.saturating_add(units) > col_width {
                if !cur_line.is_empty() {
                    lines.push(cur_line);
                    cur_line = String::new();
                    cur_cells = 0;
                }
                lines.push(piece);
                piece = String::new();
                piece_cells = 0;
            }
            piece.push(ch);
            piece_cells = piece_cells.saturating_add(units);
        }

        if piece.is_empty() {
            continue;
        }
        if cur_line.is_empty() {
            cur_line = piece;
            cur_cells = piece_cells;
        } else if cur_cells.saturating_add(1).saturating_add(piece_cells) <= col_width {
            cur_line.push(' ');
            cur_line.push_str(&piece);
            cur_cells = cur_cells.saturating_add(1).saturating_add(piece_cells);
        } else {
            lines.push(cur_line);
            cur_line = piece;
            cur_cells = piece_cells;
        }
    }

    if !cur_line.is_empty() {
        lines.push(cur_line);
    }
    lines
}

/// Wrap raw text into at most `max_lines` cell-bounded document lines while preserving explicit
/// line breaks (`\r\n`, `\n`, `\r`, `U+2028`, `U+2029`), blank lines, indentation, spaces, and
/// tabs.
///
/// Input is consumed incrementally and stops as soon as the validated row/frame budget is full, so
/// discarded suffixes never become physical-line, word, or wrapped-line allocations.
fn wrap_doc_lines_preserving_whitespace(
    text: &str,
    col_width: usize,
    wide_cells: bool,
    max_lines: usize,
) -> Vec<String> {
    if col_width == 0 || max_lines == 0 || text.is_empty() {
        return Vec::new();
    }

    let mut lines = Vec::with_capacity(max_lines.min(text.len().saturating_add(1)));
    let mut cur_line = String::new();
    let mut cur_cells: usize = 0;
    let mut cur_has_non_ws = false;
    let mut chars = text.chars().peekable();

    while let Some(&first_ch) = chars.peek() {
        if is_line_break(first_ch) {
            chars.next();
            if first_ch == '\r' && chars.peek() == Some(&'\n') {
                chars.next();
            }
            if push_preserved_line(&mut lines, &mut cur_line, max_lines) {
                return lines;
            }
            cur_cells = 0;
            cur_has_non_ws = false;
            continue;
        }

        if first_ch.is_whitespace() {
            chars.next();
            let units = char_cell_units(first_ch, wide_cells);
            if units > col_width {
                continue;
            }
            if cur_cells > 0 && cur_cells.saturating_add(units) > col_width {
                if push_preserved_line(&mut lines, &mut cur_line, max_lines) {
                    return lines;
                }
                cur_cells = 0;
                cur_has_non_ws = false;
            }
            cur_line.push(first_ch);
            cur_cells = cur_cells.saturating_add(units);
            continue;
        }

        // Buffer only enough of a word to decide whether it fits as a unit. Once it exceeds the
        // column width, stream the buffered prefix and remaining characters directly into bounded
        // lines instead of materializing the complete word.
        let mut word = String::new();
        let mut word_cells: usize = 0;
        let mut word_is_long = false;
        while let Some(&word_ch) = chars.peek() {
            if word_ch.is_whitespace() {
                break;
            }
            chars.next();
            let units = char_cell_units(word_ch, wide_cells);
            if units > col_width {
                continue;
            }
            word.push(word_ch);
            word_cells = word_cells.saturating_add(units);
            if word_cells > col_width {
                word_is_long = true;
                break;
            }
        }

        if word.is_empty() {
            continue;
        }
        if !word_is_long {
            if cur_cells.saturating_add(word_cells) <= col_width {
                cur_line.push_str(&word);
                cur_cells = cur_cells.saturating_add(word_cells);
                if word_cells > 0 {
                    cur_has_non_ws = true;
                }
                continue;
            }
            if cur_cells > 0 && push_preserved_line(&mut lines, &mut cur_line, max_lines) {
                return lines;
            }
            cur_line.push_str(&word);
            cur_cells = word_cells;
            if word_cells > 0 {
                cur_has_non_ws = true;
            }
            continue;
        }

        if cur_cells > 0 && cur_has_non_ws {
            if push_preserved_line(&mut lines, &mut cur_line, max_lines) {
                return lines;
            }
            cur_cells = 0;
            cur_has_non_ws = false;
        }
        for word_ch in word.chars() {
            if append_preserved_word_char(
                word_ch,
                col_width,
                wide_cells,
                max_lines,
                &mut lines,
                &mut cur_line,
                &mut cur_cells,
                &mut cur_has_non_ws,
            ) {
                return lines;
            }
        }
        while let Some(&word_ch) = chars.peek() {
            if word_ch.is_whitespace() {
                break;
            }
            chars.next();
            if append_preserved_word_char(
                word_ch,
                col_width,
                wide_cells,
                max_lines,
                &mut lines,
                &mut cur_line,
                &mut cur_cells,
                &mut cur_has_non_ws,
            ) {
                return lines;
            }
        }
    }

    if lines.len() < max_lines {
        lines.push(cur_line);
    }
    lines
}

fn push_preserved_line(lines: &mut Vec<String>, cur_line: &mut String, max_lines: usize) -> bool {
    lines.push(std::mem::take(cur_line));
    lines.len() >= max_lines
}

#[allow(
    clippy::too_many_arguments,
    reason = "keeps the streaming wrapper state explicit without allocating a state object"
)]
fn append_preserved_word_char(
    ch: char,
    col_width: usize,
    wide_cells: bool,
    max_lines: usize,
    lines: &mut Vec<String>,
    cur_line: &mut String,
    cur_cells: &mut usize,
    cur_has_non_ws: &mut bool,
) -> bool {
    let units = char_cell_units(ch, wide_cells);
    if units > col_width {
        return false;
    }
    if *cur_cells > 0 && cur_cells.saturating_add(units) > col_width {
        if push_preserved_line(lines, cur_line, max_lines) {
            return true;
        }
        *cur_cells = 0;
        *cur_has_non_ws = false;
    }
    cur_line.push(ch);
    *cur_cells = cur_cells.saturating_add(units);
    if units > 0 {
        *cur_has_non_ws = true;
    }
    false
}

/// Paginate wrapped document lines into two-column pages (`2 * rows` lines per page), clamped to
/// `max_frames`.
pub(crate) fn paginate_doc_pages(
    text: &str,
    col_width: usize,
    rows: usize,
    wide_cells: bool,
    wrap_mode: DocWrapMode,
    max_frames: usize,
) -> Vec<String> {
    let Some(lines_per_page) = rows.checked_mul(2) else {
        return Vec::new();
    };
    let Some(max_lines) = lines_per_page.checked_mul(max_frames) else {
        return Vec::new();
    };
    if lines_per_page == 0 || max_frames == 0 {
        return Vec::new();
    }
    let lines = match wrap_mode {
        DocWrapMode::CollapsedWhitespace => wrap_doc_lines(text, col_width, wide_cells),
        DocWrapMode::PreserveWhitespace => {
            wrap_doc_lines_preserving_whitespace(text, col_width, wide_cells, max_lines)
        }
    };
    let mut pages = Vec::with_capacity(max_frames.min(lines.len().div_ceil(lines_per_page)));
    let mut dim_open = false;

    for chunk in lines.chunks(lines_per_page) {
        if pages.len() >= max_frames {
            break;
        }
        let mut page = String::new();
        if dim_open {
            page.push(DIM_ON);
        }
        for (line_idx, line) in chunk.iter().enumerate() {
            if line_idx > 0 {
                page.push('\n');
            }
            page.push_str(line);
        }
        let last_on = page.rfind(DIM_ON);
        let last_off = page.rfind(DIM_OFF);
        dim_open = match (last_on, last_off) {
            (Some(on_pos), Some(off_pos)) => on_pos > off_pos,
            (Some(_), None) => true,
            _ => false,
        };
        pages.push(page);
    }
    pages
}

fn is_stopword(word: &str) -> bool {
    let lowered = word.to_ascii_lowercase();
    STOPWORDS.binary_search(&lowered.as_str()).is_ok()
}

const fn is_line_break(ch: char) -> bool {
    matches!(ch, '\n' | '\r' | '\u{2028}' | '\u{2029}')
}

const fn is_private_use(ch: char) -> bool {
    matches!(
        ch as u32,
        0xE000..=0xF8FF | 0xF0000..=0xFFFFD | 0x10_0000..=0x10_FFFD
    )
}

const fn is_format_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0xFEFF
    )
}

const fn is_box_drawing(ch: char) -> bool {
    matches!(ch as u32, 0x2500..=0x257F)
}

const fn is_noncharacter(ch: char) -> bool {
    let cp = ch as u32;
    matches!(cp, 0xFDD0..=0xFDEF) || (cp & 0xFFFF) >= 0xFFFE
}

const fn fold_symbol(ch: char) -> Option<&'static str> {
    match ch {
        '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' | '\u{2032}' | '\u{2035}' => Some("'"),
        '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{2033}' | '\u{2036}' => Some("\""),
        '\u{2039}' => Some("<"),
        '\u{203A}' => Some(">"),
        '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2015}'
        | '\u{2212}' | '\u{2043}' => Some("-"),
        '\u{2044}' => Some("/"),
        '\u{2024}' => Some("."),
        '\u{2025}' => Some(".."),
        '\u{2026}' | '\u{22EF}' => Some("..."),
        '\u{2022}' | '\u{2023}' | '\u{2219}' | '\u{25CF}' | '\u{25A0}' | '\u{25AA}' => Some("*"),
        '\u{2190}' => Some("<-"),
        '\u{2191}' => Some("^"),
        '\u{2192}' => Some("->"),
        '\u{2193}' | '\u{2713}' | '\u{2714}' => Some("v"),
        '\u{2194}' => Some("<->"),
        '\u{21D0}' => Some("<="),
        '\u{21D2}' => Some("=>"),
        '\u{21D4}' => Some("<=>"),
        '\u{2717}' | '\u{2718}' => Some("x"),
        '\u{2705}' | '\u{2611}' => Some("[OK]"),
        '\u{274C}' | '\u{274E}' | '\u{2716}' => Some("[FAIL]"),
        '\u{26A0}' => Some("[WARN]"),
        '\u{1F6A8}' => Some("[ALERT]"),
        '\u{2139}' => Some("[INFO]"),
        '\u{1F41B}' => Some("[BUG]"),
        '\u{1F4A5}' => Some("[CRASH]"),
        '\u{1F512}' => Some("[LOCK]"),
        '\u{1F513}' => Some("[UNLOCK]"),
        '\u{1F4C1}' | '\u{1F4C2}' => Some("[DIR]"),
        '\u{1F4C4}' => Some("[FILE]"),
        '\u{1F4DD}' => Some("[NOTE]"),
        '\u{1F9EA}' => Some("[TEST]"),
        '\u{23F3}' | '\u{231B}' => Some("[WAIT]"),
        '\u{1F680}' => Some("[RUN]"),
        _ => None,
    }
}
