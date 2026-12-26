//! Deterministic local algorithmic turn/cell relevance ranker (`LocalRelevanceRanker`).
//!
//! Provides a pure-Rust, offline, zero-float contextual relevance scorer with turn-neighborhood
//! coherence smoothing and recency anchoring. Zero remote network or cloud service dependencies.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{
    error::SnapcompactError,
    smolscan::cell::{SmolscanCell, SmolscanCellKind, SmolscanMark, SmolscanRecordKind},
};

/// Stopwords ignored when extracting distinctive lexical terms from a followup query.
const QUERY_STOP_WORDS: &[&str] = &[
    "about", "all", "also", "and", "are", "bad", "can", "could", "did", "for", "from", "had",
    "has", "have", "how", "into", "just", "let", "lets", "make", "more", "not", "now", "one",
    "pretty", "should", "still", "that", "the", "their", "there", "they", "thing", "this", "was",
    "were", "what", "when", "where", "which", "why", "with", "would", "you",
];

/// Tunable integer permille weights for [`LocalRelevanceRanker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalRankerConfig {
    /// Weight of chronological recency (`0..=1000` permille; default `180` = 18%).
    pub recency_weight_permille: u16,
    /// Minimum fraction of a turn's peak score shared with sibling cells (`0..=1000`; default `350`).
    pub turn_coherence_floor_permille: u16,
    /// Per-hit lexical relevance boost (`0..=1000`; default `220`).
    pub query_match_boost: u16,
    /// Relevance boost for cells containing tool errors or high-signal error lines (`0..=1000`).
    pub error_signal_boost: u16,
    /// Relevance boost for cells modifying workspace files (`0..=1000`).
    pub edit_signal_boost: u16,
    /// Baseline structural boost for user/assistant dialogue cells (`0..=1000`).
    pub dialogue_boost: u16,
}

impl Default for LocalRankerConfig {
    fn default() -> Self {
        Self {
            recency_weight_permille: 180,
            turn_coherence_floor_permille: 350,
            query_match_boost: 220,
            error_signal_boost: 180,
            edit_signal_boost: 120,
            dialogue_boost: 100,
        }
    }
}

impl LocalRankerConfig {
    /// Validate integer permille bounds (`<= 1000`).
    pub fn validate(&self) -> Result<(), SnapcompactError> {
        for (field, value) in [
            ("recency_weight_permille", self.recency_weight_permille),
            (
                "turn_coherence_floor_permille",
                self.turn_coherence_floor_permille,
            ),
            ("query_match_boost", self.query_match_boost),
            ("error_signal_boost", self.error_signal_boost),
            ("edit_signal_boost", self.edit_signal_boost),
            ("dialogue_boost", self.dialogue_boost),
        ] {
            if value > 1_000 {
                return Err(SnapcompactError::InvalidConfig {
                    field,
                    reason: format!("permille value must be within 0..=1000, got {value}"),
                });
            }
        }
        Ok(())
    }
}

/// Deterministic relevance score (`0..=1000` permille) assigned to one [`SmolscanCell`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankedCellScore {
    pub cell_id: usize,
    pub turn_index: usize,
    pub score_permille: u16,
    pub query_hits: usize,
    pub has_error: bool,
    pub has_edit: bool,
}

/// Pure-Rust local algorithmic relevance ranker for contextual compaction.
#[derive(Debug, Clone, Default)]
pub struct LocalRelevanceRanker {
    config: LocalRankerConfig,
}

impl LocalRelevanceRanker {
    /// Construct a validated [`LocalRelevanceRanker`].
    pub fn new(config: LocalRankerConfig) -> Result<Self, SnapcompactError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Borrow the active ranker weights.
    pub const fn config(&self) -> &LocalRankerConfig {
        &self.config
    }

    /// Extract up to 24 distinctive lowercase query terms for lexical matching and trimming.
    pub fn extract_query_terms(query: &str) -> Vec<String> {
        let mut seen = BTreeSet::new();
        let mut terms = Vec::new();
        for raw in query
            .split(|ch: char| !(ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '/' | '-')))
        {
            if raw.len() < 3 {
                continue;
            }
            let term = raw.to_ascii_lowercase();
            if QUERY_STOP_WORDS.binary_search(&term.as_str()).is_ok() {
                continue;
            }
            if seen.insert(term.clone()) {
                terms.push(term);
                if terms.len() >= 24 {
                    break;
                }
            }
        }
        terms
    }

    /// Rank all `cells` deterministically against an optional followup `query`.
    ///
    /// Returns one [`RankedCellScore`] per cell in the original chronological cell order.
    pub fn rank_cells(&self, cells: &[SmolscanCell], query: Option<&str>) -> Vec<RankedCellScore> {
        if cells.is_empty() {
            return Vec::new();
        }
        let query_terms = query.map_or_default(Self::extract_query_terms);

        // Pass 1: compute per-cell raw semantic/structural signal scores in `0..=1000`.
        let mut raw_entries: Vec<(usize, usize, u16, usize, bool, bool)> =
            Vec::with_capacity(cells.len());
        let mut turn_peak: BTreeMap<usize, u16> = BTreeMap::new();

        for cell in cells {
            let corpus = build_cell_search_corpus(cell);
            let query_hits = query_terms
                .iter()
                .filter(|term| corpus.contains(term.as_str()))
                .count();
            let has_error = !cell.anchors.errors.is_empty()
                || cell.records.iter().any(|rec| rec.is_error)
                || contains_high_signal_error(&corpus);
            let has_edit = !cell.anchors.modified_files.is_empty();
            let has_code_signal = contains_code_declaration_or_diff(&corpus);
            let is_dialogue = matches!(
                cell.kind,
                SmolscanCellKind::Turn | SmolscanCellKind::Dialogue
            );

            let mut raw_score: u32 = 120;
            let hit_boost = u32::try_from(query_hits.min(4))
                .unwrap_or(4)
                .saturating_mul(u32::from(self.config.query_match_boost));
            raw_score = raw_score.saturating_add(hit_boost);
            if has_error {
                raw_score = raw_score.saturating_add(u32::from(self.config.error_signal_boost));
            }
            if has_edit {
                raw_score = raw_score.saturating_add(u32::from(self.config.edit_signal_boost));
            }
            if is_dialogue {
                raw_score = raw_score.saturating_add(u32::from(self.config.dialogue_boost));
            }
            if has_code_signal {
                raw_score = raw_score.saturating_add(60);
            }
            if !cell.anchors.commands.is_empty() {
                raw_score = raw_score.saturating_add(40);
            }
            let clamped = u16::try_from(raw_score.min(1_000)).unwrap_or(1_000);

            let peak_entry = turn_peak.entry(cell.turn_index).or_insert(0);
            if clamped > *peak_entry {
                *peak_entry = clamped;
            }
            raw_entries.push((
                cell.id,
                cell.turn_index,
                clamped,
                query_hits,
                has_error,
                has_edit,
            ));
        }

        // Pass 2: apply turn-neighborhood coherence floor and recency blend in integer permille.
        let last_idx = cells.len().saturating_sub(1);
        let recency_weight = u32::from(self.config.recency_weight_permille);
        let semantic_weight = 1_000u32.saturating_sub(recency_weight);
        let coherence_floor_permille = u32::from(self.config.turn_coherence_floor_permille);

        let mut ranked = Vec::with_capacity(cells.len());
        for (pos, &(cell_id, turn_index, raw_score, query_hits, has_error, has_edit)) in
            raw_entries.iter().enumerate()
        {
            let peer_peak = u32::from(turn_peak.get(&turn_index).copied().unwrap_or(0));
            let peer_floor = peer_peak
                .saturating_mul(coherence_floor_permille)
                .checked_div(1_000)
                .unwrap_or(0);
            let semantic = u32::from(raw_score).max(peer_floor);
            let recency = if last_idx == 0 {
                1_000u32
            } else {
                u32::try_from(
                    pos.saturating_mul(1_000)
                        .checked_div(last_idx)
                        .unwrap_or(1_000),
                )
                .unwrap_or(1_000)
            };
            let blended = semantic
                .saturating_mul(semantic_weight)
                .saturating_add(recency.saturating_mul(recency_weight))
                .checked_div(1_000)
                .unwrap_or(0)
                .min(1_000);
            let score_permille = u16::try_from(blended).unwrap_or(1_000);

            ranked.push(RankedCellScore {
                cell_id,
                turn_index,
                score_permille,
                query_hits,
                has_error,
                has_edit,
            });
        }

        ranked
    }

    /// Select cells to keep verbatim within `char_budget` using deterministic local scores.
    ///
    /// Used when no external selector is configured, or when a selector fails or yields no marks.
    pub fn select_marks_within_budget(
        &self,
        cells: &[SmolscanCell],
        query: Option<&str>,
        char_budget: usize,
    ) -> BTreeMap<usize, SmolscanMark> {
        let mut marks = BTreeMap::new();
        if cells.is_empty() || char_budget == 0 {
            return marks;
        }
        let scores = self.rank_cells(cells, query);
        let cell_by_id: BTreeMap<usize, &SmolscanCell> =
            cells.iter().map(|cell| (cell.id, cell)).collect();

        let mut order: Vec<&RankedCellScore> = scores.iter().collect();
        order.sort_by(|left, right| {
            right
                .score_permille
                .cmp(&left.score_permille)
                .then_with(|| right.cell_id.cmp(&left.cell_id))
        });

        let mut remaining = char_budget
            .saturating_mul(80)
            .checked_div(100)
            .unwrap_or(char_budget)
            .max(1);

        for scored in order {
            let Some(cell) = cell_by_id.get(&scored.cell_id) else {
                continue;
            };
            let cap = if cell.kind == SmolscanCellKind::Tools {
                40_000
            } else {
                20_000
            };
            let cost = cell.char_count.min(cap).max(1);
            if cost <= remaining || marks.is_empty() {
                marks.insert(cell.id, SmolscanMark { note: None });
                remaining = remaining.saturating_sub(cost);
            }
            if remaining == 0 {
                break;
            }
        }

        marks
    }
}

fn build_cell_search_corpus(cell: &SmolscanCell) -> String {
    let mut parts = Vec::new();
    for rec in &cell.records {
        let sample: String = rec.text.chars().take(4_000).collect();
        parts.push(sample);
        if let Some(args) = &rec.args_summary {
            parts.push(args.clone());
        }
        if let Some(cmd) = &rec.bash_command {
            parts.push(cmd.clone());
        }
        if matches!(rec.kind, SmolscanRecordKind::ToolCall) {
            if let Some(read_path) = &rec.read_path {
                parts.push(read_path.clone());
            }
            parts.extend(rec.modified_paths.iter().cloned());
        }
    }
    parts.extend(cell.anchors.errors.iter().cloned());
    parts.extend(cell.anchors.identifiers.iter().cloned());
    parts.join("\n").to_ascii_lowercase()
}

fn contains_high_signal_error(lower_corpus: &str) -> bool {
    const SIGNALS: [&str; 6] = [
        "error:",
        "failed",
        "panic",
        "exception",
        "traceback",
        "assertion",
    ];
    SIGNALS.iter().any(|needle| lower_corpus.contains(needle))
}

fn contains_code_declaration_or_diff(lower_corpus: &str) -> bool {
    lower_corpus.lines().any(|line| {
        let trimmed = line.trim_start();
        trimmed.starts_with("@@ ")
            || trimmed.starts_with("+++ ")
            || trimmed.starts_with("--- ")
            || trimmed.starts_with("pub fn ")
            || trimmed.starts_with("fn ")
            || trimmed.starts_with("pub struct ")
            || trimmed.starts_with("struct ")
            || trimmed.starts_with("impl ")
            || trimmed.starts_with("def ")
            || trimmed.starts_with("function ")
    })
}
