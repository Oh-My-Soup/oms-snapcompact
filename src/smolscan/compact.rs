//! End-to-end contextual compaction driver (`compact_with_smolscan`) enforcing Verus-verified
//! `oms-compaction-kernel` exchange-atomic cut invariants (`CS-41`, `R12`), mandatory
//! **redact-before-summarize** (`CS-55`), and offline local algorithmic fallback.

use std::collections::BTreeMap;

use async_trait::async_trait;
use oms_compaction_kernel::{
    CompactionKernelError, fits_hysteresis_budget, is_valid_exchange_cut,
    select_minimal_shake_stage, should_trigger_shake, validate_span_items,
};
use oms_contracts::{CanonicalMessage, ProjectionConstraints};
use oms_sdk::sanitize_terminal_text;
use serde::{Deserialize, Serialize};

use crate::{
    error::SnapcompactError,
    redaction::SnapRedactor,
    smolscan::{
        assemble::{assemble_marked_summary, build_selector_prompt},
        cell::{
            DEFAULT_OPEN_CELL_CHARS, MAX_SMOLSCAN_CELLS, SmolscanCell, SmolscanMark,
            build_cells_from_turns, estimate_tokens_from_chars, parse_smolscan_marks,
        },
        extract::{
            assign_exchange_group_ids, build_kernel_span_items, collect_protected_entries,
            estimate_canonical_message_tokens, format_kernel_stage, group_redacted_turns,
            locate_atomic_tail_cut,
        },
        ledger::SmolscanLedger,
        ranker::{LocalRankerConfig, LocalRelevanceRanker, RankedCellScore},
    },
};

/// Default target token budget for assembled smolscan transcripts.
pub const DEFAULT_SMOLSCAN_TARGET_TOKENS: u64 = 40_000;

/// Default context window ceiling checked against Verus-verified hysteresis predicates.
pub const DEFAULT_SMOLSCAN_CONTEXT_LIMIT: u64 = 50_000;

/// Default deterministic seed for Crockford base32 cell keys.
const DEFAULT_KEY_SEED: u64 = 0x534D_4F4C_5343_414E;

/// Configuration for [`compact_with_smolscan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmolscanConfig {
    /// Target delivered token budget for the compacted summary + live tail.
    pub target_tokens: u64,
    /// Context window ceiling checked against `oms-compaction-kernel` hysteresis predicates.
    pub context_limit: u64,
    /// Current monotonic `compaction_epoch` of the branch (incremented on compaction, `CS-41`).
    pub current_compaction_epoch: u64,
    /// Optional fencing expectation: if `Some(exp)` and `exp != current_compaction_epoch`, fail
    /// closed with [`SnapcompactError::CompactionInvariant`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_compaction_epoch: Option<u64>,
    /// Turns up to this character count remain a single open cell.
    pub open_cell_chars: usize,
    /// Maximum cells permitted (`1..=MAX_SMOLSCAN_CELLS`, `CS-37`).
    pub max_cells: usize,
    /// Minimum number of trailing user turns kept live verbatim (`>= 1`).
    pub min_kept_tail_turns: usize,
    /// Seed for generating collision-free 6-character Crockford base32 cell keys.
    pub key_seed: u64,
    /// Optional followup query guiding cell selection and query-aware trimming.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    /// Optional recovery artifact identifier embedded in folded omission stubs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_id: Option<String>,
    /// Local algorithmic ranker weights used for ranking and offline fallback.
    #[serde(default)]
    pub ranker_config: LocalRankerConfig,
}

impl Default for SmolscanConfig {
    fn default() -> Self {
        Self {
            target_tokens: DEFAULT_SMOLSCAN_TARGET_TOKENS,
            context_limit: DEFAULT_SMOLSCAN_CONTEXT_LIMIT,
            current_compaction_epoch: 0,
            expected_compaction_epoch: None,
            open_cell_chars: DEFAULT_OPEN_CELL_CHARS,
            max_cells: MAX_SMOLSCAN_CELLS,
            min_kept_tail_turns: 1,
            key_seed: DEFAULT_KEY_SEED,
            query: None,
            artifact_id: None,
            ranker_config: LocalRankerConfig::default(),
        }
    }
}

impl SmolscanConfig {
    /// Validate bounds and epoch fencing invariants fail-closed (`CS-36`, `CS-37`, `CS-41`).
    pub fn validate(&self) -> Result<u64, SnapcompactError> {
        if self.target_tokens == 0 {
            return Err(SnapcompactError::InvalidConfig {
                field: "target_tokens",
                reason: "must be at least 1".to_owned(),
            });
        }
        if self.context_limit == 0 {
            return Err(SnapcompactError::InvalidConfig {
                field: "context_limit",
                reason: "must be at least 1".to_owned(),
            });
        }
        if self.max_cells == 0 || self.max_cells > MAX_SMOLSCAN_CELLS {
            return Err(SnapcompactError::CellLimitExceeded {
                actual: self.max_cells,
                max: MAX_SMOLSCAN_CELLS,
            });
        }
        if self.min_kept_tail_turns == 0 {
            return Err(SnapcompactError::InvalidConfig {
                field: "min_kept_tail_turns",
                reason: "must keep at least 1 trailing turn live".to_owned(),
            });
        }
        if let Some(expected) = self.expected_compaction_epoch {
            if expected != self.current_compaction_epoch {
                return Err(SnapcompactError::CompactionInvariant(format!(
                    "stale compaction_epoch: expected {expected}, current {}",
                    self.current_compaction_epoch
                )));
            }
        }
        self.ranker_config.validate()?;
        self.current_compaction_epoch
            .checked_add(1)
            .ok_or(SnapcompactError::ArithmeticOverflow {
                context: "next compaction_epoch",
            })
    }
}

/// Redacted prompt payload handed to a [`SmolscanSelectorPort`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmolscanSelectionRequest {
    /// Pre-redacted line-protocol prompt listing ledger, live turn orientation, and cells.
    pub prompt: String,
    /// Number of markable cells included in `prompt`.
    pub cell_count: usize,
    /// Target keep budget in tokens.
    pub keep_token_budget: u64,
    /// Optional pre-redacted followup query.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
}

/// Async port for an optional lightweight cell-marking model (`@smol`) or local selector.
///
/// Implementations receive strictly pre-redacted text (`CS-55`) and return raw mark lines
/// (`<key>` or `<key>="note"`). Any failure cleanly degrades to [`LocalRelevanceRanker`].
#[async_trait]
pub trait SmolscanSelectorPort: Send + Sync {
    /// Stable identifier of this selector implementation.
    fn selector_id(&self) -> &str;

    /// Produce line-protocol keep marks for `request`.
    async fn select_marks(
        &self,
        request: SmolscanSelectionRequest,
    ) -> Result<String, SnapcompactError>;
}

/// Pure offline selector that always defers cleanly to [`LocalRelevanceRanker`].
#[derive(Debug, Clone, Copy, Default)]
pub struct LocalFallbackSelector;

#[async_trait]
impl SmolscanSelectorPort for LocalFallbackSelector {
    fn selector_id(&self) -> &'static str {
        "local-algorithmic-fallback"
    }

    async fn select_marks(
        &self,
        _request: SmolscanSelectionRequest,
    ) -> Result<String, SnapcompactError> {
        Ok(String::new())
    }
}

/// Verified `oms-compaction-kernel` hysteresis verdict for a smolscan compaction pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelHysteresisVerdict {
    /// Verified `oms-compaction-kernel::ShakeStage` selected for the span hierarchy.
    pub kernel_stage: String,
    /// Whether `oms-compaction-kernel::should_trigger_shake` was active prior to compaction.
    pub triggered_before: bool,
    /// Whether retained tokens satisfy Verus-verified `fits_hysteresis_budget`.
    pub fits_after: bool,
}

/// Complete immutable output of [`compact_with_smolscan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmolscanCompactionResult {
    /// Assembled, redacted ledger + marked transcript + folded drop stubs.
    pub summary: String,
    /// Concise status line describing kept vs rewritten cells.
    pub short_summary: String,
    /// Entry ID of the first kept live message (guaranteed exchange-atomic by `oms-compaction-kernel`).
    pub first_kept_entry_id: u64,
    /// Chronological entry IDs preserved verbatim in the live tail.
    pub kept_entry_ids: Vec<u64>,
    /// Chronological entry IDs compacted into `summary`.
    pub compacted_entry_ids: Vec<u64>,
    /// Next monotonic `compaction_epoch` (`current_compaction_epoch + 1`, `CS-41`).
    pub next_compaction_epoch: u64,
    /// Verified `oms-compaction-kernel` stage and hysteresis verdict.
    pub hysteresis: KernelHysteresisVerdict,
    /// Estimated tokens across all messages prior to compaction.
    pub tokens_before: u64,
    /// Estimated tokens across `summary` plus kept live tail after compaction.
    pub tokens_after: u64,
    /// Deterministic session ledger extracted from compacted cells.
    pub ledger: SmolscanLedger,
    /// Markable cells built from the redacted compacted prefix.
    pub cells: Vec<SmolscanCell>,
    /// Cell IDs kept verbatim.
    pub kept_cell_ids: Vec<usize>,
    /// Cell IDs replaced with concise factual notes.
    pub rewritten_cell_ids: Vec<usize>,
    /// `true` when [`LocalRelevanceRanker`] selected marks without an external selector.
    pub used_local_fallback: bool,
    /// Local algorithmic scores computed for every compacted cell.
    pub ranked_scores: Vec<RankedCellScore>,
    /// `true` when [`SnapRedactor`] scrubbed one or more secrets prior to summarization (`CS-55`).
    pub redaction_applied: bool,
}

/// Compact `messages` with smolscan while strictly obeying:
/// - Verus-verified `oms-compaction-kernel` exchange-atomic cut boundaries (`CS-41`, `R12`),
/// - monotonic `compaction_epoch` fencing,
/// - mandatory **redact-before-summarize** (`CS-55`) through [`SnapRedactor`], and
/// - deterministic local algorithmic fallback via [`LocalRelevanceRanker`] (zero cloud coupling).
///
/// Returns `Ok(None)` when fewer than 2 messages exist or when protected/exchange constraints
/// leave no valid compactable prefix.
pub async fn compact_with_smolscan(
    messages: &[CanonicalMessage],
    constraints: &ProjectionConstraints,
    config: &SmolscanConfig,
    redactor: &SnapRedactor,
    selector: Option<&dyn SmolscanSelectorPort>,
) -> Result<Option<SmolscanCompactionResult>, SnapcompactError> {
    let next_compaction_epoch = config.validate()?;
    if messages.len() < 2 {
        return Ok(None);
    }

    let group_map = assign_exchange_group_ids(messages, constraints);
    let protected_entries = collect_protected_entries(messages, constraints, &group_map);
    let (span_items, tokens_before) =
        build_kernel_span_items(messages, &group_map, &protected_entries)?;

    if !validate_span_items(&span_items) {
        return Err(SnapcompactError::CompactionInvariant(
            "constructed ShakeSpanItem slice violated kernel monotonicity invariant".to_owned(),
        ));
    }

    let triggered_hysteresis = should_trigger_shake(tokens_before, config.context_limit);
    let kernel_stage = match select_minimal_shake_stage(&span_items, config.context_limit) {
        Ok((stage, _)) => format_kernel_stage(stage),
        Err(CompactionKernelError::BudgetInfeasible) => {
            return Err(SnapcompactError::CompactionInvariant(
                "protected spans exceed 80% hysteresis ceiling of context_limit".to_owned(),
            ));
        }
        Err(other) => {
            return Err(SnapcompactError::CompactionInvariant(format!(
                "oms-compaction-kernel rejected span hierarchy: {other:?}"
            )));
        }
    };

    let Some(cut_idx) = locate_atomic_tail_cut(
        messages,
        &span_items,
        &protected_entries,
        config.min_kept_tail_turns,
    )?
    else {
        return Ok(None);
    };

    // Re-verify atomic cut directly with Verus-verified kernel predicate (`CS-41`).
    if !is_valid_exchange_cut(&span_items, cut_idx) {
        return Err(SnapcompactError::CompactionInvariant(format!(
            "cut index {cut_idx} splits an atomic exchange group"
        )));
    }

    let Some((compacted_msgs, kept_msgs)) = messages.split_at_checked(cut_idx) else {
        return Ok(None);
    };
    if compacted_msgs.is_empty() || kept_msgs.is_empty() {
        return Ok(None);
    }

    let first_kept_entry_id = kept_msgs.first().map_or(0, |msg| msg.entry_id);
    let kept_entry_ids: Vec<u64> = kept_msgs.iter().map(|msg| msg.entry_id).collect();
    let compacted_entry_ids: Vec<u64> = compacted_msgs.iter().map(|msg| msg.entry_id).collect();

    // Mandatory Redact-Before-Summarize (`CS-55`): redact query, compacted prefix, and live preview.
    let mut redaction_applied = false;
    let redacted_query = if let Some(raw_query) = &config.query {
        let trimmed = raw_query.trim();
        if trimmed.is_empty() {
            None
        } else {
            let first = redactor.redact_text(trimmed)?;
            let sanitized = sanitize_terminal_text(&first.redacted_text);
            let second = redactor.redact_text(&sanitized)?;
            redaction_applied |= first.redacted() || second.redacted();
            Some(sanitize_terminal_text(&second.redacted_text))
        }
    } else {
        None
    };

    let (compacted_turns, prefix_redacted) =
        group_redacted_turns(compacted_msgs, &group_map, redactor)?;
    redaction_applied |= prefix_redacted;
    if compacted_turns.is_empty() {
        return Ok(None);
    }

    let (tail_turns, tail_redacted) = group_redacted_turns(kept_msgs, &group_map, redactor)?;
    redaction_applied |= tail_redacted;
    let tail_tokens = kept_msgs.iter().fold(0u64, |acc, msg| {
        acc.saturating_add(estimate_canonical_message_tokens(msg))
    });

    let cells = build_cells_from_turns(
        &compacted_turns,
        config.open_cell_chars,
        config.max_cells,
        config.key_seed,
    )?;
    if cells.is_empty() {
        return Ok(None);
    }

    let ledger = SmolscanLedger::from_cells(&cells);
    let ranker = LocalRelevanceRanker::new(config.ranker_config.clone())?;
    let ranked_scores = ranker.rank_cells(&cells, redacted_query.as_deref());

    let tail_reserve = tail_tokens.min(
        config
            .target_tokens
            .saturating_mul(40)
            .checked_div(100)
            .unwrap_or(0),
    );
    let summary_budget_tokens = config.target_tokens.saturating_sub(tail_reserve).max(1_000);
    let char_budget = usize::try_from(
        summary_budget_tokens
            .saturating_mul(7)
            .checked_div(2)
            .unwrap_or(summary_budget_tokens),
    )
    .unwrap_or(usize::MAX);

    let cell_id_by_key: BTreeMap<String, usize> = cells
        .iter()
        .map(|cell| (cell.key.clone(), cell.id))
        .collect();

    let mut marks = BTreeMap::new();
    if let Some(port) = selector {
        let prompt = build_selector_prompt(
            &cells,
            &ledger,
            &tail_turns,
            redacted_query.as_deref(),
            summary_budget_tokens,
        );
        let req = SmolscanSelectionRequest {
            prompt,
            cell_count: cells.len(),
            keep_token_budget: summary_budget_tokens
                .saturating_mul(80)
                .checked_div(100)
                .unwrap_or(summary_budget_tokens),
            query: redacted_query.clone(),
        };
        if let Ok(raw_reply) = port.select_marks(req).await {
            let parsed = parse_smolscan_marks(&raw_reply, &cell_id_by_key);
            // Defense-in-depth: redact selector-supplied notes too (`CS-55`).
            for (cell_id, mark) in parsed {
                let clean_note = if let Some(note_text) = mark.note {
                    let first = redactor.redact_text(&note_text)?;
                    let sanitized = sanitize_terminal_text(&first.redacted_text);
                    let second = redactor.redact_text(&sanitized)?;
                    redaction_applied |= first.redacted() || second.redacted();
                    Some(sanitize_terminal_text(&second.redacted_text))
                } else {
                    None
                };
                marks.insert(cell_id, SmolscanMark { note: clean_note });
            }
        }
    }

    let used_local_fallback = marks.is_empty();
    if used_local_fallback {
        marks = ranker.select_marks_within_budget(&cells, redacted_query.as_deref(), char_budget);
    }

    let query_terms = redacted_query
        .as_deref()
        .map_or_default(LocalRelevanceRanker::extract_query_terms);
    let ledger_md = ledger.render_markdown();
    let (header, recover_hint) = if let Some(artifact_id) = &config.artifact_id {
        let clean_artifact = sanitize_terminal_text(artifact_id.trim());
        (
            format!("{ledger_md}\n- **Full archived turns:** artifact://{clean_artifact}"),
            format!(" - recover: artifact://{clean_artifact}"),
        )
    } else {
        (ledger_md, String::new())
    };

    let (assembled_summary, kept_cell_ids, rewritten_cell_ids) = assemble_marked_summary(
        &cells,
        &marks,
        &header,
        char_budget,
        &query_terms,
        &recover_hint,
    );

    // Final defense-in-depth redaction verification pass before returning summary (`CS-55`).
    let final_report = redactor.redact_text(&assembled_summary)?;
    redaction_applied |= final_report.redacted();
    let summary = final_report.redacted_text;

    let summary_tokens = estimate_tokens_from_chars(summary.chars().count());
    let tokens_after = summary_tokens.saturating_add(tail_tokens);
    let fits_hysteresis_after = fits_hysteresis_budget(tokens_after, config.context_limit);
    let short_summary = format!(
        "Smolscan ({} kept + {} rewritten of {} cells)",
        kept_cell_ids.len(),
        rewritten_cell_ids.len(),
        cells.len()
    );

    Ok(Some(SmolscanCompactionResult {
        summary,
        short_summary,
        first_kept_entry_id,
        kept_entry_ids,
        compacted_entry_ids,
        next_compaction_epoch,
        hysteresis: KernelHysteresisVerdict {
            kernel_stage,
            triggered_before: triggered_hysteresis,
            fits_after: fits_hysteresis_after,
        },
        tokens_before,
        tokens_after,
        ledger,
        cells,
        kept_cell_ids,
        rewritten_cell_ids,
        used_local_fallback,
        ranked_scores,
        redaction_applied,
    }))
}
