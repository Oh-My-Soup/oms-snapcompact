//! Non-mutating per-request inline `SnapCompact` imaging, lossless read count-bracket encoding,
//! and bounded owner-private token-savings journaling.

mod brackets;
mod journal;
mod transform;

pub use self::{
    brackets::{
        EncodedReadBrackets, MAX_INDENT_BRACKET_CHARS, MAX_TOTAL_DECODED_INDENT_CHARS,
        TOOL_RESULT_FRAME_NOTE, decode_indented_read_brackets, encode_indented_read_brackets,
    },
    journal::{
        DEFAULT_MAX_JOURNAL_BYTES, DEFAULT_MAX_JOURNAL_ENTRIES, MAX_JOURNAL_BYTES_LIMIT,
        MAX_JOURNAL_ENTRIES_LIMIT, SavingsEntry, SavingsJournal, SavingsJournalConfig,
        SavingsSummary,
    },
    transform::{
        DEFAULT_EVICTION_STEP_PERCENT, DEFAULT_FRAME_TOKEN_ESTIMATE,
        DEFAULT_MAX_SYSTEM_PROMPT_FRAMES, DEFAULT_MIN_TOOL_RESULT_TOKENS,
        DEFAULT_SAVINGS_MARGIN_PERCENT, InlineImageTransform, InlineImagingConfig,
        InlineRetraction, InlineSwapDecision, InlineTransformOutput, SavingsRecordContext,
        SystemPromptImagingMode,
    },
};
