//! Contextual cell-marking compaction (`smolscan`) with deterministic local algorithmic ranking
//! (`LocalRelevanceRanker`), Verus-verified `oms-compaction-kernel` exchange-atomic cuts
//! (`CS-41`), and mandatory **redact-before-summarize** (`CS-55`).

mod assemble;
mod cell;
mod compact;
mod extract;
mod ledger;
mod ranker;

pub use self::{
    cell::{
        CELL_KEY_LEN, CellAnchors, DEFAULT_OPEN_CELL_CHARS, DEFAULT_SPLIT_TOOLS_CHARS,
        MAX_NOTE_CHARS, MAX_SMOLSCAN_CELLS, SPLIT_TOOLS_MIN_RECORDS, SmolscanCell,
        SmolscanCellKind, SmolscanMark, SmolscanRecord, SmolscanRecordKind, parse_smolscan_marks,
    },
    compact::{
        DEFAULT_SMOLSCAN_CONTEXT_LIMIT, DEFAULT_SMOLSCAN_TARGET_TOKENS, KernelHysteresisVerdict,
        LocalFallbackSelector, SmolscanCompactionResult, SmolscanConfig, SmolscanSelectionRequest,
        SmolscanSelectorPort, compact_with_smolscan,
    },
    ledger::{
        LedgerCheckOutcome, LedgerErrorNote, MAX_LEDGER_CHECKS, MAX_LEDGER_ERRORS,
        MAX_LISTED_FILES, SmolscanLedger,
    },
    ranker::{LocalRankerConfig, LocalRelevanceRanker, RankedCellScore},
};
