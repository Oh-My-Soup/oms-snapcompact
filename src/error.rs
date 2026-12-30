//! Typed error surface for `oms-snapcompact` (`CS-32`).
//!
//! Error messages intentionally omit raw secret payloads so failures cannot leak credentials into
//! logs or diagnostics (`CS-54`).

use oms_redaction_kernel::RedactionKernelError;
use thiserror::Error;

/// Canonical error type returned by `oms-snapcompact` operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SnapcompactError {
    /// Invalid caller-supplied configuration field.
    #[error("invalid configuration for `{field}`: {reason}")]
    InvalidConfig { field: &'static str, reason: String },

    /// Frame width or height exceeded the hard dimension ceiling (`CS-37`).
    #[error("frame {dimension} {actual} exceeds hard ceiling {max}")]
    DimensionLimitExceeded {
        dimension: &'static str,
        actual: u32,
        max: u32,
    },

    /// Requested pixel buffer size exceeded the hard pixel ceiling prior to allocation (`CS-37`).
    #[error("frame {width}x{height} ({pixels} pixels) exceeds hard pixel ceiling {max_pixels}")]
    PixelBudgetExceeded {
        width: u32,
        height: u32,
        pixels: u64,
        max_pixels: u64,
    },

    /// Requested frame count exceeded the hard frame ceiling (`CS-37`).
    #[error("frame count {actual} exceeds hard frame ceiling {max}")]
    FrameLimitExceeded { actual: usize, max: usize },

    /// Encoded PNG or base64 payload exceeded the hard byte budget (`CS-37`).
    #[error("payload size {actual} bytes exceeds hard byte budget {max}")]
    ByteBudgetExceeded { actual: usize, max: usize },

    /// Computed frame cell capacity or cell count exceeded the hard cell ceiling (`CS-37`).
    #[error("cell count {actual} exceeds hard cell ceiling {max}")]
    CellLimitExceeded { actual: usize, max: usize },

    /// Input text length exceeded the hard processing ceiling (`CS-37`).
    #[error("input length {actual} bytes exceeds hard ceiling {max}")]
    InputTooLarge { actual: usize, max: usize },

    /// Checked integer arithmetic overflowed (`CS-36`).
    #[error("checked integer arithmetic overflow in {context}")]
    ArithmeticOverflow { context: &'static str },

    /// PNG encoding failed.
    #[error("failed to encode indexed PNG: {0}")]
    PngEncode(String),

    /// PNG decoding failed or violated safety bounds.
    #[error("failed to decode PNG: {0}")]
    PngDecode(String),

    /// Mandatory verified redaction failed (`CS-55`).
    #[error("redaction kernel error: {0}")]
    Redaction(String),

    /// Private savings journal filesystem I/O failed.
    #[error("savings journal {operation} failed: {reason}")]
    JournalIo {
        operation: &'static str,
        reason: String,
    },

    /// Persisted savings journal line was malformed.
    #[error("savings journal corrupted at line {line}: {reason}")]
    JournalCorrupted { line: usize, reason: String },

    /// Savings journal entry or persisted file exceeded configured size ceilings (`CS-37`).
    #[error("savings journal size {actual} bytes exceeds ceiling {max}")]
    JournalLimitExceeded { actual: usize, max: usize },

    /// Path confinement check failed.
    #[error("path confinement violation: {0}")]
    PathConfinement(String),

    /// Contextual compaction violated a verified kernel invariant or fencing epoch (`CS-41`).
    #[error("compaction invariant violation: {0}")]
    CompactionInvariant(String),

    /// An external or custom cell selector failed.
    #[error("contextual compaction selector failed: {0}")]
    SelectorFailed(String),
}

impl From<RedactionKernelError> for SnapcompactError {
    fn from(err: RedactionKernelError) -> Self {
        let detail = match err {
            RedactionKernelError::EmptyPattern => "literal secret pattern must not be empty",
            RedactionKernelError::PatternTooLong => {
                "literal secret pattern exceeds configured max_pattern_bytes"
            }
            RedactionKernelError::InvalidMaxPatternLen => {
                "max_pattern_bytes must be positive when literal rules are configured"
            }
        };
        Self::Redaction(detail.to_owned())
    }
}
