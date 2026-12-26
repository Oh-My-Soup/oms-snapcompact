//! `oms-snapcompact` — Opt-in pure-Rust bitmap PNG glyph rasterization, inline tool-result
//! imaging with owner-private savings journaling, and local contextual compaction for OMS
//! (RFC-0001 R12; RFC-0002 `CS-36`, `CS-37`, `CS-41`, `CS-55`).
//!
//! # Security Guarantees
//! - **`#![forbid(unsafe_code)]`**: zero `unsafe` blocks, zero N-API bindings, and zero mutable
//!   process-global state (`CS-15`, `CS-21`, `CS-22`, `CS-64`).
//! - **Redact-Before-Rasterize & Redact-Before-Summarize (`CS-55`)**: every PNG render and
//!   contextual compaction pipeline mandates a [`SnapRedactor`] backed by
//!   `oms-redaction-kernel` (`VerifiedMultiLiteralRedactor`) so secret bytes never reach rendered
//!   bitmap pixels, selector prompts, or compacted summaries.
//! - **Pre-Allocation Resource Ceilings (`CS-36`, `CS-37`)**: checked integer pixel/cell/frame
//!   and journal arithmetic with hard ceilings validated prior to buffer allocation.
//! - **Exchange-Atomic & Epoch-Fenced Compaction (`CS-41`, `R12`)**: contextual compaction obeys
//!   Verus-verified `oms-compaction-kernel` atomic exchange cuts and monotonic `compaction_epoch`
//!   progression with a strictly local algorithmic fallback and zero remote cloud coupling.

#![forbid(unsafe_code)]
#![warn(clippy::arithmetic_side_effects)]

pub mod error;
#[cfg(feature = "snapcompact")]
pub mod inline;
#[cfg(feature = "snapcompact")]
pub mod raster;
pub mod redaction;
#[cfg(feature = "compaction-contextual")]
pub mod smolscan;

pub use self::{
    error::SnapcompactError,
    redaction::{
        DEFAULT_REDACTION_MARKER, LiteralSecretRule, MAX_REDACTION_INPUT_BYTES,
        MAX_REDACTION_PATTERN_BYTES, MAX_REDACTION_RULES, SecretRedactionReport, SnapRedactor,
        SnapRedactorConfig,
    },
};
