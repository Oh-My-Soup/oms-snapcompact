//! Mandatory secret redaction layer built on `oms-redaction-kernel` (`CS-55`).
//!
//! Both bitmap rasterization (`redact-before-rasterize`) and contextual compaction
//! (`redact-before-summarize`) require a [`SnapRedactor`] instance so literal credentials and
//! common secret tokens are scrubbed deterministically before pixels or summaries are produced.

use std::fmt;

use oms_redaction_kernel::{LiteralRule, VerifiedMultiLiteralRedactor};
use serde::{Deserialize, Serialize};

use crate::error::SnapcompactError;

/// Default placeholder substituted for redacted secret tokens.
pub const DEFAULT_REDACTION_MARKER: &str = "[REDACTED]";

/// Replacement placeholder for PEM private-key blocks.
const PRIVATE_KEY_MARKER: &str = "[REDACTED:PRIVATE_KEY]";

/// Maximum number of explicit literal secret rules allowed in a single [`SnapRedactor`].
pub const MAX_REDACTION_RULES: usize = 256;

/// Default maximum byte length of a single literal secret pattern.
pub const MAX_REDACTION_PATTERN_BYTES: usize = 4_096;

/// Hard pre-processing byte ceiling for a single redaction input (`8 MiB`, `CS-37`).
pub const MAX_REDACTION_INPUT_BYTES: usize = 8 * 1024 * 1024;

/// A single literal secret redaction rule mapping a secret string to a safe replacement marker.
///
/// [`fmt::Debug`] is redacted so constructing or logging rules never exposes raw secret bytes
/// (`CS-54`).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiteralSecretRule {
    pattern: String,
    replacement: String,
}

impl LiteralSecretRule {
    /// Construct a new non-empty literal secret rule with a custom replacement marker.
    pub fn new(
        pattern: impl Into<String>,
        replacement: impl Into<String>,
    ) -> Result<Self, SnapcompactError> {
        let pattern = pattern.into();
        let replacement = replacement.into();
        if pattern.is_empty() {
            return Err(SnapcompactError::InvalidConfig {
                field: "literal_rules.pattern",
                reason: "literal secret pattern must not be empty".to_owned(),
            });
        }
        if replacement.is_empty() {
            return Err(SnapcompactError::InvalidConfig {
                field: "literal_rules.replacement",
                reason: "replacement marker must not be empty".to_owned(),
            });
        }
        Ok(Self {
            pattern,
            replacement,
        })
    }

    /// Construct a literal secret rule using [`DEFAULT_REDACTION_MARKER`].
    pub fn redact_literal(pattern: impl Into<String>) -> Result<Self, SnapcompactError> {
        Self::new(pattern, DEFAULT_REDACTION_MARKER)
    }

    /// Byte length of the literal pattern (never exposes secret contents).
    pub const fn pattern_len(&self) -> usize {
        self.pattern.len()
    }

    /// Borrow the safe replacement marker.
    pub fn replacement(&self) -> &str {
        &self.replacement
    }
}

impl fmt::Debug for LiteralSecretRule {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LiteralSecretRule")
            .field("pattern_len", &self.pattern.len())
            .field("replacement", &self.replacement)
            .finish()
    }
}

/// Configuration for [`SnapRedactor`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapRedactorConfig {
    /// Explicit secret literals verified via `oms-redaction-kernel`.
    #[serde(default)]
    pub literal_rules: Vec<LiteralSecretRule>,
    /// Whether linear-time built-in credential detectors also run alongside literal rules.
    #[serde(default = "default_true")]
    pub enable_builtin_detectors: bool,
    /// Maximum allowed pattern length passed to `VerifiedMultiLiteralRedactor`.
    #[serde(default = "default_max_pattern_bytes")]
    pub max_pattern_bytes: usize,
}

const fn default_true() -> bool {
    true
}

const fn default_max_pattern_bytes() -> usize {
    MAX_REDACTION_PATTERN_BYTES
}

impl Default for SnapRedactorConfig {
    fn default() -> Self {
        Self {
            literal_rules: Vec::new(),
            enable_builtin_detectors: true,
            max_pattern_bytes: MAX_REDACTION_PATTERN_BYTES,
        }
    }
}

impl fmt::Debug for SnapRedactorConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SnapRedactorConfig")
            .field("literal_rule_count", &self.literal_rules.len())
            .field("enable_builtin_detectors", &self.enable_builtin_detectors)
            .field("max_pattern_bytes", &self.max_pattern_bytes)
            .finish()
    }
}

/// Outcome of redacting one text payload via [`SnapRedactor::redact_text`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretRedactionReport {
    /// Redacted text safe for PNG rasterization, selector prompts, and summaries.
    pub redacted_text: String,
    /// `true` when the Verus-verified literal redaction kernel modified the input.
    pub literal_pass_changed: bool,
    /// Number of additional credential spans replaced by built-in detectors.
    pub heuristic_replacements: usize,
}

impl SecretRedactionReport {
    /// Returns `true` when any literal or heuristic secret replacement occurred.
    pub const fn redacted(&self) -> bool {
        self.literal_pass_changed || self.heuristic_replacements > 0
    }
}

/// Instance-scoped secret redactor pairing `oms_redaction_kernel::VerifiedMultiLiteralRedactor`
/// with deterministic linear-time credential detectors (`CS-55`).
#[derive(Clone)]
pub struct SnapRedactor {
    kernel: VerifiedMultiLiteralRedactor,
    enable_builtin_detectors: bool,
}

impl fmt::Debug for SnapRedactor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SnapRedactor")
            .field("rule_count", &self.kernel.rule_count())
            .field("max_pattern_len", &self.kernel.max_pattern_len())
            .field("enable_builtin_detectors", &self.enable_builtin_detectors)
            .finish()
    }
}

impl SnapRedactor {
    /// Construct a validated [`SnapRedactor`] from `config`.
    pub fn new(config: &SnapRedactorConfig) -> Result<Self, SnapcompactError> {
        if config.literal_rules.len() > MAX_REDACTION_RULES {
            return Err(SnapcompactError::InvalidConfig {
                field: "literal_rules",
                reason: format!(
                    "rule count {} exceeds ceiling {MAX_REDACTION_RULES}",
                    config.literal_rules.len()
                ),
            });
        }
        if config.max_pattern_bytes == 0 || config.max_pattern_bytes > MAX_REDACTION_PATTERN_BYTES {
            return Err(SnapcompactError::InvalidConfig {
                field: "max_pattern_bytes",
                reason: format!(
                    "must be within 1..={MAX_REDACTION_PATTERN_BYTES}, got {}",
                    config.max_pattern_bytes
                ),
            });
        }
        let mut kernel_rules = Vec::with_capacity(config.literal_rules.len());
        for rule in &config.literal_rules {
            kernel_rules.push(LiteralRule::new(
                rule.pattern.as_bytes().to_vec(),
                rule.replacement.as_bytes().to_vec(),
            ));
        }
        let kernel = VerifiedMultiLiteralRedactor::new(kernel_rules, config.max_pattern_bytes)?;
        Ok(Self {
            kernel,
            enable_builtin_detectors: config.enable_builtin_detectors,
        })
    }

    /// Construct a strict redactor with built-in credential detectors enabled and no extra literal
    /// rules.
    pub fn default_strict() -> Result<Self, SnapcompactError> {
        Self::new(&SnapRedactorConfig::default())
    }

    /// Convenience constructor compiling explicit secret literals alongside built-in detectors.
    pub fn with_literals(literals: &[&str]) -> Result<Self, SnapcompactError> {
        let mut rules = Vec::with_capacity(literals.len());
        for &literal in literals {
            if !literal.is_empty() {
                rules.push(LiteralSecretRule::redact_literal(literal)?);
            }
        }
        Self::new(&SnapRedactorConfig {
            literal_rules: rules,
            ..SnapRedactorConfig::default()
        })
    }

    /// Number of explicit literal secret rules loaded in the verified kernel.
    pub fn literal_rule_count(&self) -> usize {
        self.kernel.rule_count()
    }

    /// Redact `input` through the verified literal kernel and built-in secret detectors.
    ///
    /// Runs the verified multi-literal kernel both before and after built-in pattern scrubbing so
    /// no literal secret can ever survive or be reconstructed across passes.
    pub fn redact_text(&self, input: &str) -> Result<SecretRedactionReport, SnapcompactError> {
        if input.len() > MAX_REDACTION_INPUT_BYTES {
            return Err(SnapcompactError::InputTooLarge {
                actual: input.len(),
                max: MAX_REDACTION_INPUT_BYTES,
            });
        }

        let first_bytes = self.kernel.redact_bytes(input.as_bytes());
        let first_changed = first_bytes.as_slice() != input.as_bytes();
        let after_first = String::from_utf8(first_bytes)
            .unwrap_or_else(|err| String::from_utf8_lossy(err.as_bytes()).into_owned());

        let (after_builtin, heuristic_replacements) = if self.enable_builtin_detectors {
            redact_builtin_secrets(&after_first)
        } else {
            (after_first, 0)
        };

        let final_bytes = self.kernel.redact_bytes(after_builtin.as_bytes());
        let second_changed = final_bytes.as_slice() != after_builtin.as_bytes();
        let redacted_text = String::from_utf8(final_bytes)
            .unwrap_or_else(|err| String::from_utf8_lossy(err.as_bytes()).into_owned());

        Ok(SecretRedactionReport {
            redacted_text,
            literal_pass_changed: first_changed || second_changed,
            heuristic_replacements,
        })
    }
}

/// Linear-time built-in secret detector pass covering PEM keys, bearer/basic auth headers,
/// well-known API token prefixes, credential assignments, and URL embedded passwords.
fn redact_builtin_secrets(input: &str) -> (String, usize) {
    let (after_pem, pem_count) = redact_pem_blocks(input);
    let (after_urls, url_count) = redact_url_passwords(&after_pem);
    let (after_headers, header_count) = redact_auth_schemes(&after_urls);
    let (after_assignments, assign_count) = redact_credential_assignments(&after_headers);
    let (after_tokens, token_count) = redact_known_token_prefixes(&after_assignments);
    let total = pem_count
        .saturating_add(url_count)
        .saturating_add(header_count)
        .saturating_add(assign_count)
        .saturating_add(token_count);
    (after_tokens, total)
}

fn redact_pem_blocks(input: &str) -> (String, usize) {
    const BEGIN_PREFIX: &str = "-----BEGIN ";
    const KEY_SUFFIX: &str = "PRIVATE KEY-----";
    const END_PREFIX: &str = "-----END ";
    const MAX_PEM_HEADER_BYTES: usize = 96;

    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    let mut count: usize = 0;

    while let Some(begin_pos) = rest.find(BEGIN_PREFIX) {
        let Some((before, from_begin)) = rest.split_at_checked(begin_pos) else {
            break;
        };
        let after_begin_prefix = from_begin
            .split_at_checked(BEGIN_PREFIX.len())
            .map_or("", |(_, tail)| tail);
        let Some(suffix_rel) = after_begin_prefix.find(KEY_SUFFIX) else {
            out.push_str(before);
            out.push_str(BEGIN_PREFIX);
            rest = after_begin_prefix;
            continue;
        };
        let label = after_begin_prefix
            .split_at_checked(suffix_rel)
            .map_or("", |(head, _)| head);
        let valid_label = suffix_rel <= MAX_PEM_HEADER_BYTES
            && label.bytes().all(|byte| {
                byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b' ' || byte == b'-'
            });
        if !valid_label {
            out.push_str(before);
            out.push_str(BEGIN_PREFIX);
            rest = after_begin_prefix;
            continue;
        }

        out.push_str(before);
        out.push_str(PRIVATE_KEY_MARKER);
        count = count.saturating_add(1);

        let header_end = suffix_rel.saturating_add(KEY_SUFFIX.len());
        let after_header = after_begin_prefix
            .split_at_checked(header_end)
            .map_or("", |(_, tail)| tail);

        if let Some(end_rel) = after_header.find(END_PREFIX) {
            let from_end = after_header
                .split_at_checked(end_rel)
                .map_or("", |(_, tail)| tail);
            let after_end_prefix = from_end
                .split_at_checked(END_PREFIX.len())
                .map_or("", |(_, tail)| tail);
            if let Some(end_suffix_rel) = after_end_prefix.find(KEY_SUFFIX) {
                let advance = end_suffix_rel.saturating_add(KEY_SUFFIX.len());
                rest = after_end_prefix
                    .split_at_checked(advance)
                    .map_or("", |(_, tail)| tail);
                continue;
            }
        }
        return (out, count);
    }

    out.push_str(rest);
    (out, count)
}

fn redact_url_passwords(input: &str) -> (String, usize) {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    let mut count: usize = 0;

    while let Some(scheme_sep) = rest.find("://") {
        let after_sep_idx = scheme_sep.saturating_add(3);
        let Some((prefix, after_scheme)) = rest.split_at_checked(after_sep_idx) else {
            break;
        };
        out.push_str(prefix);

        let authority_end = after_scheme
            .find(|ch: char| ch.is_whitespace() || matches!(ch, '/' | '?' | '#' | '"' | '\'' | ')'))
            .unwrap_or(after_scheme.len());
        let Some((authority, tail)) = after_scheme.split_at_checked(authority_end) else {
            rest = "";
            break;
        };
        if let Some((userinfo, host)) = authority.rsplit_once('@') {
            if let Some((user, pass)) = userinfo.split_once(':') {
                if !pass.is_empty() && !pass.contains(DEFAULT_REDACTION_MARKER) {
                    out.push_str(user);
                    out.push(':');
                    out.push_str(DEFAULT_REDACTION_MARKER);
                    out.push('@');
                    out.push_str(host);
                    count = count.saturating_add(1);
                    rest = tail;
                    continue;
                }
            } else if !userinfo.is_empty() && !userinfo.contains(DEFAULT_REDACTION_MARKER) {
                out.push_str(DEFAULT_REDACTION_MARKER);
                out.push('@');
                out.push_str(host);
                count = count.saturating_add(1);
                rest = tail;
                continue;
            }
        }
        out.push_str(authority);
        rest = tail;
    }

    out.push_str(rest);
    (out, count)
}

fn redact_auth_schemes(input: &str) -> (String, usize) {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    let mut count: usize = 0;

    while !rest.is_empty() {
        let next_bearer = find_ascii_case_insensitive(rest, "bearer");
        let next_basic = find_ascii_case_insensitive(rest, "basic");
        let matched = match (next_bearer, next_basic) {
            (Some(b_pos), Some(s_pos)) => {
                if b_pos <= s_pos {
                    Some((b_pos, 6usize))
                } else {
                    Some((s_pos, 5usize))
                }
            }
            (Some(b_pos), None) => Some((b_pos, 6usize)),
            (None, Some(s_pos)) => Some((s_pos, 5usize)),
            (None, None) => None,
        };

        let Some((pos, scheme_len)) = matched else {
            out.push_str(rest);
            break;
        };
        let Some((before, from_scheme)) = rest.split_at_checked(pos) else {
            out.push_str(rest);
            break;
        };
        let preceded_by_word = is_preceded_by_word_ignoring_ansi(before);
        let Some((scheme, after_scheme)) = from_scheme.split_at_checked(scheme_len) else {
            out.push_str(rest);
            break;
        };
        out.push_str(before);
        out.push_str(scheme);
        if preceded_by_word {
            rest = after_scheme;
            continue;
        }

        let ws_len = leading_space_or_tab_len(after_scheme);
        if ws_len == 0 {
            rest = after_scheme;
            continue;
        }
        let Some((ws_prefix, after_ws)) = after_scheme.split_at_checked(ws_len) else {
            rest = after_scheme;
            continue;
        };
        out.push_str(ws_prefix);

        let (quote_prefix, after_quote) = split_optional_opening_quote(after_ws);
        out.push_str(quote_prefix);

        let token_len = scan_token_len(after_quote);
        let Some((token, tail)) = after_quote.split_at_checked(token_len) else {
            rest = after_quote;
            continue;
        };
        if token.len() >= 8 && !token.contains(DEFAULT_REDACTION_MARKER) {
            out.push_str(DEFAULT_REDACTION_MARKER);
            count = count.saturating_add(1);
            rest = tail;
        } else {
            out.push_str(token);
            rest = tail;
        }
    }

    (out, count)
}

fn redact_credential_assignments(input: &str) -> (String, usize) {
    const KEYS: [&str; 26] = [
        "proxy-authorization",
        "proxy_authorization",
        "authorization",
        "client_secret",
        "client-secret",
        "refresh_token",
        "refresh-token",
        "access_token",
        "access-token",
        "x-auth-token",
        "x_auth_token",
        "private_key",
        "private-key",
        "secret_key",
        "secret-key",
        "auth_token",
        "auth-token",
        "x-api-key",
        "x_api_key",
        "password",
        "api_key",
        "api-key",
        "apikey",
        "passwd",
        "secret",
        "token",
    ];

    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    let mut count: usize = 0;

    while !rest.is_empty() {
        let mut best: Option<(usize, usize)> = None;
        for key in KEYS {
            if let Some(pos) = find_ascii_case_insensitive(rest, key) {
                let replace_best = match best {
                    None => true,
                    Some((best_pos, best_len)) => {
                        pos < best_pos || (pos == best_pos && key.len() > best_len)
                    }
                };
                if replace_best {
                    best = Some((pos, key.len()));
                }
            }
        }

        let Some((pos, key_len)) = best else {
            out.push_str(rest);
            break;
        };
        let Some((before, from_key)) = rest.split_at_checked(pos) else {
            out.push_str(rest);
            break;
        };
        let Some((matched_key, after_key)) = from_key.split_at_checked(key_len) else {
            out.push_str(rest);
            break;
        };
        out.push_str(before);
        out.push_str(matched_key);

        if is_preceded_by_alnum_ignoring_ansi(before) {
            rest = after_key;
            continue;
        }

        let Some((sep_prefix, value_and_tail, quote_kind)) = parse_assignment_separator(after_key)
        else {
            rest = after_key;
            continue;
        };

        let val_len = match quote_kind {
            AssignmentQuote::EscapedDouble => value_and_tail
                .find("\\\"")
                .into_iter()
                .chain(value_and_tail.find(['\n', '\r']))
                .min()
                .unwrap_or(value_and_tail.len()),
            AssignmentQuote::Plain(quote) => value_and_tail
                .find([quote, '\n', '\r'])
                .unwrap_or(value_and_tail.len()),
            AssignmentQuote::None => scan_assignment_value_len(value_and_tail),
        };
        let Some((value, tail)) = value_and_tail.split_at_checked(val_len) else {
            rest = after_key;
            continue;
        };

        out.push_str(sep_prefix);
        if is_sensitive_assignment_value(value) {
            out.push_str(DEFAULT_REDACTION_MARKER);
            count = count.saturating_add(1);
        } else {
            out.push_str(value);
        }
        rest = tail;
    }

    (out, count)
}

#[derive(Clone, Copy)]
enum AssignmentQuote {
    None,
    Plain(char),
    EscapedDouble,
}

fn parse_assignment_separator(after_key: &str) -> Option<(&str, &str, AssignmentQuote)> {
    let bytes = after_key.as_bytes();
    let mut idx: usize = 0;

    // Optional closing quote around plain or JSON-escaped key names (`"api_key":`, `\"api_key\":`).
    if bytes.get(idx..idx.saturating_add(2)) == Some(b"\\\"") {
        idx = idx.saturating_add(2);
    } else if bytes
        .get(idx)
        .is_some_and(|&byte| byte == b'"' || byte == b'\'')
    {
        idx = idx.saturating_add(1);
    }
    while bytes
        .get(idx)
        .is_some_and(|&byte| byte == b' ' || byte == b'\t')
    {
        idx = idx.saturating_add(1);
    }
    let sep = *bytes.get(idx)?;
    if sep != b'=' && sep != b':' {
        return None;
    }
    idx = idx.saturating_add(1);
    while bytes
        .get(idx)
        .is_some_and(|&byte| byte == b' ' || byte == b'\t')
    {
        idx = idx.saturating_add(1);
    }
    let quote_kind = if bytes.get(idx..idx.saturating_add(2)) == Some(b"\\\"") {
        idx = idx.saturating_add(2);
        AssignmentQuote::EscapedDouble
    } else {
        match bytes.get(idx).copied() {
            Some(b'"') => {
                idx = idx.saturating_add(1);
                AssignmentQuote::Plain('"')
            }
            Some(b'\'') => {
                idx = idx.saturating_add(1);
                AssignmentQuote::Plain('\'')
            }
            _ => AssignmentQuote::None,
        }
    };
    let (prefix, remainder) = after_key.split_at_checked(idx)?;
    Some((prefix, remainder, quote_kind))
}

fn scan_assignment_value_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut len: usize = 0;
    for (idx, ch) in text.char_indices() {
        if ch.is_whitespace()
            || ch == '\u{001B}'
            || matches!(ch, ',' | ';' | ')' | ']' | '}' | '"' | '\'')
        {
            return idx;
        }
        if ch == '\\' && bytes.get(idx.saturating_add(1)) == Some(&b'"') {
            return idx;
        }
        len = idx.saturating_add(ch.len_utf8());
    }
    len
}

fn is_sensitive_assignment_value(value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.len() < 4 {
        return false;
    }
    if trimmed.contains(DEFAULT_REDACTION_MARKER)
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("null")
        || trimmed.eq_ignore_ascii_case("none")
    {
        return false;
    }
    true
}

fn redact_known_token_prefixes(input: &str) -> (String, usize) {
    const PREFIX_MIN_LENS: [(&str, usize); 25] = [
        ("github_pat_", 24),
        ("sk-proj-", 18),
        ("sk-ant-", 18),
        ("sk-live-", 18),
        ("sk-test-", 18),
        ("glpat-", 16),
        ("pypi-", 16),
        ("xoxb-", 16),
        ("xoxp-", 16),
        ("xoxa-", 16),
        ("xoxr-", 16),
        ("xoxs-", 16),
        ("ghp_", 16),
        ("gho_", 16),
        ("ghu_", 16),
        ("ghs_", 16),
        ("ghr_", 16),
        ("gsk_", 16),
        ("npm_", 16),
        ("xai-", 16),
        ("hf_", 16),
        ("AIza", 20),
        ("AKIA", 20),
        ("ASIA", 20),
        ("sk-", 20),
    ];

    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    let mut count: usize = 0;

    while !rest.is_empty() {
        let mut best: Option<(usize, usize)> = None;
        for (prefix, min_len) in PREFIX_MIN_LENS {
            if let Some(pos) = rest.find(prefix) {
                let replace_best = match best {
                    None => true,
                    Some((best_pos, _)) => pos < best_pos,
                };
                if replace_best {
                    best = Some((pos, min_len));
                }
            }
        }
        if let Some(jwt_pos) = rest.find("eyJ") {
            let replace_best = match best {
                None => true,
                Some((best_pos, _)) => jwt_pos < best_pos,
            };
            if replace_best {
                best = Some((jwt_pos, 24));
            }
        }

        let Some((pos, min_len)) = best else {
            out.push_str(rest);
            break;
        };
        let Some((before, from_tok)) = rest.split_at_checked(pos) else {
            out.push_str(rest);
            break;
        };
        out.push_str(before);

        let preceded_by_token = is_preceded_by_word_ignoring_ansi(before);
        let token_len = scan_token_len(from_tok);
        let Some((token, tail)) = from_tok.split_at_checked(token_len) else {
            out.push_str(from_tok);
            break;
        };
        let is_jwt = token.starts_with("eyJ") && token.split('.').count() == 3;
        let is_prefix_match = !token.starts_with("eyJ") && token.len() >= min_len;

        if !preceded_by_token && (is_jwt || is_prefix_match) {
            out.push_str(DEFAULT_REDACTION_MARKER);
            count = count.saturating_add(1);
            rest = tail;
        } else {
            let step = token.chars().next().map_or(1, char::len_utf8);
            if let Some((head_char, remaining)) = from_tok.split_at_checked(step) {
                out.push_str(head_char);
                rest = remaining;
            } else {
                out.push_str(from_tok);
                break;
            }
        }
    }

    (out, count)
}

fn leading_space_or_tab_len(text: &str) -> usize {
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

fn split_optional_opening_quote(text: &str) -> (&str, &str) {
    if let Some(after) = text.strip_prefix("\\\"") {
        return ("\\\"", after);
    }
    if let Some(after) = text.strip_prefix('"') {
        return ("\"", after);
    }
    if let Some(after) = text.strip_prefix('\'') {
        return ("'", after);
    }
    ("", text)
}

fn strip_trailing_ansi_escapes(mut text: &str) -> &str {
    while let Some(esc_pos) = text.rfind('\u{001B}') {
        let Some((prefix, candidate)) = text.split_at_checked(esc_pos) else {
            break;
        };
        if is_complete_ansi_escape(candidate) {
            text = prefix;
        } else {
            break;
        }
    }
    text
}

fn is_complete_ansi_escape(seq: &str) -> bool {
    let bytes = seq.as_bytes();
    if bytes.first() != Some(&0x1B) {
        return false;
    }
    match bytes.get(1) {
        Some(&b'[') => {
            if bytes.len() < 3 {
                return false;
            }
            let last_idx = bytes.len().saturating_sub(1);
            let final_ok = bytes
                .get(last_idx)
                .is_some_and(|&byte| (0x40..=0x7E).contains(&byte));
            let middle_ok = bytes
                .get(2..last_idx)
                .is_some_and(|mid| mid.iter().all(|&byte| (0x20..=0x3F).contains(&byte)));
            final_ok && middle_ok
        }
        Some(&b']') => bytes.ends_with(&[0x07]) || (bytes.len() >= 4 && bytes.ends_with(b"\x1B\\")),
        Some(&byte) => bytes.len() == 2 && (0x40..=0x5F).contains(&byte),
        None => false,
    }
}

fn is_preceded_by_word_ignoring_ansi(before: &str) -> bool {
    let clean = strip_trailing_ansi_escapes(before);
    clean
        .chars()
        .next_back()
        .is_some_and(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

fn is_preceded_by_alnum_ignoring_ansi(before: &str) -> bool {
    let clean = strip_trailing_ansi_escapes(before);
    clean
        .chars()
        .next_back()
        .is_some_and(|ch| ch.is_ascii_alphanumeric())
}

fn scan_token_len(text: &str) -> usize {
    let mut len: usize = 0;
    for (idx, ch) in text.char_indices() {
        if !(ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.' | '+' | '/' | '=' | '~')) {
            return idx;
        }
        len = idx.saturating_add(ch.len_utf8());
    }
    len
}

fn find_ascii_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    let needle_bytes = needle.as_bytes();
    let haystack_bytes = haystack.as_bytes();
    if needle_bytes.is_empty() || needle_bytes.len() > haystack_bytes.len() {
        return None;
    }
    let last_start = haystack_bytes.len().saturating_sub(needle_bytes.len());
    for start in 0..=last_start {
        if !haystack.is_char_boundary(start) {
            continue;
        }
        let end = start.saturating_add(needle_bytes.len());
        if let Some(window) = haystack_bytes.get(start..end) {
            if window.eq_ignore_ascii_case(needle_bytes) {
                return Some(start);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_and_builtin_redaction_scrubs_secrets_and_hides_debug_values() {
        let secret = "custom-vault-secret-99887766";
        let rule = LiteralSecretRule::redact_literal(secret).unwrap();
        let debug_text = format!("{rule:?}");
        assert!(!debug_text.contains(secret));

        let redactor = SnapRedactor::with_literals(&[secret]).unwrap();
        let redactor_debug = format!("{redactor:?}");
        assert!(!redactor_debug.contains(secret));

        let input = format!(
            "token=sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz\n\
             header: Bearer supersecretbearertoken12345\n\
             db: postgres://alice:hunter2secret@db.internal:5432/app\n\
             custom: {secret}\n\
             -----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n"
        );
        let report = redactor.redact_text(&input).unwrap();
        assert!(report.redacted());
        assert!(report.literal_pass_changed);
        assert!(report.heuristic_replacements >= 4);
        assert!(!report.redacted_text.contains(secret));
        assert!(!report.redacted_text.contains("AbCdEfGhIjKlMnOpQrStUvWxYz"));
        assert!(!report.redacted_text.contains("supersecretbearertoken12345"));
        assert!(!report.redacted_text.contains("hunter2secret"));
        assert!(!report.redacted_text.contains("MIIEowIBAAKCAQEA"));
        assert!(report.redacted_text.contains(DEFAULT_REDACTION_MARKER));
        assert!(report.redacted_text.contains(PRIVATE_KEY_MARKER));
    }

    #[test]
    fn redaction_enforces_rule_and_input_size_ceilings() {
        assert!(LiteralSecretRule::redact_literal("").is_err());

        let too_many = vec![
            LiteralSecretRule::redact_literal("secret-value").unwrap();
            MAX_REDACTION_RULES + 1
        ];
        let cfg = SnapRedactorConfig {
            literal_rules: too_many,
            ..SnapRedactorConfig::default()
        };
        assert!(SnapRedactor::new(&cfg).is_err());

        let redactor = SnapRedactor::default_strict().unwrap();
        let oversized = "a".repeat(MAX_REDACTION_INPUT_BYTES + 1);
        assert!(matches!(
            redactor.redact_text(&oversized),
            Err(SnapcompactError::InputTooLarge { .. })
        ));
    }

    #[test]
    fn ansi_wrapped_pem_json_escaped_headers_and_extended_prefixes_are_redacted() {
        let redactor = SnapRedactor::default_strict().unwrap();
        let payload = concat!(
            "\x1b[31msk-proj-AbCdEfGhIjKlMnOpQrStUvWx\x1b[0m\n",
            "\x1b[31mBearer   \"tok_alpha~beta12345\"\x1b[0m\n",
            "Basic\tYXBpOnNlY3JldDEyMzQ1\n",
            "\x1b[32mpassword=hunter2secret\x1b[0m\n",
            "\"-----BEGIN RSA PRIVATE KEY-----\\nMIIEowIBAAK\\n-----END RSA PRIVATE KEY-----\" ",
            "\"-----BEGIN EC PRIVATE KEY----- trailing\nMHcCAQEEIA\n-----END EC PRIVATE KEY-----\"\n",
            "{\\\"api_key\\\": \\\"json_escaped_key_9988\\\", \\\"x-api-key\\\": \\\"hdr_key_7766\\\"}\n",
            "x-auth-token: auth_hdr_val_5544\n",
            "proxy-authorization: secret_proxy_val_3322\n",
            "access-token=acctok_val_1100\n",
            "token=bare_tok_val_8899\n",
            "prefixes: ASIAIOSFODNN7EXAMPLE hf_abcdefghijklmnop gsk_1234567890abcdef xai-1234567890abcdef npm_1234567890abcdef pypi-1234567890abcdef\n",
            "repo: https://opaque_git_token_1234@git.example.com/org/repo.git\n",
        );
        let report = redactor.redact_text(payload).unwrap();
        assert!(report.redacted());
        for leaked in [
            "AbCdEfGhIjKlMnOpQrStUvWx",
            "tok_alpha~beta12345",
            "YXBpOnNlY3JldDEyMzQ1",
            "hunter2secret",
            "MIIEowIBAAK",
            "MHcCAQEEIA",
            "json_escaped_key_9988",
            "hdr_key_7766",
            "auth_hdr_val_5544",
            "secret_proxy_val_3322",
            "acctok_val_1100",
            "bare_tok_val_8899",
            "ASIAIOSFODNN7EXAMPLE",
            "hf_abcdefghijklmnop",
            "gsk_1234567890abcdef",
            "xai-1234567890abcdef",
            "npm_1234567890abcdef",
            "pypi-1234567890abcdef",
            "opaque_git_token_1234",
        ] {
            assert!(
                !report.redacted_text.contains(leaked),
                "secret `{leaked}` leaked in: {}",
                report.redacted_text
            );
        }
    }
}
