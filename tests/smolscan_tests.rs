//! Behavior-named integration tests for `oms_snapcompact::smolscan` (`CS-37`, `CS-41`, `CS-55`,
//! `CS-84`).

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use oms_contracts::{
    CanonicalMessage, ContentBlock, ExecutionOwner, LogicalCallId, MessageRole,
    ProjectionConstraints, SpanRange, ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock,
    TurnId,
};
use oms_snapcompact::{
    SnapRedactor, SnapcompactError,
    smolscan::{
        LocalFallbackSelector, LocalRelevanceRanker, MAX_SMOLSCAN_CELLS, SmolscanConfig,
        SmolscanSelectionRequest, SmolscanSelectorPort, compact_with_smolscan,
    },
};
use serde_json::json;

fn user_msg(entry_id: u64, turn: u64, text: &str) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|&val| val > 0),
        turn_id: TurnId::new(turn),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: text.to_owned(),
        }],
        created_at_unix_ms: entry_id * 1_000,
        injection_receipts: Vec::new(),
    }
}

fn assistant_msg(entry_id: u64, turn: u64, text: &str) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|&val| val > 0),
        turn_id: TurnId::new(turn),
        role: MessageRole::Assistant,
        content: vec![ContentBlock::Text {
            text: text.to_owned(),
        }],
        created_at_unix_ms: entry_id * 1_000,
        injection_receipts: Vec::new(),
    }
}

fn tool_call_msg(
    entry_id: u64,
    turn: u64,
    call_id: u64,
    tool_name: &str,
    args: serde_json::Value,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|&val| val > 0),
        turn_id: TurnId::new(turn),
        role: MessageRole::Assistant,
        content: vec![ContentBlock::ToolCall(ToolCallSpec {
            logical_call_id: LogicalCallId::new(call_id),
            provider_call_id: None,
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: tool_name.to_owned(),
            arguments_json: args,
        })],
        created_at_unix_ms: entry_id * 1_000,
        injection_receipts: Vec::new(),
    }
}

fn tool_result_msg(
    entry_id: u64,
    turn: u64,
    call_id: u64,
    tool_name: &str,
    body: &str,
    is_error: bool,
) -> CanonicalMessage {
    let output = if is_error {
        ToolOutput::error(body)
    } else {
        ToolOutput::text(body)
    };
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|&val| val > 0),
        turn_id: TurnId::new(turn),
        role: MessageRole::Tool,
        content: vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: LogicalCallId::new(call_id),
            provider_call_id: None,
            provider_item_id: None,
            tool_name: tool_name.to_owned(),
            outcome: ToolOutcome::Completed { output },
        })],
        created_at_unix_ms: entry_id * 1_000,
        injection_receipts: Vec::new(),
    }
}

struct RecordingSelector {
    captured_prompt: Arc<Mutex<Option<String>>>,
    reply_builder: Arc<dyn Fn(&str) -> String + Send + Sync>,
}

#[async_trait]
impl SmolscanSelectorPort for RecordingSelector {
    fn selector_id(&self) -> &'static str {
        "recording-selector"
    }

    async fn select_marks(
        &self,
        request: SmolscanSelectionRequest,
    ) -> Result<String, SnapcompactError> {
        *self.captured_prompt.lock().unwrap() = Some(request.prompt.clone());
        Ok((self.reply_builder)(&request.prompt))
    }
}

struct FailingSelector;

#[async_trait]
impl SmolscanSelectorPort for FailingSelector {
    fn selector_id(&self) -> &'static str {
        "failing-selector"
    }

    async fn select_marks(
        &self,
        _request: SmolscanSelectionRequest,
    ) -> Result<String, SnapcompactError> {
        Err(SnapcompactError::SelectorFailed(
            "simulated local selector timeout".to_owned(),
        ))
    }
}

fn extract_cell_keys_from_prompt(prompt: &str) -> Vec<String> {
    let mut keys = Vec::new();
    let mut rest = prompt;
    while let Some((_, after)) = rest.split_once("<cell id=\"") {
        if let Some((key, tail)) = after.split_once('"') {
            keys.push(key.to_owned());
            rest = tail;
        } else {
            break;
        }
    }
    keys
}

#[tokio::test]
async fn smolscan_preserves_interleaved_atomic_exchanges_protected_spans_and_epoch_fencing() {
    // Entry 3 (ToolCall 900) and Entry 6 (ToolResult 900) straddle the final User turn (Entry 5).
    // The verified kernel cut MUST NOT split entries 3 and 6 across compacted vs kept_tail.
    let messages = vec![
        user_msg(1, 1, "Initial task: audit auth module"),
        assistant_msg(2, 1, "Starting audit on src/auth.rs"),
        tool_call_msg(3, 1, 900, "read", json!({ "path": "src/auth.rs" })),
        assistant_msg(4, 1, "Waiting on read result"),
        user_msg(5, 2, "Now summarize the findings"),
        tool_result_msg(6, 2, 900, "read", "pub fn verify_token() {}", false),
        assistant_msg(7, 2, "Audit complete"),
    ];
    let constraints = ProjectionConstraints {
        protected_spans: vec![SpanRange {
            start_entry: 7,
            end_entry: 7,
        }],
        ..ProjectionConstraints::default()
    };

    let redactor = SnapRedactor::default_strict().unwrap();
    let cfg = SmolscanConfig {
        current_compaction_epoch: 4,
        expected_compaction_epoch: Some(4),
        context_limit: 50_000,
        target_tokens: 40_000,
        ..SmolscanConfig::default()
    };

    let outcome = compact_with_smolscan(&messages, &constraints, &cfg, &redactor, None)
        .await
        .unwrap()
        .expect("compaction should find an atomic cut before entry 3");

    assert_eq!(outcome.next_compaction_epoch, 5);
    // Entries 3 and 6 belong to the same exchange group (900): both MUST be on the same side.
    let in_compacted_3 = outcome.compacted_entry_ids.contains(&3);
    let in_compacted_6 = outcome.compacted_entry_ids.contains(&6);
    assert_eq!(in_compacted_3, in_compacted_6);
    assert!(!in_compacted_3);
    assert!(outcome.kept_entry_ids.contains(&3));
    assert!(outcome.kept_entry_ids.contains(&6));
    assert!(outcome.kept_entry_ids.contains(&7));

    // Stale compaction_epoch must fail closed.
    let stale_cfg = SmolscanConfig {
        current_compaction_epoch: 5,
        expected_compaction_epoch: Some(4),
        ..cfg.clone()
    };
    assert!(matches!(
        compact_with_smolscan(&messages, &constraints, &stale_cfg, &redactor, None).await,
        Err(SnapcompactError::CompactionInvariant(_))
    ));

    // Protected span exceeding 80% of tiny context_limit must fail closed as BudgetInfeasible.
    let tiny_limit_cfg = SmolscanConfig {
        context_limit: 1,
        ..cfg
    };
    let all_protected = ProjectionConstraints {
        protected_spans: vec![SpanRange {
            start_entry: 1,
            end_entry: 7,
        }],
        ..ProjectionConstraints::default()
    };
    assert!(matches!(
        compact_with_smolscan(&messages, &all_protected, &tiny_limit_cfg, &redactor, None).await,
        Err(SnapcompactError::CompactionInvariant(_))
    ));
}

#[tokio::test]
async fn smolscan_redacts_secrets_before_selector_prompt_ledger_and_summary() {
    let literal_secret = "SMOL_CUSTOM_CREDENTIAL_8822";
    let bearer_secret = "sk-ant-SecretApiKeyValue1234567890";
    let db_secret = "supersecretdbpass";
    let note_echo_secret = "SMOL_CUSTOM_CREDENTIAL_8822";

    let messages = vec![
        user_msg(
            1,
            1,
            &format!(
                "Debug auth failure with {literal_secret} and postgres://svc:{db_secret}@db/prod"
            ),
        ),
        tool_call_msg(
            2,
            1,
            10,
            "bash",
            json!({ "command": format!("cargo test -- --token {bearer_secret}") }),
        ),
        tool_result_msg(
            3,
            1,
            10,
            "bash",
            &format!("test result: FAILED with {literal_secret} and {bearer_secret}"),
            true,
        ),
        user_msg(4, 2, "Fix the failing auth test now"),
        assistant_msg(5, 2, "Inspecting fix"),
    ];

    let redactor = SnapRedactor::with_literals(&[literal_secret]).unwrap();
    let captured = Arc::new(Mutex::new(None));
    let selector = RecordingSelector {
        captured_prompt: Arc::clone(&captured),
        reply_builder: Arc::new(move |prompt: &str| {
            let keys = extract_cell_keys_from_prompt(prompt);
            format!("{}=\"summary attempted echo {note_echo_secret}\"", keys[0])
        }),
    };

    let cfg = SmolscanConfig {
        query: Some(format!("investigate {literal_secret} auth test")),
        ..SmolscanConfig::default()
    };
    let result = compact_with_smolscan(
        &messages,
        &ProjectionConstraints::default(),
        &cfg,
        &redactor,
        Some(&selector),
    )
    .await
    .unwrap()
    .expect("compaction should succeed");

    assert!(result.redaction_applied);
    assert!(!result.used_local_fallback);
    let sent_prompt = captured.lock().unwrap().clone().expect("selector called");

    for forbidden in [literal_secret, bearer_secret, db_secret] {
        assert!(!sent_prompt.contains(forbidden));
        assert!(!result.summary.contains(forbidden));
        assert!(!result.ledger.render_markdown().contains(forbidden));
        for cell in &result.cells {
            for rec in &cell.records {
                assert!(!rec.text.contains(forbidden));
            }
        }
    }
    assert!(result.summary.contains("[REDACTED]"));
}

#[tokio::test]
async fn smolscan_applies_selector_keep_rewrite_and_folded_drop_stubs_with_ledger() {
    let messages = vec![
        user_msg(1, 1, "Read cache implementation"),
        tool_call_msg(2, 1, 1, "read", json!({ "path": "src/cache.rs" })),
        tool_result_msg(
            3,
            1,
            1,
            "read",
            "pub struct Cache { capacity: usize }",
            false,
        ),
        user_msg(4, 2, "Edit cache and run tests"),
        tool_call_msg(5, 2, 2, "edit", json!({ "path": "src/cache.rs" })),
        tool_result_msg(6, 2, 2, "edit", "updated src/cache.rs", false),
        tool_call_msg(7, 2, 3, "bash", json!({ "command": "cargo test --lib" })),
        tool_result_msg(
            8,
            2,
            3,
            "bash",
            "test result: ok. 12 passed; 0 failed",
            false,
        ),
        user_msg(9, 3, "Also inspect unrelated docs"),
        assistant_msg(10, 3, "Checked docs/notes.md"),
        user_msg(11, 4, "Now optimize eviction latency"),
        assistant_msg(12, 4, "Working on eviction latency"),
    ];

    let captured = Arc::new(Mutex::new(None));
    let selector = RecordingSelector {
        captured_prompt: Arc::clone(&captured),
        reply_builder: Arc::new(|prompt: &str| {
            let keys = extract_cell_keys_from_prompt(prompt);
            // Keep cell 1 verbatim with backticks, rewrite cell 2 with JSON note, drop cell 3.
            format!(
                "- `{}`\n<cell id=\"{}\">=\"Cache edited in src/cache.rs; 12 passed\"",
                keys[0], keys[1]
            )
        }),
    };

    let cfg = SmolscanConfig {
        artifact_id: Some("art-42".to_owned()),
        query: Some("eviction latency in src/cache.rs".to_owned()),
        ..SmolscanConfig::default()
    };
    let result = compact_with_smolscan(
        &messages,
        &ProjectionConstraints::default(),
        &cfg,
        &SnapRedactor::default_strict().unwrap(),
        Some(&selector),
    )
    .await
    .unwrap()
    .expect("compaction should succeed");

    assert!(!result.used_local_fallback);
    assert_eq!(result.kept_cell_ids, vec![1]);
    assert_eq!(result.rewritten_cell_ids, vec![2]);
    assert_eq!(result.ledger.read_files, vec!["src/cache.rs"]);
    assert_eq!(result.ledger.modified_files, vec!["src/cache.rs"]);
    assert_eq!(result.ledger.checks.len(), 1);
    assert!(result.summary.contains("## Session Ledger"));
    assert!(
        result
            .summary
            .contains("Cache edited in src/cache.rs; 12 passed")
    );
    assert!(result.summary.contains("artifact://art-42"));
    assert!(result.summary.contains("Cell #3 (turn #3 turn) omitted"));
}

#[tokio::test]
async fn local_relevance_ranker_fallback_prioritizes_query_errors_and_edits_deterministically() {
    let messages = vec![
        user_msg(1, 1, "Talk about weather and weekend plans"),
        assistant_msg(2, 1, "Nice sunny weather ahead."),
        user_msg(3, 2, "Investigate parser panic in src/parser.rs"),
        tool_call_msg(4, 2, 21, "edit", json!({ "path": "src/parser.rs" })),
        tool_result_msg(
            5,
            2,
            21,
            "bash",
            "error: panic at src/parser.rs:42 unexpected token during parse_expr",
            true,
        ),
        user_msg(6, 3, "Unrelated formatting note"),
        assistant_msg(7, 3, "Spacing looks fine."),
        user_msg(8, 4, "Fix the parse_expr panic in src/parser.rs"),
        assistant_msg(9, 4, "Reviewing parse_expr now."),
    ];

    let redactor = SnapRedactor::default_strict().unwrap();
    let cfg = SmolscanConfig {
        query: Some("parse_expr panic src/parser.rs".to_owned()),
        ..SmolscanConfig::default()
    };

    // Failing selector degrades cleanly to LocalRelevanceRanker.
    let failing = FailingSelector;
    let res_from_err = compact_with_smolscan(
        &messages,
        &ProjectionConstraints::default(),
        &cfg,
        &redactor,
        Some(&failing),
    )
    .await
    .unwrap()
    .expect("fallback compaction should succeed");
    assert!(res_from_err.used_local_fallback);

    // LocalFallbackSelector yields identical deterministic ranking and summary.
    let res_local = compact_with_smolscan(
        &messages,
        &ProjectionConstraints::default(),
        &cfg,
        &redactor,
        Some(&LocalFallbackSelector),
    )
    .await
    .unwrap()
    .expect("local fallback should succeed");
    assert!(res_local.used_local_fallback);
    assert_eq!(res_from_err.summary, res_local.summary);
    assert_eq!(res_from_err.ranked_scores, res_local.ranked_scores);

    // Cell #2 (parser panic + edit + query match) MUST strictly outrank Cell #1 (weather chatter).
    let score_cell_1 = res_local.ranked_scores[0].score_permille;
    let score_cell_2 = res_local.ranked_scores[1].score_permille;
    assert!(score_cell_2 > score_cell_1);
    assert!(res_local.ranked_scores[1].has_error);
    assert!(res_local.ranked_scores[1].has_edit);
    assert!(res_local.ranked_scores[1].query_hits >= 2);

    // Tight budget keeps the highest-ranked relevant cell instead of weather chatter.
    let ranker = LocalRelevanceRanker::default();
    let tight_marks = ranker.select_marks_within_budget(
        &res_local.cells,
        Some("parse_expr panic src/parser.rs"),
        200,
    );
    assert!(tight_marks.contains_key(&2));
}

#[tokio::test]
async fn smolscan_enforces_cell_limit_ceiling_fail_closed() {
    let messages = vec![
        user_msg(1, 1, "turn one"),
        user_msg(2, 2, "turn two"),
        user_msg(3, 3, "turn three"),
        user_msg(4, 4, "live tail"),
    ];
    let redactor = SnapRedactor::default_strict().unwrap();

    let over_global_cap = SmolscanConfig {
        max_cells: MAX_SMOLSCAN_CELLS + 1,
        ..SmolscanConfig::default()
    };
    assert!(matches!(
        compact_with_smolscan(
            &messages,
            &ProjectionConstraints::default(),
            &over_global_cap,
            &redactor,
            None
        )
        .await,
        Err(SnapcompactError::CellLimitExceeded { .. })
    ));

    let tight_cap = SmolscanConfig {
        max_cells: 2,
        ..SmolscanConfig::default()
    };
    assert!(matches!(
        compact_with_smolscan(
            &messages,
            &ProjectionConstraints::default(),
            &tight_cap,
            &redactor,
            None
        )
        .await,
        Err(SnapcompactError::CellLimitExceeded { .. })
    ));
}

#[tokio::test]
async fn smolscan_redacts_ansi_wrapped_secrets_json_escaped_args_and_secret_tool_names() {
    let tool_secret = "SECRET_TOOL_NAME_3311";
    let ansi_secret = "AbCdEfGhIjKlMnOpQrStUvWx";
    let escaped_secret = "json_escaped_secret_5544";

    let messages = vec![
        user_msg(
            1,
            1,
            &format!(
                "\x1b[31msk-proj-{ansi_secret}\x1b[0m and sk-ant-\x1b[32m{ansi_secret}\x1b[0m"
            ),
        ),
        tool_call_msg(
            2,
            1,
            77,
            &format!("custom_{tool_secret}"),
            json!({ "payload": format!("{{\"api_key\":\"{escaped_secret}\"}}") }),
        ),
        tool_result_msg(
            3,
            1,
            77,
            &format!("custom_{tool_secret}"),
            &format!("\x1b[32mpassword={escaped_secret}\x1b[0m"),
            true,
        ),
        user_msg(4, 2, "Continue without secrets"),
        assistant_msg(5, 2, "Proceeding cleanly"),
    ];

    let redactor = SnapRedactor::with_literals(&[tool_secret]).unwrap();
    let captured = Arc::new(Mutex::new(None));
    let selector = RecordingSelector {
        captured_prompt: Arc::clone(&captured),
        reply_builder: Arc::new(|prompt: &str| {
            let keys = extract_cell_keys_from_prompt(prompt);
            keys.first().cloned().unwrap_or_default()
        }),
    };

    let result = compact_with_smolscan(
        &messages,
        &ProjectionConstraints::default(),
        &SmolscanConfig::default(),
        &redactor,
        Some(&selector),
    )
    .await
    .unwrap()
    .expect("compaction should succeed");

    let sent_prompt = captured.lock().unwrap().clone().expect("selector called");
    for forbidden in [tool_secret, ansi_secret, escaped_secret] {
        assert!(!sent_prompt.contains(forbidden));
        assert!(!result.summary.contains(forbidden));
        assert!(!result.ledger.render_markdown().contains(forbidden));
        for cell in &result.cells {
            for rec in &cell.records {
                assert!(!rec.text.contains(forbidden));
                if let Some(name) = &rec.tool_name {
                    assert!(!name.contains(forbidden));
                }
            }
        }
    }
}
