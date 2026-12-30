//! Behavior-named integration tests for `oms_snapcompact::inline` (`CS-37`, `CS-48`, `CS-49`,
//! `CS-55`, `CS-84`).

use oms_contracts::{
    BlobRef, CanonicalMessage, ContentBlock, ContentDigest, LogicalCallId, MessageRole,
    ToolOutcome, ToolOutput, ToolResultBlock, TurnId,
};
use oms_platform_fs_safe::WorkspaceBoundary;
use oms_sdk::FixedClock;
use oms_snapcompact::{
    SnapRedactor, SnapRedactorConfig, SnapcompactError,
    inline::{
        InlineImageTransform, InlineImagingConfig, MAX_INDENT_BRACKET_CHARS,
        MAX_TOTAL_INDENT_CHARS, SavingsEntry, SavingsJournal, SavingsJournalConfig,
        SavingsRecordContext, SystemPromptImagingMode, decode_indented_read_brackets,
        encode_indented_read_brackets,
    },
    raster::{
        BitmapFont, SnapRasterConfig, decode_png_rgb, normalize_for_raster, render_snapcompact_png,
        render_text_frames,
    },
};
use serde_json::json;

fn make_user_message(entry_id: u64, text: &str) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|&val| val > 0),
        turn_id: TurnId::new(entry_id),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: text.to_owned(),
        }],
        created_at_unix_ms: entry_id * 1_000,
        injection_receipts: Vec::new(),
    }
}

fn make_tool_result_message(
    entry_id: u64,
    call_id: u64,
    tool_name: &str,
    output: ToolOutput,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|&val| val > 0),
        turn_id: TurnId::new(entry_id),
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

#[test]
fn encode_indented_read_brackets_preserves_indentation_headers_and_roundtrips_losslessly() {
    let numbered_read = "[resolved suffix]\n\
[src/lib.rs#1A2B]\n\
1:fn main() {\n\
2:    let x = 1;\n\
3:\t\t  let y = 2;\n\
4:[·4]literal_bracket\n\
5:200|[·4]prefixed_literal\n\
6:}";
    let encoded = encode_indented_read_brackets(numbered_read, None);
    assert_eq!(
        encoded.lifted_header.as_deref(),
        Some("[resolved suffix]\n[src/lib.rs#1A2B]")
    );
    assert!(encoded.numbered_rows);
    assert!(encoded.indented);
    assert!(encoded.note.contains("[src/lib.rs#1A2B]"));
    assert!(encoded.note.contains("[Indentation:"));
    assert!(encoded.body.contains("2:[·4]let x = 1;"));
    assert!(encoded.body.contains("3:[»2·2]let y = 2;"));
    assert!(encoded.body.contains("4:[0][·4]literal_bracket"));
    assert!(encoded.body.contains("5:[0]200|[·4]prefixed_literal"));

    let expected_rest = numbered_read
        .strip_prefix("[resolved suffix]\n[src/lib.rs#1A2B]\n")
        .unwrap();
    assert_eq!(
        decode_indented_read_brackets(&encoded.body, encoded.numbered_rows),
        expected_rest
    );

    // Raw/unnumbered reads must NOT lift `[path#TAG]` or misread `200:` as a line prefix.
    let raw_read = "[not-a-header#ABCD]\n200:  OK\n  indented raw";
    let raw_encoded = encode_indented_read_brackets(raw_read, Some(false));
    assert!(raw_encoded.lifted_header.is_none());
    assert!(!raw_encoded.numbered_rows);
    assert!(
        raw_encoded
            .body
            .starts_with("[not-a-header#ABCD]\n200:  OK\n[·2]indented raw")
    );
    assert_eq!(
        decode_indented_read_brackets(&raw_encoded.body, false),
        raw_read
    );

    // Auto-detection across elision `...` still recognizes numbered reads.
    let elided_read = "10:alpha\n...\n25:    beta";
    let elided_encoded = encode_indented_read_brackets(elided_read, None);
    assert!(elided_encoded.numbered_rows);
    assert_eq!(elided_encoded.body, "10:alpha\n...\n25:[·4]beta");
}

#[test]
fn inline_transform_swaps_eligible_tool_results_immutably_and_redacts_secrets_before_rasterize() {
    let secret = "INLINE_TOOL_SECRET_7744";
    let big_body = format!(
        "{} {}",
        "searchable log output line with deterministic tokens ".repeat(260),
        secret
    );
    let read_body = format!(
        "[src/worker.rs#CAFE]\n{}",
        (1..=260)
            .map(|line| format!("{line}:    fn item_{line}() {{ /* payload text */ }}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    let error_output = ToolOutput::error("fatal failure ".repeat(500));

    let original_messages = vec![
        make_user_message(1, "inspect logs and worker"),
        make_tool_result_message(2, 101, "grep", ToolOutput::text(big_body.clone())),
        make_tool_result_message(
            3,
            102,
            "read",
            ToolOutput {
                content_blocks: vec![ContentBlock::Text {
                    text: read_body.clone(),
                }],
                details_json: json!({ "rowPrefixes": true }),
                is_error: false,
                artifacts: Vec::new(),
            },
        ),
        make_tool_result_message(4, 103, "bash", error_output),
    ];
    let snapshot_before = original_messages.clone();

    let mut cfg = InlineImagingConfig {
        vision_capable: true,
        render_tool_results: true,
        image_read_results: false,
        min_tool_result_tokens: 1_000,
        frame_token_estimate: 500,
        raster: SnapRasterConfig {
            frame_size: 768,
            cell_width: 8,
            cell_height: 16,
            ..SnapRasterConfig::default()
        },
        ..InlineImagingConfig::default()
    };
    let font = BitmapFont::builtin();
    let redactor = SnapRedactor::with_literals(&[secret]).unwrap();

    // Vision disabled must be a complete no-op.
    let disabled_transform = InlineImageTransform::new(
        InlineImagingConfig {
            vision_capable: false,
            ..cfg.clone()
        },
        font.clone(),
        redactor.clone(),
    )
    .unwrap();
    let noop = disabled_transform
        .transform(&[], &original_messages)
        .unwrap();
    assert!(!noop.changed);
    assert_eq!(noop.rendered_frames.len(), 0);

    // With `image_read_results = false`, `grep` swaps while `read` and error `bash` stay text.
    let transform = InlineImageTransform::new(cfg.clone(), font.clone(), redactor.clone()).unwrap();
    let output = transform.transform(&[], &original_messages).unwrap();
    assert_eq!(original_messages, snapshot_before);
    assert!(output.changed);
    assert_eq!(output.swapped_tool_results.len(), 1);
    assert_eq!(output.swapped_tool_results[0].entry_id, 2);
    assert!(output.total_saved_tokens > 0);
    assert_ne!(output.rendered_frames.len(), 0);
    assert!(
        output
            .rendered_frames
            .iter()
            .any(|frame| frame.redaction_applied)
    );

    // Verify rendered PNG pixels match pre-redacted baseline (zero secret pixels leaked).
    let expected_clean = big_body.replace(secret, "[REDACTED]");
    let passthrough = SnapRedactor::new(&SnapRedactorConfig {
        literal_rules: Vec::new(),
        enable_builtin_detectors: false,
        ..SnapRedactorConfig::default()
    })
    .unwrap();
    let expected_frame =
        render_snapcompact_png(&expected_clean, &cfg.raster, &font, &passthrough).unwrap();
    assert_eq!(
        decode_png_rgb(&output.rendered_frames[0].png_bytes).unwrap(),
        decode_png_rgb(&expected_frame.png_bytes).unwrap()
    );

    // Every emitted ImageRef in the swapped tool result verifies against its rendered PNG bytes.
    if let ContentBlock::ToolResult(result_block) = &output.messages[1].content[0] {
        if let ToolOutcome::Completed { output: tool_out } = &result_block.outcome {
            let image_refs: Vec<&BlobRef> = tool_out
                .content_blocks
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::ImageRef { blob_ref, .. } => Some(blob_ref),
                    _ => None,
                })
                .collect();
            assert_eq!(image_refs.len(), output.rendered_frames.len());
            for (blob_ref, frame) in image_refs.iter().zip(&output.rendered_frames) {
                assert!(blob_ref.verify_sha256_bytes(&frame.png_bytes).is_ok());
            }
        } else {
            panic!("expected Completed outcome");
        }
    } else {
        panic!("expected ToolResult block");
    }

    // Enabling `image_read_results = true` swaps `read` too while lifting `[src/worker.rs#CAFE]`.
    cfg.image_read_results = true;
    let read_transform = InlineImageTransform::new(cfg, font, redactor).unwrap();
    let read_out = read_transform.transform(&[], &original_messages).unwrap();
    assert_eq!(read_out.swapped_tool_results.len(), 2);
    if let ContentBlock::ToolResult(result_block) = &read_out.messages[2].content[0] {
        if let ToolOutcome::Completed { output: tool_out } = &result_block.outcome {
            let note_text = match &tool_out.content_blocks[0] {
                ContentBlock::Text { text } => text.as_str(),
                _ => "",
            };
            assert!(note_text.contains("[src/worker.rs#CAFE]"));
            assert!(note_text.contains("[Indentation:"));
        }
    }
}

#[test]
fn inline_transform_images_agents_md_prompt_and_retracts_swaps_when_later_images_exceed_cap() {
    let repo_rules_block = format!(
        "Base system rules.\n<repo-rules>\n{}\n</repo-rules>\nFooter.",
        "Always check invariants before mutating state in handlers. ".repeat(70)
    );
    let large_tool_text = "deterministic grep output row ".repeat(145);
    let later_user_with_screenshots = CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::new(3),
        role: MessageRole::User,
        content: vec![
            ContentBlock::ImageRef {
                blob_ref: BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b"shot-1")),
                media_type: "image/png".to_owned(),
            },
            ContentBlock::ImageRef {
                blob_ref: BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b"shot-2")),
                media_type: "image/png".to_owned(),
            },
        ],
        created_at_unix_ms: 3_000,
        injection_receipts: Vec::new(),
    };

    let messages = vec![
        make_user_message(1, "begin"),
        make_tool_result_message(2, 201, "grep", ToolOutput::text(large_tool_text)),
        later_user_with_screenshots,
    ];

    let cfg = InlineImagingConfig {
        vision_capable: true,
        render_system_prompt: SystemPromptImagingMode::AgentsMd,
        render_tool_results: true,
        image_limit: 3,
        min_tool_result_tokens: 1_000,
        frame_token_estimate: 500,
        raster: SnapRasterConfig {
            frame_size: 768,
            cell_width: 8,
            cell_height: 16,
            ..SnapRasterConfig::default()
        },
        ..InlineImagingConfig::default()
    };
    let transform = InlineImageTransform::new(
        cfg,
        BitmapFont::builtin(),
        SnapRedactor::default_strict().unwrap(),
    )
    .unwrap();
    let out = transform.transform(&[repo_rules_block], &messages).unwrap();

    assert!(out.system_prompt_swapped);
    assert!(out.system_prompt[0].contains("Base system rules."));
    assert!(out.system_prompt[0].contains("Footer."));
    assert!(!out.system_prompt[0].contains("<repo-rules>"));
    // 2 later screenshots + 1 system-prompt frame = 3 (exact image_limit), forcing tool swap retraction.
    assert_eq!(out.swapped_tool_results.len(), 0);
    assert_eq!(out.retractions.len(), 1);
    assert_eq!(out.retractions[0].entry_id, 2);
}

#[test]
fn savings_journal_persists_privately_deduplicates_and_enforces_bounds_and_confinement() {
    let temp = tempfile::tempdir().unwrap();
    let boundary = WorkspaceBoundary::new(temp.path()).unwrap();

    // Traversal outside workspace boundary must fail closed.
    assert!(matches!(
        SavingsJournal::open_confined(
            &boundary,
            "../escape.jsonl",
            SavingsJournalConfig::default()
        ),
        Err(SnapcompactError::PathConfinement(_))
    ));

    let clock = FixedClock::new(1_700_000_000_000);
    let cfg = SavingsJournalConfig {
        max_entries: 3,
        max_bytes: 2_048,
    };
    let mut journal =
        SavingsJournal::open_confined(&boundary, "state/snapcompact-savings.jsonl", cfg.clone())
            .unwrap();

    // Record via transform_and_record + direct record_with_clock.
    let messages = vec![
        make_user_message(1, "run grep"),
        make_tool_result_message(
            2,
            501,
            "grep",
            ToolOutput::text("repeated grep output payload ".repeat(260)),
        ),
    ];
    let transform_cfg = InlineImagingConfig {
        min_tool_result_tokens: 1_000,
        frame_token_estimate: 500,
        raster: SnapRasterConfig {
            frame_size: 768,
            cell_width: 8,
            cell_height: 16,
            ..SnapRasterConfig::default()
        },
        ..InlineImagingConfig::default()
    };
    let transform = InlineImageTransform::new(
        transform_cfg,
        BitmapFont::builtin(),
        SnapRedactor::default_strict().unwrap(),
    )
    .unwrap();
    let out = transform
        .transform_and_record(
            &[],
            &messages,
            &mut journal,
            &clock,
            SavingsRecordContext {
                session_id: "sess-1",
                provider: "anthropic",
                model: "claude-opus",
            },
        )
        .unwrap();
    assert_eq!(out.swapped_tool_results.len(), 1);
    assert_eq!(journal.entries().len(), 1);

    // Duplicate (session_id, tool_call_id) is ignored.
    let dup = journal
        .record_with_clock(
            &clock,
            SavingsEntry {
                timestamp_ms: 0,
                session_id: "sess-1".to_owned(),
                provider: "anthropic".to_owned(),
                model: "claude-opus".to_owned(),
                tool_call_id: out.swapped_tool_results[0].tool_call_id.clone(),
                saved_tokens: 999,
                frame_count: 1,
            },
        )
        .unwrap();
    assert!(!dup);

    // Zero-token entries are ignored.
    let zero = journal
        .record_with_clock(
            &clock,
            SavingsEntry {
                timestamp_ms: 0,
                session_id: "sess-1".to_owned(),
                provider: "anthropic".to_owned(),
                model: "claude-opus".to_owned(),
                tool_call_id: "call-zero".to_owned(),
                saved_tokens: 0,
                frame_count: 1,
            },
        )
        .unwrap();
    assert!(!zero);

    // Adding 3 more unique entries evicts the oldest so `entries.len() <= max_entries (3)`.
    for idx in 1..=3u64 {
        let added = journal
            .record_with_clock(
                &clock,
                SavingsEntry {
                    timestamp_ms: 0,
                    session_id: "sess-1".to_owned(),
                    provider: "openai".to_owned(),
                    model: "gpt-5".to_owned(),
                    tool_call_id: format!("call-{idx}"),
                    saved_tokens: 1_000 * idx,
                    frame_count: 1,
                },
            )
            .unwrap();
        assert!(added);
    }
    assert_eq!(journal.entries().len(), 3);
    assert_eq!(journal.entries()[0].tool_call_id, "call-1");
    assert_eq!(journal.entries()[2].tool_call_id, "call-3");
    assert!(journal.persisted_bytes() <= cfg.max_bytes);
    assert_eq!(journal.summary().total_saved_tokens, 6_000);

    // Reload from disk verifies atomic persistence and owner-private mode (0600 on Unix).
    let reloaded =
        SavingsJournal::open_confined(&boundary, "state/snapcompact-savings.jsonl", cfg).unwrap();
    assert_eq!(reloaded.entries(), journal.entries());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::symlink_metadata(journal.path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);

        let link_path = temp.path().join("state/symlink-journal.jsonl");
        std::os::unix::fs::symlink(journal.path(), &link_path).unwrap();
        assert!(matches!(
            SavingsJournal::open(link_path, SavingsJournalConfig::default()),
            Err(SnapcompactError::PathConfinement(_))
        ));
    }
}

#[test]
fn inline_transform_swaps_multiple_tool_results_in_one_message_and_redacts_lifted_read_headers() {
    let header_secret = "sk-proj-HeaderSecretValue1234567890";
    let read_body = format!(
        "[configs/{header_secret}.toml#1A2B]\n{}",
        (1..=220)
            .map(|line| format!("{line}:    let field_{line} = \"value\";"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    let grep_body = "matching grep entry for module check ".repeat(140);

    // Single CanonicalMessage containing TWO distinct eligible ToolResult blocks.
    let multi_result_msg = CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(2),
        role: MessageRole::Tool,
        content: vec![
            ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: LogicalCallId::new(301),
                provider_call_id: None,
                provider_item_id: None,
                tool_name: "grep".to_owned(),
                outcome: ToolOutcome::Completed {
                    output: ToolOutput::text(grep_body),
                },
            }),
            ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: LogicalCallId::new(302),
                provider_call_id: None,
                provider_item_id: None,
                tool_name: "read".to_owned(),
                outcome: ToolOutcome::Completed {
                    output: ToolOutput {
                        content_blocks: vec![ContentBlock::Text { text: read_body }],
                        details_json: json!({ "rowPrefixes": true }),
                        is_error: false,
                        artifacts: Vec::new(),
                    },
                },
            }),
        ],
        created_at_unix_ms: 2_000,
        injection_receipts: Vec::new(),
    };

    let messages = vec![make_user_message(1, "inspect both"), multi_result_msg];
    let cfg = InlineImagingConfig {
        image_read_results: true,
        min_tool_result_tokens: 1_000,
        frame_token_estimate: 500,
        raster: SnapRasterConfig {
            frame_size: 768,
            cell_width: 8,
            cell_height: 16,
            ..SnapRasterConfig::default()
        },
        ..InlineImagingConfig::default()
    };
    let transform = InlineImageTransform::new(
        cfg,
        BitmapFont::builtin(),
        SnapRedactor::default_strict().unwrap(),
    )
    .unwrap();
    let out = transform.transform(&[], &messages).unwrap();

    assert_eq!(out.swapped_tool_results.len(), 2);
    assert_eq!(out.swapped_tool_results[0].tool_call_id, "logical_call:301");
    assert_eq!(out.swapped_tool_results[1].tool_call_id, "logical_call:302");

    // Both ToolResult blocks in out.messages[1] must be swapped independently with distinct frames,
    // and the lifted read header in ContentBlock::Text must be redacted.
    let first_ref = match &out.messages[1].content[0] {
        ContentBlock::ToolResult(res) => match &res.outcome {
            ToolOutcome::Completed { output } => match &output.content_blocks[1] {
                ContentBlock::ImageRef { blob_ref, .. } => blob_ref.clone(),
                other => panic!("expected ImageRef for first result, got {other:?}"),
            },
            other => panic!("expected Completed, got {other:?}"),
        },
        other => panic!("expected ToolResult, got {other:?}"),
    };
    let (second_note, second_ref) = match &out.messages[1].content[1] {
        ContentBlock::ToolResult(res) => match &res.outcome {
            ToolOutcome::Completed { output } => {
                let note = match &output.content_blocks[0] {
                    ContentBlock::Text { text } => text.clone(),
                    other => panic!("expected Text note, got {other:?}"),
                };
                let bref = match &output.content_blocks[1] {
                    ContentBlock::ImageRef { blob_ref, .. } => blob_ref.clone(),
                    other => panic!("expected ImageRef for second result, got {other:?}"),
                };
                (note, bref)
            }
            other => panic!("expected Completed, got {other:?}"),
        },
        other => panic!("expected ToolResult, got {other:?}"),
    };
    assert_ne!(first_ref, second_ref);
    assert!(!second_note.contains(header_secret));
    assert!(second_note.contains("[REDACTED]"));
}

#[test]
fn inline_transform_refuses_silent_truncation_and_enforces_cumulative_byte_budget() {
    let font = BitmapFont::builtin();
    let redactor = SnapRedactor::default_strict().unwrap();

    // Frame capacity at 128px with 8x16 cells = 16 * 8 = 128 chars/frame; 1 frame cannot hold 5000 chars.
    let huge_text = "word ".repeat(1_000);
    let truncation_cfg = InlineImagingConfig {
        render_system_prompt: SystemPromptImagingMode::All,
        max_system_prompt_frames: 1,
        min_tool_result_tokens: 500,
        frame_token_estimate: 100,
        raster: SnapRasterConfig {
            frame_size: 128,
            cell_width: 8,
            cell_height: 16,
            max_frames: 1,
            ..SnapRasterConfig::default()
        },
        ..InlineImagingConfig::default()
    };
    let trunc_transform =
        InlineImageTransform::new(truncation_cfg, font.clone(), redactor.clone()).unwrap();
    let messages = vec![
        make_user_message(1, "go"),
        make_tool_result_message(2, 401, "grep", ToolOutput::text(huge_text.clone())),
    ];
    let out = trunc_transform.transform(&[huge_text], &messages).unwrap();
    assert!(!out.changed);
    assert!(!out.system_prompt_swapped);
    assert_eq!(out.swapped_tool_results.len(), 0);

    // Measure one frame's base64 size, then set `max_total_bytes` to fit 1 swap but NOT 2 swaps.
    let single_body = "distinct line of searchable payload content ".repeat(100);
    let probe_raster = SnapRasterConfig {
        frame_size: 768,
        cell_width: 8,
        cell_height: 16,
        ..SnapRasterConfig::default()
    };
    let single_frame =
        render_snapcompact_png(&single_body, &probe_raster, &font, &redactor).unwrap();
    let budget_for_one = single_frame.png_base64.len() + 64;

    let budget_cfg = InlineImagingConfig {
        min_tool_result_tokens: 1_000,
        frame_token_estimate: 500,
        raster: SnapRasterConfig {
            max_total_bytes: budget_for_one,
            ..probe_raster
        },
        ..InlineImagingConfig::default()
    };
    let budget_transform = InlineImageTransform::new(budget_cfg, font, redactor).unwrap();
    let two_results = vec![
        make_user_message(1, "two large outputs"),
        make_tool_result_message(2, 402, "grep", ToolOutput::text(single_body.clone())),
        make_tool_result_message(3, 403, "grep", ToolOutput::text(single_body)),
    ];
    let budget_out = budget_transform.transform(&[], &two_results).unwrap();
    assert_eq!(budget_out.swapped_tool_results.len(), 1);
    let total_b64: usize = budget_out
        .rendered_frames
        .iter()
        .map(|frame| frame.png_base64.len())
        .sum();
    assert!(total_b64 <= budget_for_one);
}

#[test]
fn savings_journal_preserves_history_on_oversized_entry_and_rejects_control_only_ids() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("state/bounded.jsonl");
    let cfg = SavingsJournalConfig {
        max_entries: 16,
        max_bytes: 256,
    };
    let mut journal = SavingsJournal::open(path.clone(), cfg.clone()).unwrap();

    assert!(
        journal
            .record_entry(SavingsEntry {
                timestamp_ms: 1,
                session_id: "s1".to_owned(),
                provider: "p".to_owned(),
                model: "m".to_owned(),
                tool_call_id: "c1".to_owned(),
                saved_tokens: 500,
                frame_count: 1,
            })
            .unwrap()
    );
    let bytes_before = std::fs::read(&path).unwrap();

    // An entry whose serialized JSON exceeds `max_bytes` must fail closed WITHOUT wiping history.
    let oversized_err = journal.record_entry(SavingsEntry {
        timestamp_ms: 2,
        session_id: "s1".to_owned(),
        provider: "p".to_owned(),
        model: "m".repeat(300),
        tool_call_id: "c2".to_owned(),
        saved_tokens: 700,
        frame_count: 1,
    });
    assert!(matches!(
        oversized_err,
        Err(SnapcompactError::JournalLimitExceeded { .. })
    ));
    assert_eq!(journal.entries().len(), 1);
    assert_eq!(journal.entries()[0].tool_call_id, "c1");
    assert_eq!(std::fs::read(&path).unwrap(), bytes_before);

    // ANSI/control-only IDs must be rejected after sanitization instead of persisting as `""`.
    assert!(
        !journal
            .record_entry(SavingsEntry {
                timestamp_ms: 3,
                session_id: "\x1b[31m".to_owned(),
                provider: "p".to_owned(),
                model: "m".to_owned(),
                tool_call_id: "c3".to_owned(),
                saved_tokens: 500,
                frame_count: 1,
            })
            .unwrap()
    );
    assert_eq!(journal.entries().len(), 1);

    // Loading a journal containing an ANSI-only ID fails closed as JournalCorrupted.
    let bad_path = temp.path().join("bad.jsonl");
    std::fs::write(
        &bad_path,
        "{\"timestamp_ms\":1,\"session_id\":\"\\u001b[31m\",\"provider\":\"p\",\"model\":\"m\",\"tool_call_id\":\"c1\",\"saved_tokens\":10,\"frame_count\":1}\n",
    )
    .unwrap();
    assert!(matches!(
        SavingsJournal::open(bad_path, cfg),
        Err(SnapcompactError::JournalCorrupted { .. })
    ));
}

#[test]
fn inline_transform_preserves_artifact_and_redacted_blocks_with_smolscan_placeholders_and_accounting()
 {
    let font = BitmapFont::builtin();
    let secret = "INLINE_META_SECRET_4488";
    let redactor = SnapRedactor::with_literals(&[secret]).unwrap();
    let passthrough = SnapRedactor::new(&SnapRedactorConfig {
        literal_rules: Vec::new(),
        enable_builtin_detectors: false,
        ..SnapRedactorConfig::default()
    })
    .unwrap();

    let lead_text = "searchable build diagnostics line with stable tokens ".repeat(64);
    let tail_text = "trailing diagnostic summary line with verification markers ".repeat(14);
    let labeled_artifact = ContentBlock::ArtifactRef {
        blob_ref: BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b"artifact-json-payload")),
        media_type: "application/json".to_owned(),
        label: Some(format!("report-{secret}.json")),
    };
    let unlabeled_artifact = ContentBlock::ArtifactRef {
        blob_ref: BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b"artifact-pdf-payload")),
        media_type: "application/pdf".to_owned(),
        label: None,
    };
    let redacted_block = ContentBlock::Redacted {
        reason: "credential_scrubbed".to_owned(),
        digest: Some(ContentDigest::sha256_of(b"redacted-span")),
    };
    let source_image = ContentBlock::ImageRef {
        blob_ref: BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b"source-screenshot")),
        media_type: "image/png".to_owned(),
    };

    let mixed_output = ToolOutput {
        content_blocks: vec![
            ContentBlock::Text {
                text: lead_text.clone(),
            },
            labeled_artifact.clone(),
            unlabeled_artifact.clone(),
            redacted_block.clone(),
            source_image.clone(),
            ContentBlock::Text {
                text: tail_text.clone(),
            },
        ],
        details_json: json!({}),
        is_error: false,
        artifacts: Vec::new(),
    };

    let messages = vec![
        make_user_message(1, "inspect mixed tool output"),
        make_tool_result_message(2, 601, "grep", mixed_output),
    ];
    let snapshot_before = messages.clone();

    let cfg = InlineImagingConfig {
        min_tool_result_tokens: 1_000,
        frame_token_estimate: 500,
        raster: SnapRasterConfig {
            frame_size: 768,
            cell_width: 8,
            cell_height: 16,
            ..SnapRasterConfig::default()
        },
        ..InlineImagingConfig::default()
    };
    let transform = InlineImageTransform::new(cfg.clone(), font.clone(), redactor.clone()).unwrap();
    let out = transform.transform(&[], &messages).unwrap();

    assert_eq!(messages, snapshot_before);
    assert!(out.changed);
    assert_eq!(out.swapped_tool_results.len(), 1);
    assert_eq!(out.swapped_tool_results[0].text_tokens, 1_055);
    assert_eq!(out.swapped_tool_results[0].estimated_saved_tokens, 555);
    assert_eq!(out.rendered_frames.len(), 1);
    assert!(out.rendered_frames[0].redaction_applied);

    // Rendered PNG must match the exact smolscan placeholders (with secrets redacted) and differ
    // from text-only rendering.
    let expected_frame_text = [
        lead_text.as_str(),
        "[artifact: report-[REDACTED].json (application/json)]",
        "[artifact: application/pdf]",
        "[redacted: credential_scrubbed]",
        "[Source image 1 was attached here in the original tool result.]",
        tail_text.as_str(),
    ]
    .join("\n");
    let expected_frame =
        render_snapcompact_png(&expected_frame_text, &cfg.raster, &font, &passthrough).unwrap();
    let text_only_frame = render_snapcompact_png(
        &format!("{lead_text}\n{tail_text}"),
        &cfg.raster,
        &font,
        &passthrough,
    )
    .unwrap();
    assert_eq!(
        decode_png_rgb(&out.rendered_frames[0].png_bytes).unwrap(),
        decode_png_rgb(&expected_frame.png_bytes).unwrap()
    );
    assert_ne!(
        decode_png_rgb(&out.rendered_frames[0].png_bytes).unwrap(),
        decode_png_rgb(&text_only_frame.png_bytes).unwrap()
    );

    // Rebuilt ToolOutput must preserve ArtifactRef, Redacted, and original ImageRef verbatim in
    // their original relative order after the note and rendered frame(s).
    let ContentBlock::ToolResult(result_block) = &out.messages[1].content[0] else {
        panic!("expected ToolResult block");
    };
    let ToolOutcome::Completed { output: rebuilt } = &result_block.outcome else {
        panic!("expected Completed outcome");
    };
    assert!(matches!(
        rebuilt.content_blocks[0],
        ContentBlock::Text { .. }
    ));
    assert!(matches!(
        rebuilt.content_blocks[1],
        ContentBlock::ImageRef { .. }
    ));
    let tail_blocks = &rebuilt.content_blocks[2..];
    assert_eq!(tail_blocks.len(), 5);
    assert_eq!(tail_blocks[0], labeled_artifact);
    assert_eq!(tail_blocks[1], unlabeled_artifact);
    assert_eq!(tail_blocks[2], redacted_block);
    assert!(matches!(tail_blocks[3], ContentBlock::Text { .. }));
    assert_eq!(tail_blocks[4], source_image);

    // A tool result whose bulk is only a verbatim-preserved Redacted block (and tiny Text) must
    // NOT be swapped because preserving Redacted verbatim leaves no compactable text savings.
    let redacted_only_messages = vec![
        make_user_message(1, "check redacted-only output"),
        make_tool_result_message(
            2,
            602,
            "grep",
            ToolOutput {
                content_blocks: vec![
                    ContentBlock::Text {
                        text: "short note".to_owned(),
                    },
                    ContentBlock::Redacted {
                        reason: "x".repeat(6_000),
                        digest: None,
                    },
                ],
                details_json: json!({}),
                is_error: false,
                artifacts: Vec::new(),
            },
        ),
    ];
    let redacted_only_out = transform.transform(&[], &redacted_only_messages).unwrap();
    assert!(!redacted_only_out.changed);
    assert_eq!(redacted_only_out.swapped_tool_results.len(), 0);

    // Zero-Text multi-block output (400 Redacted + ArtifactRef blocks whose synthetic `\n` join
    // separators would otherwise leak ~100 tokens) must NOT swap even under low thresholds.
    let low_threshold_transform = InlineImageTransform::new(
        InlineImagingConfig {
            min_tool_result_tokens: 100,
            frame_token_estimate: 50,
            ..cfg.clone()
        },
        font.clone(),
        redactor.clone(),
    )
    .unwrap();
    let mut zero_text_blocks: Vec<ContentBlock> = (0..400)
        .map(|_| ContentBlock::Redacted {
            reason: "r".to_owned(),
            digest: None,
        })
        .collect();
    zero_text_blocks.push(labeled_artifact.clone());
    let zero_text_messages = vec![
        make_user_message(1, "check zero-text multi-block output"),
        make_tool_result_message(
            2,
            605,
            "grep",
            ToolOutput {
                content_blocks: zero_text_blocks,
                details_json: json!({}),
                is_error: false,
                artifacts: Vec::new(),
            },
        ),
    ];
    let zero_text_out = low_threshold_transform
        .transform(&[], &zero_text_messages)
        .unwrap();
    assert!(!zero_text_out.changed);
    assert_eq!(zero_text_out.swapped_tool_results.len(), 0);

    // Sub-threshold Text (3,996 chars = 999 tokens < 1,000) paired with ArtifactRef blocks must
    // NOT cross the min_tool_result_tokens threshold due to placeholder/separator drift.
    let sub_threshold_messages = vec![
        make_user_message(1, "check sub-threshold text plus artifacts"),
        make_tool_result_message(
            2,
            606,
            "grep",
            ToolOutput {
                content_blocks: vec![
                    ContentBlock::Text {
                        text: "a".repeat(3_996),
                    },
                    labeled_artifact.clone(),
                    unlabeled_artifact.clone(),
                    labeled_artifact,
                    unlabeled_artifact,
                ],
                details_json: json!({}),
                is_error: false,
                artifacts: Vec::new(),
            },
        ),
    ];
    let sub_threshold_out = transform.transform(&[], &sub_threshold_messages).unwrap();
    assert!(!sub_threshold_out.changed);
    assert_eq!(sub_threshold_out.swapped_tool_results.len(), 0);

    // Artifact/redaction placeholders must also count toward the untruncated frame cap: text that
    // fits in 1 frame alone swaps cleanly, while the exact same text plus artifact/redaction
    // placeholders that push it past 1 frame refuses silent truncation and stays plain text.
    let tight_cfg = InlineImagingConfig {
        min_tool_result_tokens: 450,
        frame_token_estimate: 100,
        raster: SnapRasterConfig {
            frame_size: 512,
            cell_width: 8,
            cell_height: 16,
            max_frames: 1,
            ..SnapRasterConfig::default()
        },
        ..InlineImagingConfig::default()
    };
    let tight_transform = InlineImageTransform::new(tight_cfg, font, redactor).unwrap();
    // 512px / 8x16 = 64 * 32 = 2,048 cells/frame; 335 * 6 = 2,010 chars fits in 1 frame alone
    // (2,009 after trimming trailing space), whereas adding the artifact + redaction placeholders
    // pushes total rendered cells above 2,048.
    let boundary_text = "token ".repeat(335);
    let text_alone_messages = vec![
        make_user_message(1, "tight budget text alone"),
        make_tool_result_message(2, 603, "grep", ToolOutput::text(boundary_text.clone())),
    ];
    let text_alone_out = tight_transform
        .transform(&[], &text_alone_messages)
        .unwrap();
    assert!(text_alone_out.changed);
    assert_eq!(text_alone_out.swapped_tool_results.len(), 1);
    assert_eq!(text_alone_out.rendered_frames.len(), 1);

    let overflow_messages = vec![
        make_user_message(1, "tight budget with metadata blocks"),
        make_tool_result_message(
            2,
            604,
            "grep",
            ToolOutput {
                content_blocks: vec![
                    ContentBlock::Text {
                        text: boundary_text,
                    },
                    ContentBlock::ArtifactRef {
                        blob_ref: BlobRef::from_sha256_digest(&ContentDigest::sha256_of(b"art")),
                        media_type: "application/json".to_owned(),
                        label: Some("detailed-execution-trace-report.json".to_owned()),
                    },
                    ContentBlock::Redacted {
                        reason: "secret_credentials_scrubbed".to_owned(),
                        digest: None,
                    },
                ],
                details_json: json!({}),
                is_error: false,
                artifacts: Vec::new(),
            },
        ),
    ];
    let overflow_out = tight_transform.transform(&[], &overflow_messages).unwrap();
    assert!(!overflow_out.changed);
    assert_eq!(overflow_out.swapped_tool_results.len(), 0);
}

#[test]
fn indented_read_brackets_encode_long_runs_as_bounded_chunks_and_roundtrip_losslessly() {
    assert_eq!(MAX_INDENT_BRACKET_CHARS, 4_096);

    // Exact ceiling (4,096 spaces and 2,048 tabs + 2,048 spaces) encodes into a single bracket and
    // decodes back losslessly.
    let exact_spaces = format!("{}exact_limit", " ".repeat(MAX_INDENT_BRACKET_CHARS));
    let exact_encoded = encode_indented_read_brackets(&exact_spaces, Some(false));
    assert!(exact_encoded.indented);
    assert_eq!(
        exact_encoded.body,
        format!("[\u{00B7}{MAX_INDENT_BRACKET_CHARS}]exact_limit")
    );
    assert_eq!(
        decode_indented_read_brackets(&exact_encoded.body, false),
        exact_spaces
    );

    let half = MAX_INDENT_BRACKET_CHARS / 2;
    let exact_mixed = format!("{}{}mixed_limit", "\t".repeat(half), " ".repeat(half));
    let exact_mixed_encoded = encode_indented_read_brackets(&exact_mixed, Some(false));
    assert!(exact_mixed_encoded.indented);
    assert_eq!(
        exact_mixed_encoded.body,
        format!("[\u{00BB}{half}\u{00B7}{half}]mixed_limit")
    );
    assert_eq!(
        decode_indented_read_brackets(&exact_mixed_encoded.body, false),
        exact_mixed
    );

    // Above the per-bracket ceiling (4,097 spaces, 10,000 numbered spaces, and 2,048 tabs + 2,049
    // spaces), encoding splits indentation end to end into consecutive bounded bracket chunks so
    // raster normalization never trims it and decoding round-trips losslessly.
    let over_by_one = format!("{}over_one", " ".repeat(MAX_INDENT_BRACKET_CHARS + 1));
    let over_encoded = encode_indented_read_brackets(&over_by_one, Some(false));
    assert!(over_encoded.indented);
    assert!(over_encoded.note.contains("[Indentation:"));
    assert_eq!(
        over_encoded.body,
        format!("[\u{00B7}{MAX_INDENT_BRACKET_CHARS}][\u{00B7}1]over_one")
    );
    assert_eq!(normalize_for_raster(&over_encoded.body), over_encoded.body);
    assert_eq!(
        decode_indented_read_brackets(&over_encoded.body, false),
        over_by_one
    );

    let way_over = format!("10:{}deep_numbered", " ".repeat(10_000));
    let way_over_encoded = encode_indented_read_brackets(&way_over, Some(true));
    assert!(way_over_encoded.indented);
    assert_eq!(
        way_over_encoded.body,
        format!(
            "10:[\u{00B7}{MAX_INDENT_BRACKET_CHARS}][\u{00B7}{MAX_INDENT_BRACKET_CHARS}][\u{00B7}1808]deep_numbered"
        )
    );
    assert_eq!(
        normalize_for_raster(&way_over_encoded.body),
        way_over_encoded.body
    );
    assert_eq!(
        decode_indented_read_brackets(&way_over_encoded.body, true),
        way_over
    );

    let mixed_over = format!("{}{}mixed_over", "\t".repeat(half), " ".repeat(half + 1));
    let mixed_over_encoded = encode_indented_read_brackets(&mixed_over, Some(false));
    assert!(mixed_over_encoded.indented);
    assert_eq!(
        mixed_over_encoded.body,
        format!("[\u{00BB}{half}\u{00B7}{half}][\u{00B7}1]mixed_over")
    );
    assert_eq!(
        normalize_for_raster(&mixed_over_encoded.body),
        mixed_over_encoded.body
    );
    assert_eq!(
        decode_indented_read_brackets(&mixed_over_encoded.body, false),
        mixed_over
    );

    // Alternating tabs/spaces and whitespace-only lines exceeding 4,096 chars encode into bounded
    // chunks, survive raster normalization intact, and round-trip losslessly.
    let alternating_deep = format!("{}alt_deep", " \t".repeat(2_500));
    let alt_encoded = encode_indented_read_brackets(&alternating_deep, Some(false));
    assert!(alt_encoded.indented);
    assert!(!alt_encoded.body.starts_with([' ', '\t']));
    assert_eq!(normalize_for_raster(&alt_encoded.body), alt_encoded.body);
    assert_eq!(
        decode_indented_read_brackets(&alt_encoded.body, false),
        alternating_deep
    );

    let ws_only_deep = format!("top\n{}\nbottom", " ".repeat(5_000));
    let ws_only_encoded = encode_indented_read_brackets(&ws_only_deep, Some(false));
    assert!(ws_only_encoded.indented);
    assert_eq!(
        ws_only_encoded.body,
        format!("top\n[\u{00B7}{MAX_INDENT_BRACKET_CHARS}][\u{00B7}904]\nbottom")
    );
    assert!(
        normalize_for_raster(&ws_only_encoded.body).contains(&format!(
            "[\u{00B7}{MAX_INDENT_BRACKET_CHARS}][\u{00B7}904]"
        ))
    );
    assert_eq!(
        decode_indented_read_brackets(&ws_only_encoded.body, false),
        ws_only_deep
    );

    // Indented lines (both within and above 4,096) whose own content opens with a count bracket or
    // `[0]` terminate their indentation chunks with `[0]` for unambiguous lossless round-trips.
    let indented_with_literal_bracket = "    [\u{00B7}2]literal";
    let ind_lit_encoded = encode_indented_read_brackets(indented_with_literal_bracket, Some(false));
    assert_eq!(ind_lit_encoded.body, "[\u{00B7}4][0][\u{00B7}2]literal");
    assert_eq!(
        decode_indented_read_brackets(&ind_lit_encoded.body, false),
        indented_with_literal_bracket
    );

    let indented_with_zero_escape = "    [0]literal";
    let ind_zero_encoded = encode_indented_read_brackets(indented_with_zero_escape, Some(false));
    assert_eq!(ind_zero_encoded.body, "[\u{00B7}4][0][0]literal");
    assert_eq!(
        decode_indented_read_brackets(&ind_zero_encoded.body, false),
        indented_with_zero_escape
    );

    let deep_with_literal_bracket = format!(
        "1:{}[\u{00B7}2]deep_literal",
        " ".repeat(MAX_INDENT_BRACKET_CHARS + 1)
    );
    let deep_lit_encoded = encode_indented_read_brackets(&deep_with_literal_bracket, Some(true));
    assert_eq!(
        deep_lit_encoded.body,
        format!("1:[\u{00B7}{MAX_INDENT_BRACKET_CHARS}][\u{00B7}1][0][\u{00B7}2]deep_literal")
    );
    assert_eq!(
        decode_indented_read_brackets(&deep_lit_encoded.body, true),
        deep_with_literal_bracket
    );

    let deep_with_oversized_literal = format!(
        "{}[\u{00B7}{}]oversized_literal",
        " ".repeat(MAX_INDENT_BRACKET_CHARS + 1),
        MAX_INDENT_BRACKET_CHARS + 1
    );
    let deep_over_lit_encoded =
        encode_indented_read_brackets(&deep_with_oversized_literal, Some(false));
    assert_eq!(
        deep_over_lit_encoded.body,
        format!(
            "[\u{00B7}{MAX_INDENT_BRACKET_CHARS}][\u{00B7}1][\u{00B7}{}]oversized_literal",
            MAX_INDENT_BRACKET_CHARS + 1
        )
    );
    assert_eq!(
        decode_indented_read_brackets(&deep_over_lit_encoded.body, false),
        deep_with_oversized_literal
    );

    // Literal count-bracket text respects the exact per-bracket ceiling for `[0]` escaping.
    let literal_at_cap = format!("[\u{00B7}{MAX_INDENT_BRACKET_CHARS}]literal_at_cap");
    let lit_cap_encoded = encode_indented_read_brackets(&literal_at_cap, Some(false));
    assert_eq!(lit_cap_encoded.body, format!("[0]{literal_at_cap}"));
    assert_eq!(
        decode_indented_read_brackets(&lit_cap_encoded.body, false),
        literal_at_cap
    );

    let literal_over_cap = format!("[\u{00B7}{}]literal_over_cap", MAX_INDENT_BRACKET_CHARS + 1);
    let lit_over_encoded = encode_indented_read_brackets(&literal_over_cap, Some(false));
    assert_eq!(lit_over_encoded.body, literal_over_cap);
    assert_eq!(
        decode_indented_read_brackets(&lit_over_encoded.body, false),
        literal_over_cap
    );

    let literal_multi_over = format!("[\u{00BB}{half}\u{00B7}{}]multi_over", half + 1);
    let lit_multi_encoded = encode_indented_read_brackets(&literal_multi_over, Some(false));
    assert_eq!(lit_multi_encoded.body, literal_multi_over);
    assert_eq!(
        decode_indented_read_brackets(&lit_multi_encoded.body, false),
        literal_multi_over
    );

    // Direct decoder rejects oversized single runs and oversized multi-run totals without expanding.
    let multi_run_bomb =
        format!("[\u{00B7}{MAX_INDENT_BRACKET_CHARS}\u{00BB}{MAX_INDENT_BRACKET_CHARS}]bomb");
    assert_eq!(
        decode_indented_read_brackets(&multi_run_bomb, false),
        multi_run_bomb
    );
    assert_eq!(
        decode_indented_read_brackets("[\u{00B7}999999999]bomb", false),
        "[\u{00B7}999999999]bomb"
    );
    assert_eq!(
        decode_indented_read_brackets(
            &format!("[\u{00B7}4][\u{00B7}{}]tail", MAX_INDENT_BRACKET_CHARS + 1),
            false
        ),
        format!("    [\u{00B7}{}]tail", MAX_INDENT_BRACKET_CHARS + 1)
    );
}

#[test]
fn inline_read_imaging_renders_deep_indentation_as_bounded_bracket_chunks_without_trimming() {
    let font = BitmapFont::builtin();
    let redactor = SnapRedactor::default_strict().unwrap();

    let deep_spaces = " ".repeat(MAX_INDENT_BRACKET_CHARS + 4);
    let deep_tabs = "\t".repeat(MAX_INDENT_BRACKET_CHARS + 5);
    let mut read_lines = Vec::with_capacity(62);
    read_lines.push("[src/deep.rs#BEEF]".to_owned());
    read_lines.push(format!("1:{deep_spaces}let deep_marker = 42;"));
    read_lines.push(format!("2:{deep_tabs}let tab_marker = 43;"));
    for line_no in 3..=60 {
        read_lines.push(format!(
            "{line_no}:let stable_padding_row_{line_no} = \"deterministic_payload_text\";"
        ));
    }
    let read_body = read_lines.join("\n");

    let messages = vec![
        make_user_message(1, "inspect deeply indented file"),
        make_tool_result_message(
            2,
            701,
            "read",
            ToolOutput {
                content_blocks: vec![ContentBlock::Text {
                    text: read_body.clone(),
                }],
                details_json: json!({ "rowPrefixes": true }),
                is_error: false,
                artifacts: Vec::new(),
            },
        ),
    ];

    let cfg = InlineImagingConfig {
        image_read_results: true,
        min_tool_result_tokens: 1_000,
        frame_token_estimate: 500,
        raster: SnapRasterConfig {
            frame_size: 768,
            cell_width: 8,
            cell_height: 16,
            ..SnapRasterConfig::default()
        },
        ..InlineImagingConfig::default()
    };
    let transform = InlineImageTransform::new(cfg.clone(), font.clone(), redactor.clone()).unwrap();
    let out = transform.transform(&[], &messages).unwrap();

    assert!(out.changed);
    assert_eq!(out.swapped_tool_results.len(), 1);
    assert_ne!(out.rendered_frames.len(), 0);

    let ContentBlock::ToolResult(result_block) = &out.messages[1].content[0] else {
        panic!("expected ToolResult block");
    };
    let ToolOutcome::Completed { output: rebuilt } = &result_block.outcome else {
        panic!("expected Completed outcome");
    };
    let ContentBlock::Text { text: note_text } = &rebuilt.content_blocks[0] else {
        panic!("expected Text note block");
    };
    assert!(note_text.contains("[src/deep.rs#BEEF]"));
    assert!(note_text.contains("[Indentation:"));

    // Rendered frame pixels must match exact bounded chunks for both >4,096 spaces and tabs, and
    // differ from literal whitespace that raster normalization would collapse.
    let expected_chunked_body = format!(
        "1:[\u{00B7}{MAX_INDENT_BRACKET_CHARS}][\u{00B7}4]let deep_marker = 42;\n2:[\u{00BB}{MAX_INDENT_BRACKET_CHARS}][\u{00BB}5]let tab_marker = 43;\n{}",
        read_lines[3..].join("\n")
    );
    let collapsed_literal_body = format!(
        "1:{deep_spaces}let deep_marker = 42;\n2:{deep_tabs}let tab_marker = 43;\n{}",
        read_lines[3..].join("\n")
    );
    let expected_frames =
        render_text_frames(&expected_chunked_body, &cfg.raster, &font, &redactor).unwrap();
    let collapsed_frames =
        render_text_frames(&collapsed_literal_body, &cfg.raster, &font, &redactor).unwrap();

    assert_eq!(out.rendered_frames.len(), expected_frames.len());
    assert_eq!(
        decode_png_rgb(&out.rendered_frames[0].png_bytes).unwrap(),
        decode_png_rgb(&expected_frames[0].png_bytes).unwrap()
    );
    assert_ne!(
        decode_png_rgb(&out.rendered_frames[0].png_bytes).unwrap(),
        decode_png_rgb(&collapsed_frames[0].png_bytes).unwrap()
    );
}

#[test]
fn decode_indented_read_brackets_enforces_cumulative_anti_amplification_ceiling_atomically() {
    assert_eq!(MAX_TOTAL_INDENT_CHARS, 1_048_576);
    let max_full_chunks = MAX_TOTAL_INDENT_CHARS / MAX_INDENT_BRACKET_CHARS;
    assert_eq!(max_full_chunks, 256);

    // Exact cumulative ceiling (256 * 4,096 = 1,048,576 spaces) encodes and decodes losslessly.
    let exact_cap_input = format!("{}exact_cap", " ".repeat(MAX_TOTAL_INDENT_CHARS));
    let exact_cap_encoded = encode_indented_read_brackets(&exact_cap_input, Some(false));
    assert_eq!(
        exact_cap_encoded.body,
        format!(
            "{}exact_cap",
            format!("[\u{00B7}{MAX_INDENT_BRACKET_CHARS}]").repeat(max_full_chunks)
        )
    );
    assert_eq!(
        decode_indented_read_brackets(&exact_cap_encoded.body, false),
        exact_cap_input
    );

    // The encoder applies the same cumulative ceiling before emitting any brackets. A single-line
    // or multi-line overage is returned wholly unencoded for callers to retain as crisp text.
    let over_cap_input = format!("{}over_cap", " ".repeat(MAX_TOTAL_INDENT_CHARS + 1));
    let over_cap_encoded = encode_indented_read_brackets(&over_cap_input, Some(false));
    assert!(over_cap_encoded.indentation_budget_exceeded);
    assert!(!over_cap_encoded.indented);
    assert_eq!(over_cap_encoded.body, over_cap_input);
    assert_eq!(
        decode_indented_read_brackets(&over_cap_encoded.body, false),
        over_cap_input
    );

    let cumulative_over_input = format!("1:{}first\n2: second", " ".repeat(MAX_TOTAL_INDENT_CHARS));
    let cumulative_over_encoded = encode_indented_read_brackets(&cumulative_over_input, Some(true));
    assert!(cumulative_over_encoded.indentation_budget_exceeded);
    assert_eq!(cumulative_over_encoded.body, cumulative_over_input);

    // Single-line consecutive-chunk amplification bomb (100,000 * 4,096 = ~410 MB potential
    // expansion from ~800 KB input) fails closed atomically with zero expanded whitespace.
    let single_line_bomb = format!(
        "{}bomb",
        format!("[\u{00B7}{MAX_INDENT_BRACKET_CHARS}]").repeat(100_000)
    );
    let decoded_single_bomb = decode_indented_read_brackets(&single_line_bomb, false);
    assert_eq!(decoded_single_bomb, single_line_bomb);

    // Over-budget single line carrying a trailing `[0]` terminator stays completely literal
    // (never half-decoded and never stripping `[0]`), both unnumbered and numbered.
    let over_with_zero = format!(
        "{}[0][\u{00B7}2]literal",
        format!("[\u{00B7}{MAX_INDENT_BRACKET_CHARS}]").repeat(max_full_chunks + 1)
    );
    assert_eq!(
        decode_indented_read_brackets(&over_with_zero, false),
        over_with_zero
    );
    let numbered_over_with_zero = format!("7:{over_with_zero}");
    assert_eq!(
        decode_indented_read_brackets(&numbered_over_with_zero, true),
        numbered_over_with_zero
    );

    // Partial remaining budget: line 1 consumes 255 * 4,096 (leaving 4,096); line 2 requests
    // 4,097 + `[0]` and must fail closed atomically without partial decoding; line 3 fits within
    // the remaining 4,096 and decodes cleanly; line 4 (`[0]` escape, 0 indent) still unescapes.
    let partial_doc = [
        format!(
            "{}line1",
            format!("[\u{00B7}{MAX_INDENT_BRACKET_CHARS}]").repeat(max_full_chunks - 1)
        ),
        format!("[\u{00B7}{MAX_INDENT_BRACKET_CHARS}][\u{00B7}1][0][\u{00B7}2]line2"),
        "[\u{00B7}4]line3".to_owned(),
        "[0][\u{00B7}4]line4".to_owned(),
    ]
    .join("\n");
    let decoded_partial = decode_indented_read_brackets(&partial_doc, false);
    let partial_lines: Vec<&str> = decoded_partial.split('\n').collect();
    assert_eq!(partial_lines.len(), 4);
    assert_eq!(
        partial_lines[0],
        format!(
            "{}line1",
            " ".repeat((max_full_chunks - 1) * MAX_INDENT_BRACKET_CHARS)
        )
    );
    assert_eq!(
        partial_lines[1],
        format!("[\u{00B7}{MAX_INDENT_BRACKET_CHARS}][\u{00B7}1][0][\u{00B7}2]line2")
    );
    assert_eq!(partial_lines[2], "    line3");
    assert_eq!(partial_lines[3], "[\u{00B7}4]line4");

    // Multi-line amplification bomb (10,000 lines * 4,096 = ~41 MB potential expansion from
    // ~120 KB input): first 256 lines decode to exact cumulative cap, remaining 9,744 lines fail
    // closed atomically and stay literal.
    let total_bomb_lines = 10_000usize;
    let chunk_row = format!("[\u{00B7}{MAX_INDENT_BRACKET_CHARS}]row");
    let multi_line_bomb = vec![chunk_row.as_str(); total_bomb_lines].join("\n");
    let decoded_multi = decode_indented_read_brackets(&multi_line_bomb, false);
    assert!(decoded_multi.len() <= multi_line_bomb.len() + MAX_TOTAL_INDENT_CHARS);

    let decoded_rows: Vec<&str> = decoded_multi.split('\n').collect();
    assert_eq!(decoded_rows.len(), total_bomb_lines);
    let expected_expanded_row = format!("{}row", " ".repeat(MAX_INDENT_BRACKET_CHARS));
    for (idx, row) in decoded_rows.iter().enumerate() {
        if idx < max_full_chunks {
            assert_eq!(*row, expected_expanded_row);
        } else {
            assert_eq!(*row, chunk_row);
        }
    }
}

#[test]
fn inline_read_imaging_keeps_over_budget_indentation_as_crisp_text() {
    let read_body = format!(
        "[src/oversized.rs#BEEF]\n1:{}let value = 1;",
        " ".repeat(MAX_TOTAL_INDENT_CHARS + 1)
    );
    let messages = vec![
        make_user_message(1, "inspect oversized indentation"),
        make_tool_result_message(
            2,
            702,
            "read",
            ToolOutput {
                content_blocks: vec![ContentBlock::Text {
                    text: read_body.clone(),
                }],
                details_json: json!({ "rowPrefixes": true }),
                is_error: false,
                artifacts: Vec::new(),
            },
        ),
    ];
    let cfg = InlineImagingConfig {
        image_read_results: true,
        min_tool_result_tokens: 1,
        frame_token_estimate: 1,
        ..InlineImagingConfig::default()
    };
    let transform = InlineImageTransform::new(
        cfg,
        BitmapFont::builtin(),
        SnapRedactor::default_strict().unwrap(),
    )
    .unwrap();

    let out = transform.transform(&[], &messages).unwrap();
    assert!(!out.changed);
    assert_eq!(out.messages, messages);
    assert_eq!(out.rendered_frames.len(), 0);
    assert_eq!(out.swapped_tool_results.len(), 0);
}
