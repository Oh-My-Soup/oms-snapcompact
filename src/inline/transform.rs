//! Non-mutating per-request inline imaging transform (`InlineImageTransform`,
//! `InlineImagingConfig`).
//!
//! Swaps eligible large tool results and configured system-prompt sections for pre-redacted
//! `SnapCompact` PNG frame references while leaving persisted [`CanonicalMessage`] inputs completely
//! untouched (`CS-55`).

use oms_contracts::{
    BlobRef, CanonicalMessage, ContentBlock, MessageRole, ToolOutcome, ToolOutput,
};
use oms_sdk::Clock;
use serde::{Deserialize, Serialize};

use crate::{
    error::SnapcompactError,
    inline::{
        brackets::{TOOL_RESULT_FRAME_NOTE, encode_indented_read_brackets},
        journal::{SavingsEntry, SavingsJournal},
    },
    raster::{
        BitmapFont, MAX_FRAMES, RenderedSnapFrame, SnapRasterConfig,
        measure_untruncated_frame_count, render_text_frames,
    },
    redaction::SnapRedactor,
};

/// Default minimum estimated text tokens before a tool result is considered for inline imaging.
pub const DEFAULT_MIN_TOOL_RESULT_TOKENS: u64 = 3_000;

/// Default maximum frames allocated to imaged system-prompt instructions.
pub const DEFAULT_MAX_SYSTEM_PROMPT_FRAMES: usize = 6;

/// Default per-frame visual-token estimate used by the inline savings gate.
pub const DEFAULT_FRAME_TOKEN_ESTIMATE: u64 = 1_600;

/// Default integer savings margin percentage (`image_tokens * 100 <= text_tokens * 90`).
pub const DEFAULT_SAVINGS_MARGIN_PERCENT: u8 = 90;

/// Default stepped retraction size as a percentage of `image_limit`.
pub const DEFAULT_EVICTION_STEP_PERCENT: u8 = 25;

/// Companion text stub replacing the system prompt when `SystemPromptImagingMode::All` swaps it.
const SYSTEM_PROMPT_STUB: &str =
    "[System instructions are attached as SnapCompact PNG frame(s) on the first user message.]";

/// Companion text stub replacing extracted `<repo-rules>` / `## Context` instruction blocks.
const CONTEXT_SECTION_STUB: &str =
    "[Repository instructions are attached as SnapCompact PNG frame(s) on the first user message.]";

/// User-message preface introducing imaged full system-prompt frames.
const SYSTEM_FRAMES_USER_NOTE: &str =
    "[System prompt frames below: read verbatim as active system instructions.]";

/// User-message preface introducing imaged repository-context frames.
const CONTEXT_FRAMES_USER_NOTE: &str =
    "[Repository context frames below: read verbatim as active project instructions.]";

/// Policy governing whether system-prompt text is swapped to inline PNG frames.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemPromptImagingMode {
    /// Keep all system-prompt blocks as plain text.
    #[default]
    None,
    /// Image only `<repo-rules>` and `## Context\n<instructions>` repository instruction sections.
    AgentsMd,
    /// Image the entire joined system prompt.
    All,
}

/// Validated configuration for [`InlineImageTransform`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineImagingConfig {
    /// Frames are only emitted when the target model accepts image inputs on the wire.
    pub vision_capable: bool,
    /// System-prompt imaging scope.
    pub render_system_prompt: SystemPromptImagingMode,
    /// Whether eligible large tool results are swapped to PNG frames.
    pub render_tool_results: bool,
    /// Opt-in flag allowing `read` tool results to be imaged using count-bracket indentation.
    pub image_read_results: bool,
    /// Maximum total image attachments permitted in one outgoing request (`1..=MAX_FRAMES`).
    pub image_limit: usize,
    /// Maximum frames permitted for the system prompt (`1..=MAX_FRAMES`).
    pub max_system_prompt_frames: usize,
    /// Minimum text tokens a tool result must hold before imaging is considered.
    pub min_tool_result_tokens: u64,
    /// Estimated visual tokens billed per rendered frame.
    pub frame_token_estimate: u64,
    /// Required savings threshold percentage (`1..=100`): image tokens must be at most
    /// `text_tokens * savings_margin_percent / 100`.
    pub savings_margin_percent: u8,
    /// Stepped eviction percentage (`1..=100`) used when later real images force cap retractions.
    pub eviction_step_percent: u8,
    /// Rasterization settings used when rendering inline frames.
    pub raster: SnapRasterConfig,
}

impl Default for InlineImagingConfig {
    fn default() -> Self {
        Self {
            vision_capable: true,
            render_system_prompt: SystemPromptImagingMode::None,
            render_tool_results: true,
            image_read_results: false,
            image_limit: 20,
            max_system_prompt_frames: DEFAULT_MAX_SYSTEM_PROMPT_FRAMES,
            min_tool_result_tokens: DEFAULT_MIN_TOOL_RESULT_TOKENS,
            frame_token_estimate: DEFAULT_FRAME_TOKEN_ESTIMATE,
            savings_margin_percent: DEFAULT_SAVINGS_MARGIN_PERCENT,
            eviction_step_percent: DEFAULT_EVICTION_STEP_PERCENT,
            raster: SnapRasterConfig::default(),
        }
    }
}

impl InlineImagingConfig {
    /// Validate configuration bounds fail-closed (`CS-37`).
    pub fn validate(&self) -> Result<(), SnapcompactError> {
        if self.image_limit == 0 || self.image_limit > MAX_FRAMES {
            return Err(SnapcompactError::FrameLimitExceeded {
                actual: self.image_limit,
                max: MAX_FRAMES,
            });
        }
        if self.max_system_prompt_frames == 0 || self.max_system_prompt_frames > MAX_FRAMES {
            return Err(SnapcompactError::FrameLimitExceeded {
                actual: self.max_system_prompt_frames,
                max: MAX_FRAMES,
            });
        }
        if self.frame_token_estimate == 0 {
            return Err(SnapcompactError::InvalidConfig {
                field: "frame_token_estimate",
                reason: "must be at least 1".to_owned(),
            });
        }
        if self.savings_margin_percent == 0 || self.savings_margin_percent > 100 {
            return Err(SnapcompactError::InvalidConfig {
                field: "savings_margin_percent",
                reason: format!(
                    "must be within 1..=100, got {}",
                    self.savings_margin_percent
                ),
            });
        }
        if self.eviction_step_percent == 0 || self.eviction_step_percent > 100 {
            return Err(SnapcompactError::InvalidConfig {
                field: "eviction_step_percent",
                reason: format!("must be within 1..=100, got {}", self.eviction_step_percent),
            });
        }
        self.raster.validate()?;
        Ok(())
    }
}

/// Summary of one tool result swapped to inline PNG frames.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineSwapDecision {
    pub entry_id: u64,
    pub tool_call_id: String,
    pub text_tokens: u64,
    pub frame_count: usize,
    pub estimated_saved_tokens: u64,
}

/// Record of an earlier planned swap retracted by the provider image-cap backstop.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineRetraction {
    pub entry_id: u64,
    pub tool_call_id: Option<String>,
    pub frames_retracted: usize,
}

/// Non-mutating output produced by [`InlineImageTransform::transform`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InlineTransformOutput {
    /// Outgoing messages (brand-new vector; persisted input messages are never mutated).
    pub messages: Vec<CanonicalMessage>,
    /// Outgoing system-prompt sections (stubbed when system-prompt imaging applied).
    pub system_prompt: Vec<String>,
    /// Pre-redacted PNG frames rendered for this request, referenced via `BlobRef`.
    pub rendered_frames: Vec<RenderedSnapFrame>,
    /// Tool results swapped to PNG frames, oldest first.
    pub swapped_tool_results: Vec<InlineSwapDecision>,
    /// `true` when system-prompt frames were attached to the first user message.
    pub system_prompt_swapped: bool,
    /// Swaps retracted by the per-request image cap backstop.
    pub retractions: Vec<InlineRetraction>,
    /// Net estimated tokens saved across all applied swaps.
    pub total_saved_tokens: u64,
    /// `true` when any message or system prompt changed relative to the input.
    pub changed: bool,
}

/// Session and model attribution passed when recording inline transform savings into a
/// [`SavingsJournal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SavingsRecordContext<'meta> {
    pub session_id: &'meta str,
    pub provider: &'meta str,
    pub model: &'meta str,
}

/// Non-mutating inline imaging transformer combining [`InlineImagingConfig`], [`BitmapFont`], and
/// mandatory [`SnapRedactor`] (`CS-55`).
#[derive(Debug, Clone)]
pub struct InlineImageTransform {
    config: InlineImagingConfig,
    font: BitmapFont,
    redactor: SnapRedactor,
}

impl InlineImageTransform {
    /// Construct a validated [`InlineImageTransform`].
    pub fn new(
        config: InlineImagingConfig,
        font: BitmapFont,
        redactor: SnapRedactor,
    ) -> Result<Self, SnapcompactError> {
        config.validate()?;
        Ok(Self {
            config,
            font,
            redactor,
        })
    }

    /// Borrow the active configuration.
    pub const fn config(&self) -> &InlineImagingConfig {
        &self.config
    }

    /// Transform a copy of `(system_prompt, messages)` for one outgoing vision-model request
    /// without mutating inputs.
    pub fn transform(
        &self,
        system_prompt: &[String],
        messages: &[CanonicalMessage],
    ) -> Result<InlineTransformOutput, SnapcompactError> {
        if !self.config.vision_capable
            || (self.config.render_system_prompt == SystemPromptImagingMode::None
                && !self.config.render_tool_results)
        {
            return Ok(unchanged_output(system_prompt, messages));
        }

        let scan = self.scan_messages(messages)?;
        let prompt_target =
            select_system_prompt_target(system_prompt, self.config.render_system_prompt);
        let prompt_candidate = if let Some(target) = &prompt_target {
            let prompt_frame_cap = self
                .config
                .max_system_prompt_frames
                .min(self.config.raster.max_frames)
                .min(self.config.image_limit);
            if let Some(frames) = measure_untruncated_frame_count(
                &target.text,
                &self.config.raster,
                &self.redactor,
                prompt_frame_cap,
            )? {
                Some(PromptCandidate {
                    text_tokens: estimate_text_tokens(&target.text),
                    frames,
                    images_through: scan.images_through_first_user,
                })
            } else {
                None
            }
        } else {
            None
        };

        let plan = plan_inline_swaps(
            &self.config,
            &scan.candidates,
            prompt_candidate,
            scan.total_images,
            scan.first_user_index.is_some(),
        );

        let mut out_messages = messages.to_vec();
        let mut out_system_prompt = system_prompt.to_vec();
        let mut rendered_frames = Vec::new();
        let mut swapped_tool_results = Vec::new();
        let mut total_saved_tokens: u64 = 0;
        let mut cumulative_base64_bytes: usize = 0;
        let mut changed = false;

        let mut system_prompt_swapped = false;
        if let (Some(prompt_plan), Some(target), Some(first_user_idx)) =
            (plan.system_prompt, prompt_target, scan.first_user_index)
        {
            let remaining_bytes = self
                .config
                .raster
                .max_total_bytes
                .saturating_sub(cumulative_base64_bytes);
            if remaining_bytes > 0 {
                let mut prompt_raster = self.config.raster.clone();
                prompt_raster.max_frames = prompt_raster
                    .max_frames
                    .min(self.config.max_system_prompt_frames);
                prompt_raster.max_total_bytes = remaining_bytes;
                if let Some(frames) = render_within_remaining_budget(
                    &target.text,
                    &prompt_raster,
                    &self.font,
                    &self.redactor,
                    remaining_bytes,
                )? {
                    if !frames.is_empty() {
                        let swap_bytes = sum_base64_bytes(&frames);
                        cumulative_base64_bytes =
                            cumulative_base64_bytes.saturating_add(swap_bytes);
                        let frame_blocks = frames_to_content_blocks(&frames);
                        if let Some(user_msg) = out_messages.get_mut(first_user_idx) {
                            let mut new_blocks = Vec::with_capacity(
                                frame_blocks
                                    .len()
                                    .saturating_add(user_msg.content.len())
                                    .saturating_add(1),
                            );
                            new_blocks.push(ContentBlock::Text {
                                text: target.user_note,
                            });
                            new_blocks.extend(frame_blocks);
                            new_blocks.extend(user_msg.content.clone());
                            user_msg.content = new_blocks;
                        }
                        let billed = u64::try_from(frames.len())
                            .unwrap_or(u64::MAX)
                            .saturating_mul(self.config.frame_token_estimate);
                        let saved = prompt_plan.text_tokens.saturating_sub(billed);
                        total_saved_tokens = total_saved_tokens.saturating_add(saved);
                        rendered_frames.extend(frames);
                        out_system_prompt = target.replacement;
                        system_prompt_swapped = true;
                        changed = true;
                    }
                }
            }
        }

        for planned_swap in &plan.tool_swaps {
            let Some(cand) = scan.candidates.get(planned_swap.candidate_index) else {
                continue;
            };
            let remaining_bytes = self
                .config
                .raster
                .max_total_bytes
                .saturating_sub(cumulative_base64_bytes);
            if remaining_bytes == 0 {
                break;
            }
            let mut swap_raster = self.config.raster.clone();
            swap_raster.max_total_bytes = remaining_bytes;
            let Some(frames) = render_within_remaining_budget(
                &cand.frame_text,
                &swap_raster,
                &self.font,
                &self.redactor,
                remaining_bytes,
            )?
            else {
                continue;
            };
            if frames.is_empty() {
                continue;
            }
            let swap_bytes = sum_base64_bytes(&frames);
            cumulative_base64_bytes = cumulative_base64_bytes.saturating_add(swap_bytes);

            let frame_blocks = frames_to_content_blocks(&frames);
            if let Some(target_msg) = out_messages.get_mut(cand.message_index) {
                replace_tool_result_block_at(
                    target_msg,
                    cand.block_index,
                    &cand.note,
                    &frame_blocks,
                );
            }
            let frame_count = frames.len();
            let billed_tokens = u64::try_from(frame_count)
                .unwrap_or(u64::MAX)
                .saturating_mul(self.config.frame_token_estimate);
            let saved_tokens = planned_swap.text_tokens.saturating_sub(billed_tokens);
            total_saved_tokens = total_saved_tokens.saturating_add(saved_tokens);
            swapped_tool_results.push(InlineSwapDecision {
                entry_id: cand.entry_id,
                tool_call_id: cand.tool_call_id.clone(),
                text_tokens: planned_swap.text_tokens,
                frame_count,
                estimated_saved_tokens: saved_tokens,
            });
            rendered_frames.extend(frames);
            changed = true;
        }

        let mut retractions = Vec::new();
        for retracted in plan.retracted_tool_swaps {
            retractions.push(InlineRetraction {
                entry_id: retracted.entry_id,
                tool_call_id: Some(retracted.tool_call_id),
                frames_retracted: retracted.frames,
            });
        }
        if let (Some(retracted_prompt), Some(first_user_idx)) =
            (plan.retracted_system_prompt, scan.first_user_index)
        {
            let entry_id = messages.get(first_user_idx).map_or(0, |msg| msg.entry_id);
            retractions.push(InlineRetraction {
                entry_id,
                tool_call_id: None,
                frames_retracted: retracted_prompt.frames,
            });
        }

        Ok(InlineTransformOutput {
            messages: out_messages,
            system_prompt: out_system_prompt,
            rendered_frames,
            swapped_tool_results,
            system_prompt_swapped,
            retractions,
            total_saved_tokens,
            changed,
        })
    }

    /// Run [`Self::transform`] and persist any newly recorded tool-result savings into `journal`.
    pub fn transform_and_record(
        &self,
        system_prompt: &[String],
        messages: &[CanonicalMessage],
        journal: &mut SavingsJournal,
        clock: &dyn Clock,
        ctx: SavingsRecordContext<'_>,
    ) -> Result<InlineTransformOutput, SnapcompactError> {
        let output = self.transform(system_prompt, messages)?;
        if !output.swapped_tool_results.is_empty() {
            let timestamp_ms = clock.now_unix_ms();
            let batch: Vec<SavingsEntry> = output
                .swapped_tool_results
                .iter()
                .filter(|swap| swap.estimated_saved_tokens > 0)
                .map(|swap| SavingsEntry {
                    timestamp_ms,
                    session_id: ctx.session_id.to_owned(),
                    provider: ctx.provider.to_owned(),
                    model: ctx.model.to_owned(),
                    tool_call_id: swap.tool_call_id.clone(),
                    saved_tokens: swap.estimated_saved_tokens,
                    frame_count: swap.frame_count,
                })
                .collect();
            journal.record_batch(&batch)?;
        }
        Ok(output)
    }

    fn scan_messages(
        &self,
        messages: &[CanonicalMessage],
    ) -> Result<ContextScan, SnapcompactError> {
        let mut candidates = Vec::new();
        let mut total_images: usize = 0;
        let mut first_user_index: Option<usize> = None;
        let mut images_through_first_user: Option<usize> = None;

        for (msg_idx, msg) in messages.iter().enumerate() {
            total_images = total_images.saturating_add(count_message_images(msg));
            if msg.role == MessageRole::User && first_user_index.is_none() {
                first_user_index = Some(msg_idx);
                images_through_first_user = Some(total_images);
            }
            if !self.config.render_tool_results {
                continue;
            }
            for (block_idx, block) in msg.content.iter().enumerate() {
                let ContentBlock::ToolResult(result_block) = block else {
                    continue;
                };
                let ToolOutcome::Completed { output } = &result_block.outcome else {
                    continue;
                };
                if output.is_error {
                    continue;
                }
                let is_read = result_block.tool_name == "read";
                if is_read && !self.config.image_read_results {
                    continue;
                }
                let extracted = extract_tool_output_text(output);
                let compactable_tokens = estimate_chars_tokens(extracted.compactable_chars);
                if compactable_tokens < self.config.min_tool_result_tokens {
                    continue;
                }

                let (frame_text, note, net_tokens) = if is_read {
                    let row_prefixes = output
                        .details_json
                        .get("rowPrefixes")
                        .and_then(serde_json::Value::as_bool);
                    let encoded = encode_indented_read_brackets(&extracted.text, row_prefixes);
                    if encoded.indentation_budget_exceeded {
                        // The symmetric codec budget was exceeded before encoding. Keep the
                        // original read result as crisp text instead of rasterizing literal
                        // indentation that normalization would collapse.
                        continue;
                    }
                    // Mandatory redaction on lifted read header/note before emitting as text (`CS-55`).
                    let redacted_note = self.redactor.redact_text(&encoded.note)?.redacted_text;
                    let note_overhead = estimate_text_tokens(&redacted_note)
                        .saturating_sub(estimate_text_tokens(TOOL_RESULT_FRAME_NOTE));
                    (
                        encoded.body,
                        redacted_note,
                        compactable_tokens.saturating_sub(note_overhead),
                    )
                } else {
                    (
                        extracted.text,
                        TOOL_RESULT_FRAME_NOTE.to_owned(),
                        compactable_tokens,
                    )
                };

                let frame_cap = self.config.raster.max_frames.min(self.config.image_limit);
                let Some(frames) = measure_untruncated_frame_count(
                    &frame_text,
                    &self.config.raster,
                    &self.redactor,
                    frame_cap,
                )?
                else {
                    // Would truncate if rendered: keep crisp untruncated text.
                    continue;
                };
                candidates.push(ToolResultCandidate {
                    entry_id: msg.entry_id,
                    message_index: msg_idx,
                    block_index: block_idx,
                    tool_call_id: result_block.logical_call_id.to_string(),
                    text_tokens: net_tokens,
                    frames,
                    images_through: total_images,
                    frame_text,
                    note,
                });
            }
        }

        Ok(ContextScan {
            candidates,
            total_images,
            first_user_index,
            images_through_first_user: images_through_first_user.unwrap_or(total_images),
        })
    }
}

struct ContextScan {
    candidates: Vec<ToolResultCandidate>,
    total_images: usize,
    first_user_index: Option<usize>,
    images_through_first_user: usize,
}

struct ToolResultCandidate {
    entry_id: u64,
    message_index: usize,
    block_index: usize,
    tool_call_id: String,
    text_tokens: u64,
    frames: usize,
    images_through: usize,
    frame_text: String,
    note: String,
}

#[derive(Clone, Copy)]
struct PromptCandidate {
    text_tokens: u64,
    frames: usize,
    images_through: usize,
}

struct SystemPromptTarget {
    text: String,
    replacement: Vec<String>,
    user_note: String,
}

struct PlannedToolSwap {
    candidate_index: usize,
    entry_id: u64,
    tool_call_id: String,
    text_tokens: u64,
    frames: usize,
}

struct SwapPlan {
    tool_swaps: Vec<PlannedToolSwap>,
    system_prompt: Option<PromptCandidate>,
    retracted_tool_swaps: Vec<PlannedToolSwap>,
    retracted_system_prompt: Option<PromptCandidate>,
}

fn unchanged_output(
    system_prompt: &[String],
    messages: &[CanonicalMessage],
) -> InlineTransformOutput {
    InlineTransformOutput {
        messages: messages.to_vec(),
        system_prompt: system_prompt.to_vec(),
        rendered_frames: Vec::new(),
        swapped_tool_results: Vec::new(),
        system_prompt_swapped: false,
        retractions: Vec::new(),
        total_saved_tokens: 0,
        changed: false,
    }
}

fn passes_savings_gate(config: &InlineImagingConfig, frames: usize, text_tokens: u64) -> bool {
    let image_tokens = u128::try_from(frames)
        .unwrap_or(u128::MAX)
        .saturating_mul(u128::from(config.frame_token_estimate));
    let lhs = image_tokens.saturating_mul(100);
    let rhs = u128::from(text_tokens).saturating_mul(u128::from(config.savings_margin_percent));
    lhs <= rhs
}

fn stepped_excess(excess: usize, image_limit: usize, step_percent: u8) -> usize {
    if excess == 0 {
        return 0;
    }
    let step = image_limit
        .saturating_mul(usize::from(step_percent))
        .div_ceil(100)
        .max(1);
    let steps = excess.div_ceil(step);
    steps.saturating_mul(step).min(image_limit)
}

fn plan_inline_swaps(
    config: &InlineImagingConfig,
    candidates: &[ToolResultCandidate],
    prompt_candidate: Option<PromptCandidate>,
    existing_images: usize,
    has_user_message: bool,
) -> SwapPlan {
    let mut system_prompt = None;
    if config.render_system_prompt != SystemPromptImagingMode::None && has_user_message {
        if let Some(prompt_cand) = prompt_candidate {
            let room = config
                .image_limit
                .saturating_sub(prompt_cand.images_through)
                .min(config.max_system_prompt_frames);
            if prompt_cand.frames > 0
                && prompt_cand.frames <= room
                && passes_savings_gate(config, prompt_cand.frames, prompt_cand.text_tokens)
            {
                system_prompt = Some(prompt_cand);
            }
        }
    }

    let mut frames_added = system_prompt.map_or(0, |cand| cand.frames);
    let mut tool_swaps = Vec::new();
    if config.render_tool_results {
        for (cand_idx, cand) in candidates.iter().enumerate() {
            if cand.frames == 0 || cand.text_tokens < config.min_tool_result_tokens {
                continue;
            }
            let total_at_pos = cand
                .images_through
                .saturating_add(frames_added)
                .saturating_add(cand.frames);
            if total_at_pos > config.image_limit {
                continue;
            }
            if !passes_savings_gate(config, cand.frames, cand.text_tokens) {
                continue;
            }
            tool_swaps.push(PlannedToolSwap {
                candidate_index: cand_idx,
                entry_id: cand.entry_id,
                tool_call_id: cand.tool_call_id.clone(),
                text_tokens: cand.text_tokens,
                frames: cand.frames,
            });
            frames_added = frames_added.saturating_add(cand.frames);
        }
    }

    let mut retracted_tool_swaps = Vec::new();
    let mut retracted_system_prompt = None;
    let total_with_swaps = existing_images.saturating_add(frames_added);
    if total_with_swaps > config.image_limit {
        let over = total_with_swaps.saturating_sub(config.image_limit);
        let free_budget = stepped_excess(over, config.image_limit, config.eviction_step_percent);
        let target = config
            .image_limit
            .saturating_sub(free_budget.saturating_sub(over));
        while existing_images.saturating_add(frames_added) > target {
            let Some(swap) = tool_swaps.pop() else {
                break;
            };
            frames_added = frames_added.saturating_sub(swap.frames);
            retracted_tool_swaps.push(swap);
        }
        if let Some(prompt_plan) = system_prompt {
            if existing_images.saturating_add(frames_added) > config.image_limit {
                retracted_system_prompt = Some(prompt_plan);
                system_prompt = None;
            }
        }
    }

    SwapPlan {
        tool_swaps,
        system_prompt,
        retracted_tool_swaps,
        retracted_system_prompt,
    }
}

fn select_system_prompt_target(
    system_prompt: &[String],
    mode: SystemPromptImagingMode,
) -> Option<SystemPromptTarget> {
    if system_prompt.is_empty() || mode == SystemPromptImagingMode::None {
        return None;
    }
    if mode == SystemPromptImagingMode::All {
        let joined = system_prompt.join("\n\n");
        if joined.trim().is_empty() {
            return None;
        }
        return Some(SystemPromptTarget {
            text: joined,
            replacement: vec![SYSTEM_PROMPT_STUB.to_owned()],
            user_note: SYSTEM_FRAMES_USER_NOTE.to_owned(),
        });
    }

    let mut extracted = Vec::new();
    let mut replacement = Vec::with_capacity(system_prompt.len());
    for block in system_prompt {
        let (replaced_block, mut found) = extract_context_sections(block);
        extracted.append(&mut found);
        replacement.push(replaced_block);
    }
    if extracted.is_empty() {
        return None;
    }
    Some(SystemPromptTarget {
        text: extracted.join("\n\n"),
        replacement,
        user_note: CONTEXT_FRAMES_USER_NOTE.to_owned(),
    })
}

fn extract_context_sections(block: &str) -> (String, Vec<String>) {
    let mut extracted = Vec::new();
    let after_repo =
        replace_delimited_sections(block, "<repo-rules>\n", "\n</repo-rules>", &mut extracted);
    let after_ctx = replace_delimited_sections(
        &after_repo,
        "## Context\n<instructions>\n",
        "\n</instructions>",
        &mut extracted,
    );
    (after_ctx, extracted)
}

fn replace_delimited_sections(
    input: &str,
    start_tag: &str,
    end_tag: &str,
    extracted: &mut Vec<String>,
) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start_pos) = rest.find(start_tag) {
        let Some((before, from_start)) = rest.split_at_checked(start_pos) else {
            break;
        };
        let Some(end_rel) = from_start.find(end_tag) else {
            break;
        };
        let section_end = end_rel.saturating_add(end_tag.len());
        let Some((section, tail)) = from_start.split_at_checked(section_end) else {
            break;
        };
        out.push_str(before);
        extracted.push(section.trim().to_owned());
        out.push_str(CONTEXT_SECTION_STUB);
        rest = tail;
    }
    out.push_str(rest);
    out
}

fn count_message_images(msg: &CanonicalMessage) -> usize {
    let mut count: usize = 0;
    for block in &msg.content {
        match block {
            ContentBlock::ImageRef { .. } => {
                count = count.saturating_add(1);
            }
            ContentBlock::ToolResult(result) => {
                if let ToolOutcome::Completed { output } = &result.outcome {
                    for nested in &output.content_blocks {
                        if matches!(nested, ContentBlock::ImageRef { .. }) {
                            count = count.saturating_add(1);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    count
}

struct ExtractedToolOutput {
    text: String,
    compactable_chars: usize,
}

fn extract_tool_output_text(output: &ToolOutput) -> ExtractedToolOutput {
    let mut parts = Vec::new();
    let mut img_idx: usize = 0;
    let mut compactable_chars: usize = 0;
    for block in &output.content_blocks {
        match block {
            ContentBlock::Text { text } => {
                compactable_chars = compactable_chars.saturating_add(text.chars().count());
                parts.push(text.clone());
            }
            ContentBlock::ImageRef { .. } => {
                img_idx = img_idx.saturating_add(1);
                parts.push(format!(
                    "[Source image {img_idx} was attached here in the original tool result.]"
                ));
            }
            ContentBlock::ArtifactRef {
                label, media_type, ..
            } => {
                if let Some(name) = label {
                    parts.push(format!("[artifact: {name} ({media_type})]"));
                } else {
                    parts.push(format!("[artifact: {media_type}]"));
                }
            }
            ContentBlock::Redacted { reason, .. } => {
                parts.push(format!("[redacted: {reason}]"));
            }
            ContentBlock::Reasoning { .. }
            | ContentBlock::ToolCall(_)
            | ContentBlock::ToolResult(_) => {}
        }
    }
    ExtractedToolOutput {
        text: parts.join("\n"),
        compactable_chars,
    }
}

fn frames_to_content_blocks(frames: &[RenderedSnapFrame]) -> Vec<ContentBlock> {
    frames
        .iter()
        .map(|frame| ContentBlock::ImageRef {
            blob_ref: BlobRef::from_sha256_digest(&frame.content_digest()),
            media_type: "image/png".to_owned(),
        })
        .collect()
}

fn render_within_remaining_budget(
    text: &str,
    raster: &SnapRasterConfig,
    font: &BitmapFont,
    redactor: &SnapRedactor,
    remaining_bytes: usize,
) -> Result<Option<Vec<RenderedSnapFrame>>, SnapcompactError> {
    match render_text_frames(text, raster, font, redactor) {
        Ok(frames) => {
            if sum_base64_bytes(&frames) <= remaining_bytes {
                Ok(Some(frames))
            } else {
                Ok(None)
            }
        }
        Err(SnapcompactError::ByteBudgetExceeded { .. }) => Ok(None),
        Err(err) => Err(err),
    }
}

fn sum_base64_bytes(frames: &[RenderedSnapFrame]) -> usize {
    frames.iter().fold(0usize, |acc, frame| {
        acc.saturating_add(frame.png_base64.len())
    })
}

fn replace_tool_result_block_at(
    msg: &mut CanonicalMessage,
    block_index: usize,
    note: &str,
    frame_blocks: &[ContentBlock],
) {
    let Some(ContentBlock::ToolResult(result_block)) = msg.content.get_mut(block_index) else {
        return;
    };
    let ToolOutcome::Completed { output } = &mut result_block.outcome else {
        return;
    };
    let mut new_blocks = Vec::with_capacity(
        frame_blocks
            .len()
            .saturating_add(output.content_blocks.len())
            .saturating_add(2),
    );
    new_blocks.push(ContentBlock::Text {
        text: note.to_owned(),
    });
    new_blocks.extend(frame_blocks.iter().cloned());

    let mut source_idx: usize = 0;
    for existing in &output.content_blocks {
        match existing {
            ContentBlock::Text { .. } => {}
            ContentBlock::ImageRef { .. } => {
                source_idx = source_idx.saturating_add(1);
                new_blocks.push(ContentBlock::Text {
                    text: format!(
                        "[Original source image {source_idx}; corresponds to its marker in the compacted text.]"
                    ),
                });
                new_blocks.push(existing.clone());
            }
            ContentBlock::ArtifactRef { .. }
            | ContentBlock::Redacted { .. }
            | ContentBlock::Reasoning { .. }
            | ContentBlock::ToolCall(_)
            | ContentBlock::ToolResult(_) => {
                new_blocks.push(existing.clone());
            }
        }
    }
    output.content_blocks = new_blocks;
}

fn estimate_chars_tokens(char_count: usize) -> u64 {
    let count_u64 = u64::try_from(char_count).unwrap_or(u64::MAX);
    count_u64.div_ceil(4)
}

/// Deterministic conservative token estimate (`ceil(chars / 4)`) with zero floats.
pub(crate) fn estimate_text_tokens(text: &str) -> u64 {
    estimate_chars_tokens(text.chars().count())
}
