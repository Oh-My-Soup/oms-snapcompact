//! Pure-Rust `SnapCompact` PNG glyph rasterizer with mandatory **redact-before-rasterize**
//! (`CS-55`) and pre-allocation pixel/frame/byte ceilings (`CS-36`, `CS-37`).

mod encode;
mod font;
mod layout;
mod normalize;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use oms_contracts::ContentDigest;
use serde::{Deserialize, Serialize};

pub use self::{
    encode::{DecodedPng, decode_png_rgb},
    font::{BitmapFont, GlyphBitmap, MAX_CUSTOM_GLYPHS, MAX_FONT_GLYPH_DIM},
    layout::{
        DEFAULT_BYTE_BUDGET, DOC_GUTTER, GridGeometry, MAX_CELLS_PER_FRAME, MAX_FRAME_DIM,
        MAX_FRAME_PIXELS, MAX_FRAMES, MAX_LINE_REPEAT, MIN_FRAME_HEIGHT,
    },
    normalize::{
        DIM_OFF, DIM_ON, NEWLINE_GLYPH, dim_stopwords, is_wide_code_point, normalize_for_raster,
        strip_ansi_escapes, strip_dim_markers,
    },
};
use self::{
    encode::{encode_indexed_png, render_indexed_pixels},
    layout::Layout,
    normalize::{DocWrapMode, paginate_doc_pages, paginate_grid_cells},
};
use crate::{error::SnapcompactError, redaction::SnapRedactor};

/// Ink coloring mode for rendered `SnapCompact` frames.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InkVariant {
    /// Six dark sentence hues cycling after sentence terminators.
    Sentence,
    /// High-contrast solid black ink on white background.
    #[default]
    BlackAndWhite,
}

/// Named provider-aware frame geometry presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapShapePreset {
    /// Legible extra-tracking black-and-white grid (`11x16` @ `1568px`).
    Anthropic11x16Bw,
    /// Legible extra-leading black-and-white grid (`8x22` @ `1568px`).
    OpenAiGoogle8x22Bw,
    /// Full-width CJK grid (`16x22` @ `1568px`, `wide_cells = false`).
    Cjk16Bw,
    /// Denser middle-tier grid (`8x16` @ `1568px`).
    Dense8x16Bw,
    /// Two-column black-and-white newspaper document layout (`8x16` @ `1568px`).
    Doc8x16Bw,
    /// Two-column sentence-colored newspaper document layout (`8x16` @ `1568px`).
    Doc8x16Sent,
}

/// Validated configuration for rendering `SnapCompact` PNG frames.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapRasterConfig {
    /// Frame edge width in pixels (`MIN_FRAME_HEIGHT..=MAX_FRAME_DIM`).
    pub frame_size: u32,
    /// Cell advance width in pixels.
    pub cell_width: u32,
    /// Cell pitch height in pixels.
    pub cell_height: u32,
    /// Use two cells for East Asian wide glyphs.
    pub wide_cells: bool,
    /// Ink coloring mode (`Sentence` or `BlackAndWhite`).
    pub variant: InkVariant,
    /// Vertical line copies (`1..=MAX_LINE_REPEAT`; copies > 1 sit on pale highlight bands).
    pub line_repeat: u32,
    /// `1` for row-major grid, `2` for two side-by-side document columns.
    pub columns: u32,
    /// Whether to wrap English stopwords in dim gray ink markers.
    pub stopword_dim: bool,
    /// Whether to run [`normalize_for_raster`] prior to layout.
    pub normalize_input: bool,
    /// Hard cap on frames rendered by multi-frame helpers (`1..=MAX_FRAMES`).
    pub max_frames: usize,
    /// Hard cap on one encoded PNG frame in bytes (`1..=DEFAULT_BYTE_BUDGET`).
    pub max_frame_bytes: usize,
    /// Hard cap across all frames in one batch in bytes (`1..=DEFAULT_BYTE_BUDGET`).
    pub max_total_bytes: usize,
}

impl Default for SnapRasterConfig {
    fn default() -> Self {
        Self::for_preset(SnapShapePreset::Anthropic11x16Bw)
    }
}

impl SnapRasterConfig {
    /// Construct a [`SnapRasterConfig`] matching a standard [`SnapShapePreset`].
    pub const fn for_preset(preset: SnapShapePreset) -> Self {
        let (cell_width, cell_height, wide_cells, variant, columns) = match preset {
            SnapShapePreset::Anthropic11x16Bw => (11, 16, true, InkVariant::BlackAndWhite, 1),
            SnapShapePreset::OpenAiGoogle8x22Bw => (8, 22, true, InkVariant::BlackAndWhite, 1),
            SnapShapePreset::Cjk16Bw => (16, 22, false, InkVariant::BlackAndWhite, 1),
            SnapShapePreset::Dense8x16Bw => (8, 16, true, InkVariant::BlackAndWhite, 1),
            SnapShapePreset::Doc8x16Bw => (8, 16, true, InkVariant::BlackAndWhite, 2),
            SnapShapePreset::Doc8x16Sent => (8, 16, true, InkVariant::Sentence, 2),
        };
        Self {
            frame_size: MAX_FRAME_DIM,
            cell_width,
            cell_height,
            wide_cells,
            variant,
            line_repeat: 1,
            columns,
            stopword_dim: false,
            normalize_input: true,
            max_frames: MAX_FRAMES,
            max_frame_bytes: DEFAULT_BYTE_BUDGET,
            max_total_bytes: DEFAULT_BYTE_BUDGET,
        }
    }

    /// Validate all dimension, frame, byte, pixel, and cell bounds strictly before allocation
    /// (`CS-36`, `CS-37`).
    pub fn validate(&self) -> Result<GridGeometry, SnapcompactError> {
        if self.max_frames == 0 {
            return Err(SnapcompactError::InvalidConfig {
                field: "max_frames",
                reason: "must be at least 1".to_owned(),
            });
        }
        if self.max_frames > MAX_FRAMES {
            return Err(SnapcompactError::FrameLimitExceeded {
                actual: self.max_frames,
                max: MAX_FRAMES,
            });
        }
        if self.max_frame_bytes == 0 {
            return Err(SnapcompactError::InvalidConfig {
                field: "max_frame_bytes",
                reason: "must be at least 1".to_owned(),
            });
        }
        if self.max_frame_bytes > DEFAULT_BYTE_BUDGET {
            return Err(SnapcompactError::ByteBudgetExceeded {
                actual: self.max_frame_bytes,
                max: DEFAULT_BYTE_BUDGET,
            });
        }
        if self.max_total_bytes == 0 {
            return Err(SnapcompactError::InvalidConfig {
                field: "max_total_bytes",
                reason: "must be at least 1".to_owned(),
            });
        }
        if self.max_total_bytes > DEFAULT_BYTE_BUDGET {
            return Err(SnapcompactError::ByteBudgetExceeded {
                actual: self.max_total_bytes,
                max: DEFAULT_BYTE_BUDGET,
            });
        }

        GridGeometry::validate(
            self.frame_size,
            self.cell_width,
            self.cell_height,
            self.line_repeat,
            self.columns,
        )
    }
}

/// One rendered `SnapCompact` PNG frame and its layout metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedSnapFrame {
    /// Zero-based index within the rendered sequence.
    pub frame_index: usize,
    /// Rendered PNG width in pixels.
    pub width: u32,
    /// Rendered PNG height in pixels (hugs used rows with [`MIN_FRAME_HEIGHT`] floor).
    pub height: u32,
    /// Logical columns per band in this frame.
    pub cols: usize,
    /// Maximum unique text rows in this frame.
    pub rows: usize,
    /// Visible character cells actually placed onto this frame.
    pub chars_rendered: usize,
    /// Raw indexed PNG bytes.
    pub png_bytes: Vec<u8>,
    /// Standard Base64 encoding of `png_bytes`.
    pub png_base64: String,
    /// `true` when [`SnapRedactor`] scrubbed one or more secrets prior to rasterization (`CS-55`).
    pub redaction_applied: bool,
}

impl RenderedSnapFrame {
    /// Compute the canonical SHA-256 [`ContentDigest`] of the encoded PNG bytes.
    pub fn content_digest(&self) -> ContentDigest {
        ContentDigest::sha256_of(&self.png_bytes)
    }
}

/// Decoupled single-frame slice descriptor accepted by [`render_plan_frames`].
///
/// Allows upstream planners to specify per-frame shapes (such as foveated HQ head / dense middle /
/// HQ tail slices) without introducing module-to-module dependencies (`CS-29`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapFramePlanSlice {
    /// Caller-assigned frame index.
    pub frame_index: usize,
    /// Slice text to be redacted and rasterized into this frame.
    pub text: String,
    /// Per-frame raster geometry and ink settings.
    pub config: SnapRasterConfig,
}

/// Render one text payload into an indexed PNG frame after running mandatory verified redaction
/// (`CS-55`) and pre-allocation dimension/pixel/byte checks (`CS-36`, `CS-37`).
pub fn render_snapcompact_png(
    text: &str,
    config: &SnapRasterConfig,
    font: &BitmapFont,
    redactor: &SnapRedactor,
) -> Result<RenderedSnapFrame, SnapcompactError> {
    let grid = config.validate()?;
    let (prepared, redaction_applied) = prepare_single_frame_text(text, grid, config, redactor)?;
    render_prepared_frame(0, &prepared, grid, config, font, redaction_applied)
}

/// Render an explicit sequence of [`SnapFramePlanSlice`]s with mandatory per-slice redaction
/// (`CS-55`), hard frame-count bounds (`<= MAX_FRAMES`), and cumulative byte budgeting
/// (`<= DEFAULT_BYTE_BUDGET`, `CS-37`).
pub fn render_plan_frames(
    plan_slices: &[SnapFramePlanSlice],
    font: &BitmapFont,
    redactor: &SnapRedactor,
    max_frames: usize,
    max_total_bytes: usize,
) -> Result<Vec<RenderedSnapFrame>, SnapcompactError> {
    if max_frames == 0 {
        return Err(SnapcompactError::InvalidConfig {
            field: "max_frames",
            reason: "must be at least 1".to_owned(),
        });
    }
    if max_frames > MAX_FRAMES {
        return Err(SnapcompactError::FrameLimitExceeded {
            actual: max_frames,
            max: MAX_FRAMES,
        });
    }
    if max_total_bytes == 0 {
        return Err(SnapcompactError::InvalidConfig {
            field: "max_total_bytes",
            reason: "must be at least 1".to_owned(),
        });
    }
    if max_total_bytes > DEFAULT_BYTE_BUDGET {
        return Err(SnapcompactError::ByteBudgetExceeded {
            actual: max_total_bytes,
            max: DEFAULT_BYTE_BUDGET,
        });
    }
    if plan_slices.len() > max_frames {
        return Err(SnapcompactError::FrameLimitExceeded {
            actual: plan_slices.len(),
            max: max_frames,
        });
    }

    let mut rendered = Vec::with_capacity(plan_slices.len());
    let mut cumulative_base64_bytes: usize = 0;

    for slice in plan_slices {
        let mut frame = render_snapcompact_png(&slice.text, &slice.config, font, redactor)?;
        frame.frame_index = slice.frame_index;
        cumulative_base64_bytes = cumulative_base64_bytes
            .checked_add(frame.png_base64.len())
            .ok_or(SnapcompactError::ArithmeticOverflow {
                context: "cumulative base64 frame bytes",
            })?;
        if cumulative_base64_bytes > max_total_bytes {
            return Err(SnapcompactError::ByteBudgetExceeded {
                actual: cumulative_base64_bytes,
                max: max_total_bytes,
            });
        }
        rendered.push(frame);
    }

    Ok(rendered)
}

/// Redact, normalize, paginate, and render arbitrary text into up to `config.max_frames` PNG
/// frames while respecting `config.max_total_bytes`.
pub fn render_text_frames(
    text: &str,
    config: &SnapRasterConfig,
    font: &BitmapFont,
    redactor: &SnapRedactor,
) -> Result<Vec<RenderedSnapFrame>, SnapcompactError> {
    let grid = config.validate()?;
    let (normalized, redaction_applied) = redact_and_normalize(text, config, redactor)?;
    if normalized.is_empty() {
        return Ok(Vec::new());
    }

    let pages = paginate_for_grid(&normalized, grid, config, config.max_frames);
    let mut frames = Vec::with_capacity(pages.len());
    let mut cumulative_base64_bytes: usize = 0;

    for (idx, page) in pages.into_iter().enumerate() {
        let prepared = if config.stopword_dim {
            dim_stopwords(&page)
        } else {
            page
        };
        let frame = render_prepared_frame(idx, &prepared, grid, config, font, redaction_applied)?;
        cumulative_base64_bytes = cumulative_base64_bytes
            .checked_add(frame.png_base64.len())
            .ok_or(SnapcompactError::ArithmeticOverflow {
                context: "cumulative text frame base64 bytes",
            })?;
        if cumulative_base64_bytes > config.max_total_bytes {
            return Err(SnapcompactError::ByteBudgetExceeded {
                actual: cumulative_base64_bytes,
                max: config.max_total_bytes,
            });
        }
        frames.push(frame);
    }

    Ok(frames)
}

/// Count how many frames `text` will occupy after mandatory redaction and normalization without
/// encoding PNG pixels, clamping at `config.max_frames`.
pub fn estimate_frame_count(
    text: &str,
    config: &SnapRasterConfig,
    redactor: &SnapRedactor,
) -> Result<usize, SnapcompactError> {
    let grid = config.validate()?;
    let (normalized, _) = redact_and_normalize(text, config, redactor)?;
    if normalized.is_empty() {
        return Ok(0);
    }
    let pages = paginate_for_grid(&normalized, grid, config, config.max_frames);
    Ok(pages.len())
}

/// Count how many frames `text` requires without truncation, returning `Ok(None)` if the text
/// would overflow `max_frames_cap` frames (preventing silent truncation in inline imaging).
pub fn measure_untruncated_frame_count(
    text: &str,
    config: &SnapRasterConfig,
    redactor: &SnapRedactor,
    max_frames_cap: usize,
) -> Result<Option<usize>, SnapcompactError> {
    let grid = config.validate()?;
    let effective_cap = max_frames_cap.min(config.max_frames);
    if effective_cap == 0 {
        return Ok(None);
    }
    let (normalized, _) = redact_and_normalize(text, config, redactor)?;
    if normalized.is_empty() {
        return Ok(Some(0));
    }
    let probe_limit = effective_cap.saturating_add(1);
    let pages = paginate_for_grid(&normalized, grid, config, probe_limit);
    if pages.len() > effective_cap {
        Ok(None)
    } else {
        Ok(Some(pages.len()))
    }
}

/// Redact before AND after normalization so secrets split or prefixed by ANSI escapes are always
/// scrubbed prior to rasterization (`CS-55`).
fn redact_and_normalize(
    text: &str,
    config: &SnapRasterConfig,
    redactor: &SnapRedactor,
) -> Result<(String, bool), SnapcompactError> {
    let first = redactor.redact_text(text)?;
    let first_redacted = first.redacted();
    if !config.normalize_input {
        return Ok((first.redacted_text, first_redacted));
    }
    let normalized = normalize_for_raster(&first.redacted_text);
    let second = redactor.redact_text(&normalized)?;
    let second_redacted = second.redacted();
    let final_text = if second_redacted {
        normalize_for_raster(&second.redacted_text)
    } else {
        second.redacted_text
    };
    Ok((final_text, first_redacted || second_redacted))
}

fn doc_wrap_mode(normalize_input: bool) -> DocWrapMode {
    if normalize_input {
        DocWrapMode::CollapsedWhitespace
    } else {
        DocWrapMode::PreserveWhitespace
    }
}

fn prepare_single_frame_text(
    text: &str,
    grid: GridGeometry,
    config: &SnapRasterConfig,
    redactor: &SnapRedactor,
) -> Result<(String, bool), SnapcompactError> {
    let (normalized, redacted) = redact_and_normalize(text, config, redactor)?;
    let mut prepared = if grid.doc_columns {
        paginate_doc_pages(
            &normalized,
            grid.doc_col_w,
            grid.rows,
            config.wide_cells,
            doc_wrap_mode(config.normalize_input),
            1,
        )
        .into_iter()
        .next()
        .unwrap_or_default()
    } else {
        normalized
    };
    if config.stopword_dim {
        prepared = dim_stopwords(&prepared);
    }
    Ok((prepared, redacted))
}

fn paginate_for_grid(
    normalized: &str,
    grid: GridGeometry,
    config: &SnapRasterConfig,
    max_frames: usize,
) -> Vec<String> {
    if grid.doc_columns {
        paginate_doc_pages(
            normalized,
            grid.doc_col_w,
            grid.rows,
            config.wide_cells,
            doc_wrap_mode(config.normalize_input),
            max_frames,
        )
    } else {
        paginate_grid_cells(
            normalized,
            grid.cols,
            grid.rows,
            config.wide_cells,
            max_frames,
        )
    }
}

fn render_prepared_frame(
    frame_index: usize,
    prepared: &str,
    grid: GridGeometry,
    config: &SnapRasterConfig,
    font: &BitmapFont,
    redaction_applied: bool,
) -> Result<RenderedSnapFrame, SnapcompactError> {
    let black_ink = matches!(config.variant, InkVariant::BlackAndWhite);
    let layout = Layout::new(prepared, grid, config.wide_cells, black_ink);
    let used_rows = layout.clone().used_rows();

    let content_height_usize = used_rows
        .checked_mul(grid.repeat)
        .and_then(|rows_rep| rows_rep.checked_mul(grid.cell_h))
        .ok_or(SnapcompactError::ArithmeticOverflow {
            context: "frame content_height",
        })?;
    let content_height =
        u32::try_from(content_height_usize).map_err(|_| SnapcompactError::ArithmeticOverflow {
            context: "content_height to u32",
        })?;
    let height = content_height.max(MIN_FRAME_HEIGHT).min(grid.frame_width);

    let (pixels, chars_rendered) =
        render_indexed_pixels(layout, grid.frame_width, height, content_height, font)?;
    let png_bytes = encode_indexed_png(pixels, grid.frame_width, height, config.max_frame_bytes)?;
    let png_base64 = BASE64_STANDARD.encode(&png_bytes);

    Ok(RenderedSnapFrame {
        frame_index,
        width: grid.frame_width,
        height,
        cols: grid.logical_cols(),
        rows: grid.rows,
        chars_rendered,
        png_bytes,
        png_base64,
        redaction_applied,
    })
}
