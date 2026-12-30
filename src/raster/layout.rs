//! Fixed-cell grid and two-column document layout engine plus indexed color palette for
//! `SnapCompact` frame rasterization.
//!
//! Enforces strict pre-allocation geometry ceilings (`MAX_FRAME_DIM`, `MAX_FRAME_PIXELS`,
//! `MAX_CELLS_PER_FRAME`, `MAX_FRAMES`, `DEFAULT_BYTE_BUDGET`) via checked integer arithmetic
//! (`CS-36`, `CS-37`).

use std::{iter::Peekable, str::Chars};

use crate::{
    error::SnapcompactError,
    raster::normalize::{DIM_OFF, DIM_ON, NEWLINE_GLYPH, is_wide_code_point},
};

/// Minimum frame height in pixels (floor for vision encoders that reject short strips).
pub const MIN_FRAME_HEIGHT: u32 = 64;

/// Hard upper bound on frame width or height in pixels (`CS-37`).
pub const MAX_FRAME_DIM: u32 = 1_568;

/// Hard upper bound on frames rendered in a single archive or plan (`CS-37`).
pub const MAX_FRAMES: usize = 80;

/// Default hard byte budget across rendered frame payloads (~3 MB, `CS-37`).
pub const DEFAULT_BYTE_BUDGET: usize = 3_000_000;

/// Hard pixel ceiling per frame (`MAX_FRAME_DIM * MAX_FRAME_DIM`).
pub const MAX_FRAME_PIXELS: u64 = 1_568 * 1_568;

/// Hard cell count ceiling per frame (`CS-37`).
pub const MAX_CELLS_PER_FRAME: usize = 65_536;

/// Maximum permitted vertical line-repeat redundancy factor.
pub const MAX_LINE_REPEAT: u32 = 4;

/// Character cells separating the two columns in document layout (`columns == 2`).
pub const DOC_GUTTER: usize = 3;

/// Base ink palette: background white (`0`), six sentence hues (`1..=6`), black ink (`7`),
/// pale yellow repeat highlight band (`8`), and dim gray ink (`9`).
pub(crate) const PALETTE: [[u8; 3]; 10] = [
    [255, 255, 255],
    [109, 2, 2],
    [109, 53, 2],
    [24, 109, 2],
    [2, 109, 109],
    [2, 32, 109],
    [75, 2, 109],
    [0, 0, 0],
    [255, 247, 194],
    [128, 128, 128],
];

const INK_COLORS: usize = 6;
pub(crate) const INK_BLACK: u8 = 7;
pub(crate) const BG_REPEAT: u8 = 8;
pub(crate) const INK_DIM: u8 = 9;

/// Quantized coverage levels blended onto white and repeat-highlight backgrounds.
pub(crate) const COVERAGE_STEPS: u8 = 3;
const RAMP_SIZE: u8 = 10 * COVERAGE_STEPS;
pub(crate) const FRAME_COLORS: usize = 2 + 2 * (RAMP_SIZE as usize);

/// Palette slot starting the 3-step coverage ramp for `ink` on white or highlight background.
pub(crate) const fn ramp_start(ink: u8, highlighted: bool) -> u8 {
    let base = 2u8.saturating_add(ink.saturating_mul(COVERAGE_STEPS));
    if highlighted {
        base.saturating_add(RAMP_SIZE)
    } else {
        base
    }
}

/// Solid pitch-black palette slot used for full-block newline markers.
pub(crate) const SOLID_BLACK: u8 = ramp_start(INK_BLACK, false).saturating_add(COVERAGE_STEPS - 1);

/// Build the complete 62-entry indexed PNG color palette (white, highlight, and 3-step ramps).
pub(crate) fn build_frame_palette() -> Vec<[u8; 3]> {
    let bg_white = PALETTE.first().copied().unwrap_or([255, 255, 255]);
    let bg_highlight = PALETTE
        .get(usize::from(BG_REPEAT))
        .copied()
        .unwrap_or([255, 247, 194]);
    let mut colors = Vec::with_capacity(FRAME_COLORS);
    colors.push(bg_white);
    colors.push(bg_highlight);

    let ramp_size = usize::from(RAMP_SIZE);
    let coverage_steps = usize::from(COVERAGE_STEPS);
    let steps_u16 = u16::from(COVERAGE_STEPS);
    let half_steps = steps_u16.checked_div(2).unwrap_or(0);

    for idx in 2..FRAME_COLORS {
        let offset = idx.saturating_sub(2);
        let ramp_slot = offset.checked_rem(ramp_size).unwrap_or(0);
        let ink_idx = ramp_slot.checked_div(coverage_steps).unwrap_or(0);
        let ink = PALETTE.get(ink_idx).copied().unwrap_or([0, 0, 0]);
        let bg_slot = offset.checked_div(ramp_size).unwrap_or(0);
        let bg = if bg_slot == 0 { bg_white } else { bg_highlight };
        let alpha_usize = ramp_slot
            .checked_rem(coverage_steps)
            .unwrap_or(0)
            .saturating_add(1);
        let alpha = u16::try_from(alpha_usize).unwrap_or(steps_u16);
        let inv_alpha = steps_u16.saturating_sub(alpha);

        let blend_channel = |bg_ch: u8, ink_ch: u8| -> u8 {
            let num = u16::from(bg_ch)
                .saturating_mul(inv_alpha)
                .saturating_add(u16::from(ink_ch).saturating_mul(alpha))
                .saturating_add(half_steps);
            let out = num.checked_div(steps_u16).unwrap_or(0);
            u8::try_from(out).unwrap_or(u8::MAX)
        };
        colors.push([
            blend_channel(bg[0], ink[0]),
            blend_channel(bg[1], ink[1]),
            blend_channel(bg[2], ink[2]),
        ]);
    }
    colors
}

/// Validated frame grid geometry computed strictly with checked integer arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridGeometry {
    pub frame_width: u32,
    pub cols: usize,
    pub rows: usize,
    pub repeat: usize,
    pub cell_w: usize,
    pub cell_h: usize,
    pub doc_columns: bool,
    pub doc_col_w: usize,
    pub capacity: usize,
}

impl GridGeometry {
    /// Validate frame dimensions and cell geometry prior to any pixel allocation (`CS-37`).
    pub fn validate(
        frame_size: u32,
        cell_width: u32,
        cell_height: u32,
        line_repeat: u32,
        columns: u32,
    ) -> Result<Self, SnapcompactError> {
        if frame_size < MIN_FRAME_HEIGHT {
            return Err(SnapcompactError::InvalidConfig {
                field: "frame_size",
                reason: format!("must be at least {MIN_FRAME_HEIGHT} pixels, got {frame_size}"),
            });
        }
        if frame_size > MAX_FRAME_DIM {
            return Err(SnapcompactError::DimensionLimitExceeded {
                dimension: "width",
                actual: frame_size,
                max: MAX_FRAME_DIM,
            });
        }
        if cell_width == 0 || cell_width > frame_size {
            return Err(SnapcompactError::InvalidConfig {
                field: "cell_width",
                reason: format!("must be within 1..={frame_size}, got {cell_width}"),
            });
        }
        if cell_height == 0 || cell_height > frame_size {
            return Err(SnapcompactError::InvalidConfig {
                field: "cell_height",
                reason: format!("must be within 1..={frame_size}, got {cell_height}"),
            });
        }
        if line_repeat == 0 || line_repeat > MAX_LINE_REPEAT {
            return Err(SnapcompactError::InvalidConfig {
                field: "line_repeat",
                reason: format!("must be within 1..={MAX_LINE_REPEAT}, got {line_repeat}"),
            });
        }
        if columns != 1 && columns != 2 {
            return Err(SnapcompactError::InvalidConfig {
                field: "columns",
                reason: format!("must be 1 or 2, got {columns}"),
            });
        }

        let size_usize =
            usize::try_from(frame_size).map_err(|_| SnapcompactError::ArithmeticOverflow {
                context: "frame_size to usize",
            })?;
        let cell_w =
            usize::try_from(cell_width).map_err(|_| SnapcompactError::ArithmeticOverflow {
                context: "cell_width to usize",
            })?;
        let cell_h =
            usize::try_from(cell_height).map_err(|_| SnapcompactError::ArithmeticOverflow {
                context: "cell_height to usize",
            })?;
        let repeat =
            usize::try_from(line_repeat).map_err(|_| SnapcompactError::ArithmeticOverflow {
                context: "line_repeat to usize",
            })?;

        let cols = size_usize.checked_div(cell_w).unwrap_or(0);
        let row_pitch_h =
            cell_h
                .checked_mul(repeat)
                .ok_or(SnapcompactError::ArithmeticOverflow {
                    context: "cell_height * line_repeat",
                })?;
        let rows = size_usize.checked_div(row_pitch_h).unwrap_or(0);

        let doc_columns = columns == 2;
        let doc_col_w = if doc_columns {
            cols.saturating_sub(DOC_GUTTER).checked_div(2).unwrap_or(0)
        } else {
            cols
        };
        if cols == 0 || rows == 0 || (doc_columns && doc_col_w == 0) {
            return Err(SnapcompactError::InvalidConfig {
                field: "cell_geometry",
                reason: format!(
                    "frame_size {frame_size} cannot fit a {cell_width}x{cell_height} grid (repeat {line_repeat}, columns {columns})"
                ),
            });
        }

        let capacity = if doc_columns {
            doc_col_w
                .checked_mul(rows)
                .and_then(|half| half.checked_mul(2))
                .ok_or(SnapcompactError::ArithmeticOverflow {
                    context: "doc grid capacity",
                })?
        } else {
            cols.checked_mul(rows)
                .ok_or(SnapcompactError::ArithmeticOverflow {
                    context: "grid capacity",
                })?
        };
        if capacity > MAX_CELLS_PER_FRAME {
            return Err(SnapcompactError::CellLimitExceeded {
                actual: capacity,
                max: MAX_CELLS_PER_FRAME,
            });
        }

        let max_pixels = u64::from(frame_size)
            .checked_mul(u64::from(frame_size))
            .ok_or(SnapcompactError::ArithmeticOverflow {
                context: "max frame pixel count",
            })?;
        if max_pixels > MAX_FRAME_PIXELS {
            return Err(SnapcompactError::PixelBudgetExceeded {
                width: frame_size,
                height: frame_size,
                pixels: max_pixels,
                max_pixels: MAX_FRAME_PIXELS,
            });
        }

        Ok(Self {
            frame_width: frame_size,
            cols,
            rows,
            repeat,
            cell_w,
            cell_h,
            doc_columns,
            doc_col_w,
            capacity,
        })
    }

    /// Logical columns per reading band (per-column width in two-column document mode).
    pub const fn logical_cols(self) -> usize {
        if self.doc_columns {
            self.doc_col_w
        } else {
            self.cols
        }
    }
}

/// One laid-out character cell ready for rasterization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LaidCell {
    pub ch: char,
    pub ink: u8,
    pub origin_x: usize,
    pub row: usize,
    pub units: usize,
}

/// Single layout and ink state machine shared by height sizing and pixel rendering.
#[derive(Clone)]
pub(crate) struct Layout<'text> {
    chars: Peekable<Chars<'text>>,
    grid: GridGeometry,
    wide_cells: bool,
    black_ink: bool,
    sentence: usize,
    dim: bool,
    cursor: usize,
    line: usize,
}

impl<'text> Layout<'text> {
    pub(crate) fn new(
        text: &'text str,
        grid: GridGeometry,
        wide_cells: bool,
        black_ink: bool,
    ) -> Self {
        Self {
            chars: text.chars().peekable(),
            grid,
            wide_cells,
            black_ink,
            sentence: 0,
            dim: false,
            cursor: 0,
            line: 0,
        }
    }

    /// Count rows occupied by `self` (clamped to `1..=grid.rows`) so PNG height hugs content.
    pub(crate) fn used_rows(mut self) -> usize {
        for _ in self.by_ref() {}
        let rows = if self.grid.doc_columns {
            self.line.saturating_add(1)
        } else {
            self.cursor.div_ceil(self.grid.cols)
        };
        rows.clamp(1, self.grid.rows)
    }

    pub(crate) const fn grid(&self) -> GridGeometry {
        self.grid
    }
}

impl Iterator for Layout<'_> {
    type Item = LaidCell;

    fn next(&mut self) -> Option<LaidCell> {
        let grid = self.grid;
        let max_doc_lines = grid.rows.saturating_mul(2);
        let grid_capacity = grid.cols.saturating_mul(grid.rows);

        loop {
            if grid.doc_columns && self.line >= max_doc_lines {
                return None;
            }
            if !grid.doc_columns && self.cursor >= grid_capacity {
                return None;
            }
            let ch = self.chars.next()?;
            match ch {
                DIM_ON => {
                    self.dim = true;
                    continue;
                }
                DIM_OFF => {
                    self.dim = false;
                    continue;
                }
                '\n' if grid.doc_columns => {
                    self.line = self.line.saturating_add(1);
                    self.cursor = 0;
                    if self.line >= max_doc_lines {
                        return None;
                    }
                    continue;
                }
                _ => {}
            }

            let ink = if self.dim {
                INK_DIM
            } else if self.black_ink {
                INK_BLACK
            } else {
                let hue_idx = self.sentence.checked_rem(INK_COLORS).unwrap_or(0);
                u8::try_from(hue_idx.saturating_add(1)).unwrap_or(1)
            };

            if matches!(ch, '.' | '!' | '?')
                && self.chars.peek().is_some_and(|&next_ch| {
                    matches!(next_ch, ' ' | NEWLINE_GLYPH) || (grid.doc_columns && next_ch == '\n')
                })
            {
                self.sentence = self.sentence.saturating_add(1);
            }

            let units = if self.wide_cells && is_wide_code_point(u32::from(ch)) {
                2
            } else {
                1
            };

            let mut cell = self.cursor;
            if grid.doc_columns {
                if units > grid.doc_col_w {
                    continue;
                }
                if cell.saturating_add(units) > grid.doc_col_w {
                    self.line = self.line.saturating_add(1);
                    if self.line >= max_doc_lines {
                        return None;
                    }
                    cell = 0;
                }
                self.cursor = cell.saturating_add(units);
                let column_band = self.line.checked_div(grid.rows).unwrap_or(0);
                let row = self
                    .line
                    .saturating_sub(column_band.saturating_mul(grid.rows));
                let band_stride = grid.doc_col_w.saturating_add(DOC_GUTTER);
                let cell_col = column_band.saturating_mul(band_stride).saturating_add(cell);
                let origin_x = cell_col.saturating_mul(grid.cell_w);
                return Some(LaidCell {
                    ch,
                    ink,
                    origin_x,
                    row,
                    units,
                });
            }

            if units == 2
                && grid.cols >= 2
                && cell.checked_rem(grid.cols) == Some(grid.cols.saturating_sub(1))
            {
                cell = cell.saturating_add(1);
            }
            self.cursor = cell.saturating_add(units);
            if cell >= grid_capacity {
                return None;
            }
            let row = cell.checked_div(grid.cols).unwrap_or(0);
            let col_in_row = cell.saturating_sub(row.saturating_mul(grid.cols));
            let origin_x = col_in_row.saturating_mul(grid.cell_w);
            return Some(LaidCell {
                ch,
                ink,
                origin_x,
                row,
                units,
            });
        }
    }
}
