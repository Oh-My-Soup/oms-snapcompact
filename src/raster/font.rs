//! Pure-Rust, instance-scoped bitmap glyph atlas (`BitmapFont`, `GlyphBitmap`).
//!
//! Zero mutable process-global state (`CS-21`), zero host font-directory I/O (`CS-19`), and
//! deterministic cross-platform pixel output across printable ASCII and `SnapCompact` symbols.

use std::collections::BTreeMap;

use crate::{error::SnapcompactError, raster::normalize::is_wide_code_point};

/// Maximum width or height (in pixels) of a single bitmap glyph (`CS-37`).
pub const MAX_FONT_GLYPH_DIM: u32 = 32;

/// Maximum number of custom glyphs allowed inside one [`BitmapFont`] instance (`CS-37`).
pub const MAX_CUSTOM_GLYPHS: usize = 4_096;

/// Width in pixels of the built-in 5x7 monospace bitmap font.
const BUILTIN_GLYPH_WIDTH: u8 = 5;

/// Height in pixels of the built-in 5x7 monospace bitmap font.
const BUILTIN_GLYPH_HEIGHT: u8 = 7;

/// Immutable monochrome bitmap for a single glyph (`width <= 32`, `height <= 32`).
///
/// Each entry in `rows` stores a horizontal bitmask where bit `width - 1 - col` is `1` for an
/// inked pixel and `0` for background.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlyphBitmap {
    width: u8,
    height: u8,
    rows: Vec<u32>,
}

impl GlyphBitmap {
    /// Construct a validated [`GlyphBitmap`] from row bitmasks.
    pub fn new(width: u8, height: u8, rows: Vec<u32>) -> Result<Self, SnapcompactError> {
        let width_u32 = u32::from(width);
        let height_u32 = u32::from(height);
        if width_u32 == 0 || width_u32 > MAX_FONT_GLYPH_DIM {
            return Err(SnapcompactError::InvalidConfig {
                field: "glyph_width",
                reason: format!("must be within 1..={MAX_FONT_GLYPH_DIM}, got {width}"),
            });
        }
        if height_u32 == 0 || height_u32 > MAX_FONT_GLYPH_DIM {
            return Err(SnapcompactError::InvalidConfig {
                field: "glyph_height",
                reason: format!("must be within 1..={MAX_FONT_GLYPH_DIM}, got {height}"),
            });
        }
        if rows.len() != usize::from(height) {
            return Err(SnapcompactError::InvalidConfig {
                field: "glyph_rows",
                reason: format!("row count {} must equal glyph height {height}", rows.len()),
            });
        }
        Ok(Self {
            width,
            height,
            rows,
        })
    }

    fn from_5x7(pattern: [u8; 7]) -> Self {
        let rows = pattern.into_iter().map(u32::from).collect();
        Self {
            width: BUILTIN_GLYPH_WIDTH,
            height: BUILTIN_GLYPH_HEIGHT,
            rows,
        }
    }

    /// Glyph bitmap width in pixels.
    pub const fn width(&self) -> u8 {
        self.width
    }

    /// Glyph bitmap height in pixels.
    pub const fn height(&self) -> u8 {
        self.height
    }

    /// Return `true` when pixel `(col, row)` is inked (`col < width`, `row < height`).
    pub fn pixel(&self, col: u8, row: u8) -> bool {
        if col >= self.width || row >= self.height {
            return false;
        }
        let Some(&row_mask) = self.rows.get(usize::from(row)) else {
            return false;
        };
        let shift = self.width.saturating_sub(1).saturating_sub(col);
        row_mask
            .checked_shr(u32::from(shift))
            .is_some_and(|shifted| (shifted & 1) == 1)
    }
}

/// Instance-scoped pure-Rust bitmap font used by the `SnapCompact` PNG rasterizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitmapFont {
    name: String,
    glyph_width: u8,
    glyph_height: u8,
    fallback: GlyphBitmap,
    glyphs: BTreeMap<char, GlyphBitmap>,
}

impl Default for BitmapFont {
    fn default() -> Self {
        Self::builtin()
    }
}

impl BitmapFont {
    /// Construct the deterministic built-in 5x7 monospace bitmap font covering printable ASCII
    /// (`0x20..=0x7E`) and core `SnapCompact` symbols (`·`, `»`, `¶`, `…`, `•`, `×`, `±`, `°`, `─`,
    /// `│`).
    pub fn builtin() -> Self {
        let mut glyphs = BTreeMap::new();
        for &(ch, pattern) in BUILTIN_ASCII_5X7 {
            glyphs.insert(ch, GlyphBitmap::from_5x7(pattern));
        }
        for &(ch, pattern) in BUILTIN_SYMBOLS_5X7 {
            glyphs.insert(ch, GlyphBitmap::from_5x7(pattern));
        }
        let fallback = GlyphBitmap::from_5x7([
            0b01110, 0b10001, 0b00010, 0b00100, 0b00100, 0b00000, 0b00100,
        ]);
        Self {
            name: "oms-builtin-mono-5x7".to_owned(),
            glyph_width: BUILTIN_GLYPH_WIDTH,
            glyph_height: BUILTIN_GLYPH_HEIGHT,
            fallback,
            glyphs,
        }
    }

    /// Construct a custom validated [`BitmapFont`] from explicit glyphs.
    pub fn from_glyphs(
        name: impl Into<String>,
        glyph_width: u8,
        glyph_height: u8,
        fallback: GlyphBitmap,
        glyphs: BTreeMap<char, GlyphBitmap>,
    ) -> Result<Self, SnapcompactError> {
        let width_u32 = u32::from(glyph_width);
        let height_u32 = u32::from(glyph_height);
        if width_u32 == 0 || width_u32 > MAX_FONT_GLYPH_DIM {
            return Err(SnapcompactError::InvalidConfig {
                field: "glyph_width",
                reason: format!("must be within 1..={MAX_FONT_GLYPH_DIM}, got {glyph_width}"),
            });
        }
        if height_u32 == 0 || height_u32 > MAX_FONT_GLYPH_DIM {
            return Err(SnapcompactError::InvalidConfig {
                field: "glyph_height",
                reason: format!("must be within 1..={MAX_FONT_GLYPH_DIM}, got {glyph_height}"),
            });
        }
        if glyphs.len() > MAX_CUSTOM_GLYPHS {
            return Err(SnapcompactError::InvalidConfig {
                field: "glyphs",
                reason: format!(
                    "glyph count {} exceeds ceiling {MAX_CUSTOM_GLYPHS}",
                    glyphs.len()
                ),
            });
        }
        Ok(Self {
            name: name.into(),
            glyph_width,
            glyph_height,
            fallback,
            glyphs,
        })
    }

    /// Return a new [`BitmapFont`] with an additional or overridden glyph mapping.
    pub fn with_glyph(mut self, ch: char, bitmap: GlyphBitmap) -> Result<Self, SnapcompactError> {
        if !self.glyphs.contains_key(&ch) && self.glyphs.len() >= MAX_CUSTOM_GLYPHS {
            return Err(SnapcompactError::InvalidConfig {
                field: "glyphs",
                reason: format!("glyph count exceeds ceiling {MAX_CUSTOM_GLYPHS}"),
            });
        }
        self.glyphs.insert(ch, bitmap);
        Ok(self)
    }

    /// Font identifier string.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Nominal glyph width in pixels.
    pub const fn glyph_width(&self) -> u8 {
        self.glyph_width
    }

    /// Nominal glyph height in pixels.
    pub const fn glyph_height(&self) -> u8 {
        self.glyph_height
    }

    /// Number of explicitly mapped glyphs in this font.
    pub fn glyph_count(&self) -> usize {
        self.glyphs.len()
    }

    /// Returns `true` when `ch` has an explicit glyph or needs no glyph (whitespace/control).
    pub fn covers(&self, ch: char) -> bool {
        ch.is_whitespace() || ch.is_control() || self.glyphs.contains_key(&ch)
    }

    /// Look up the glyph bitmap for `ch`, returning the font's fallback glyph when unmapped.
    pub fn glyph_for(&self, ch: char) -> &GlyphBitmap {
        self.glyphs.get(&ch).unwrap_or(&self.fallback)
    }

    /// Resolve a bitmap for `ch`, synthesizing a deterministic framed pattern for unmapped
    /// East Asian wide glyphs so distinct wide characters remain visually distinguishable.
    pub(crate) fn resolve_glyph(&self, ch: char) -> GlyphBitmap {
        if let Some(mapped) = self.glyphs.get(&ch) {
            return mapped.clone();
        }
        let code_point = u32::from(ch);
        if is_wide_code_point(code_point) {
            return synthetic_wide_glyph(code_point);
        }
        self.fallback.clone()
    }
}

/// Deterministic framed 5x7 glyph encoding low code-point bits inside a box border for unmapped
/// wide ideographs.
fn synthetic_wide_glyph(code_point: u32) -> GlyphBitmap {
    let mut mixed = code_point.wrapping_mul(0x9E37_79B9);
    mixed ^= mixed.wrapping_shr(13);
    let inner_row_1 = ((mixed & 0b111) << 1) | 0b10001;
    let inner_row_2 = (((mixed.wrapping_shr(3)) & 0b111) << 1) | 0b10001;
    let inner_row_3 = (((mixed.wrapping_shr(6)) & 0b111) << 1) | 0b10001;
    let inner_row_4 = (((mixed.wrapping_shr(9)) & 0b111) << 1) | 0b10001;
    let inner_row_5 = (((mixed.wrapping_shr(12)) & 0b111) << 1) | 0b10001;
    GlyphBitmap {
        width: BUILTIN_GLYPH_WIDTH,
        height: BUILTIN_GLYPH_HEIGHT,
        rows: vec![
            0b11111,
            inner_row_1,
            inner_row_2,
            inner_row_3,
            inner_row_4,
            inner_row_5,
            0b11111,
        ],
    }
}

/// Crisp 5x7 bitmap table covering all 95 printable ASCII characters (`0x20..=0x7E`).
const BUILTIN_ASCII_5X7: &[(char, [u8; 7])] = &[
    (' ', [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
    ('!', [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04]),
    ('"', [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00]),
    ('#', [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A]),
    ('$', [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04]),
    ('%', [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03]),
    ('&', [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D]),
    ('\'', [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00]),
    ('(', [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02]),
    (')', [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08]),
    ('*', [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00]),
    ('+', [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00]),
    (',', [0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08]),
    ('-', [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00]),
    ('.', [0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06]),
    ('/', [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10]),
    ('0', [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E]),
    ('1', [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E]),
    ('2', [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F]),
    ('3', [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E]),
    ('4', [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02]),
    ('5', [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E]),
    ('6', [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E]),
    ('7', [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08]),
    ('8', [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E]),
    ('9', [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C]),
    (':', [0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00]),
    (';', [0x00, 0x06, 0x06, 0x00, 0x06, 0x04, 0x08]),
    ('<', [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02]),
    ('=', [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00]),
    ('>', [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08]),
    ('?', [0x0E, 0x11, 0x02, 0x04, 0x04, 0x00, 0x04]),
    ('@', [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E]),
    ('A', [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11]),
    ('B', [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E]),
    ('C', [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E]),
    ('D', [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C]),
    ('E', [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F]),
    ('F', [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10]),
    ('G', [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F]),
    ('H', [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11]),
    ('I', [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E]),
    ('J', [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C]),
    ('K', [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11]),
    ('L', [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F]),
    ('M', [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11]),
    ('N', [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11]),
    ('O', [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]),
    ('P', [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10]),
    ('Q', [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D]),
    ('R', [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11]),
    ('S', [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E]),
    ('T', [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04]),
    ('U', [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]),
    ('V', [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04]),
    ('W', [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11]),
    ('X', [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11]),
    ('Y', [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04]),
    ('Z', [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F]),
    ('[', [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E]),
    ('\\', [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01]),
    (']', [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E]),
    ('^', [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00]),
    ('_', [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F]),
    ('`', [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00]),
    ('a', [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F]),
    ('b', [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E]),
    ('c', [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E]),
    ('d', [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F]),
    ('e', [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E]),
    ('f', [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08]),
    ('g', [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E]),
    ('h', [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11]),
    ('i', [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E]),
    ('j', [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C]),
    ('k', [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12]),
    ('l', [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E]),
    ('m', [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11]),
    ('n', [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11]),
    ('o', [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E]),
    ('p', [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10]),
    ('q', [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01]),
    ('r', [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10]),
    ('s', [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E]),
    ('t', [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06]),
    ('u', [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D]),
    ('v', [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04]),
    ('w', [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A]),
    ('x', [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11]),
    ('y', [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E]),
    ('z', [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F]),
    ('{', [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02]),
    ('|', [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04]),
    ('}', [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08]),
    ('~', [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00]),
];

/// Additional Latin-1 and `SnapCompact` structural glyphs (`·`, `»`, `¶`, `…`, `•`, `×`, `±`, `°`,
/// `─`, `│`, `█`).
const BUILTIN_SYMBOLS_5X7: &[(char, [u8; 7])] = &[
    ('\u{00B7}', [0x00, 0x00, 0x06, 0x06, 0x00, 0x00, 0x00]), // middle dot `·`
    ('\u{00BB}', [0x00, 0x12, 0x09, 0x04, 0x09, 0x12, 0x00]), // right guillemet `»`
    ('\u{00B6}', [0x0F, 0x15, 0x15, 0x0D, 0x05, 0x05, 0x05]), // pilcrow `¶`
    ('\u{2026}', [0x00, 0x00, 0x00, 0x00, 0x00, 0x15, 0x00]), // ellipsis `…`
    ('\u{2022}', [0x00, 0x00, 0x0E, 0x0E, 0x0E, 0x00, 0x00]), // bullet `•`
    ('\u{00D7}', [0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x00]), // multiply `×`
    ('\u{00B1}', [0x04, 0x04, 0x1F, 0x04, 0x04, 0x00, 0x1F]), // plus-minus `±`
    ('\u{00B0}', [0x06, 0x09, 0x09, 0x06, 0x00, 0x00, 0x00]), // degree `°`
    ('\u{2500}', [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00]), // box horizontal `─`
    ('\u{2502}', [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04]), // box vertical `│`
    ('\u{2588}', [0x1F, 0x1F, 0x1F, 0x1F, 0x1F, 0x1F, 0x1F]), // full block `█`
];
