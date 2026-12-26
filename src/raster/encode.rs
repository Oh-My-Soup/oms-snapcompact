//! Pure-Rust indexed PNG pixel blitting, encoding, and bounded decoding for `SnapCompact` frames.

use std::{borrow::Cow, io::Cursor};

use crate::{
    error::SnapcompactError,
    raster::{
        font::{BitmapFont, GlyphBitmap},
        layout::{
            COVERAGE_STEPS, FRAME_COLORS, GridGeometry, Layout, MAX_FRAME_DIM, MAX_FRAME_PIXELS,
            PALETTE, SOLID_BLACK, build_frame_palette, ramp_start,
        },
        normalize::NEWLINE_GLYPH,
    },
};

/// Decoded PNG image produced by [`decode_png_rgb`] for verification and roundtrip inspection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedPng {
    pub width: u32,
    pub height: u32,
    pub rgb_pixels: Vec<u8>,
}

impl DecodedPng {
    /// Read the `(r, g, b)` triple at pixel `(col, row)`, returning `None` if out of bounds.
    pub fn pixel_rgb(&self, col: u32, row: u32) -> Option<[u8; 3]> {
        if col >= self.width || row >= self.height {
            return None;
        }
        let idx = usize::try_from(row)
            .ok()?
            .checked_mul(usize::try_from(self.width).ok()?)?
            .checked_add(usize::try_from(col).ok()?)?
            .checked_mul(3)?;
        let red = *self.rgb_pixels.get(idx)?;
        let green = *self.rgb_pixels.get(idx.checked_add(1)?)?;
        let blue = *self.rgb_pixels.get(idx.checked_add(2)?)?;
        Some([red, green, blue])
    }
}

/// Rasterize laid-out cells into a bounded indexed pixel canvas, validating total pixel count
/// strictly before allocation (`CS-36`, `CS-37`).
pub(crate) fn render_indexed_pixels(
    layout: Layout<'_>,
    width: u32,
    height: u32,
    content_height: u32,
    font: &BitmapFont,
) -> Result<(Vec<u8>, usize), SnapcompactError> {
    let pixel_count_u64 = u64::from(width).checked_mul(u64::from(height)).ok_or(
        SnapcompactError::ArithmeticOverflow {
            context: "frame width * height",
        },
    )?;
    if pixel_count_u64 > MAX_FRAME_PIXELS {
        return Err(SnapcompactError::PixelBudgetExceeded {
            width,
            height,
            pixels: pixel_count_u64,
            max_pixels: MAX_FRAME_PIXELS,
        });
    }
    let pixel_count =
        usize::try_from(pixel_count_u64).map_err(|_| SnapcompactError::ArithmeticOverflow {
            context: "pixel count to usize",
        })?;
    let width_usize = usize::try_from(width).map_err(|_| SnapcompactError::ArithmeticOverflow {
        context: "width to usize",
    })?;
    let content_h_usize = usize::try_from(content_height.min(height)).map_err(|_| {
        SnapcompactError::ArithmeticOverflow {
            context: "content_height to usize",
        }
    })?;

    let grid = layout.grid();
    let mut pixels = vec![0u8; pixel_count];
    fill_repeat_bands(&mut pixels, width_usize, content_h_usize, grid);

    let mut rendered_chars: usize = 0;
    for cell in layout {
        rendered_chars = rendered_chars.saturating_add(1);
        if cell.ch == NEWLINE_GLYPH {
            fill_block(&mut pixels, width_usize, grid, cell.origin_x, cell.row);
            continue;
        }
        if cell.ch.is_whitespace() || cell.ch.is_control() {
            continue;
        }
        let glyph = font.resolve_glyph(cell.ch);
        let cell_w = cell.units.saturating_mul(grid.cell_w);
        for copy_idx in 0..grid.repeat {
            let cell_top = cell
                .row
                .saturating_mul(grid.repeat)
                .saturating_add(copy_idx)
                .saturating_mul(grid.cell_h);
            let ramp = ramp_start(cell.ink, copy_idx > 0);
            let rect = BlitRect {
                origin_x: cell.origin_x,
                origin_y: cell_top,
                cell_w,
                cell_h: grid.cell_h,
            };
            blit_bitmap_glyph(&mut pixels, width_usize, &glyph, rect, ramp);
        }
    }

    Ok((pixels, rendered_chars))
}

fn fill_repeat_bands(pixels: &mut [u8], width: usize, content_height: usize, grid: GridGeometry) {
    if grid.repeat <= 1 {
        return;
    }
    let Some(content_pixels) = content_height.checked_mul(width) else {
        return;
    };
    let Some(pitch) = width.checked_mul(grid.cell_h) else {
        return;
    };
    let Some(band_stride) = pitch.checked_mul(grid.repeat) else {
        return;
    };
    if band_stride == 0 {
        return;
    }
    let Some(active) = pixels.get_mut(..content_pixels) else {
        return;
    };
    for band in active.chunks_exact_mut(band_stride) {
        if let Some(repeated_slice) = band.get_mut(pitch..) {
            repeated_slice.fill(1);
        }
    }
}

fn fill_block(pixels: &mut [u8], width: usize, grid: GridGeometry, origin_x: usize, row: usize) {
    let Some(band_height) = grid.cell_h.checked_mul(grid.repeat) else {
        return;
    };
    let Some(start_y) = row.checked_mul(band_height) else {
        return;
    };
    let end_x = origin_x.saturating_add(grid.cell_w).min(width);
    if origin_x >= end_x {
        return;
    }
    for row_offset in 0..band_height {
        let Some(scan_y) = start_y.checked_add(row_offset) else {
            break;
        };
        let Some(row_start) = scan_y.checked_mul(width) else {
            break;
        };
        let Some(start_idx) = row_start.checked_add(origin_x) else {
            break;
        };
        let Some(end_idx) = row_start.checked_add(end_x) else {
            break;
        };
        if let Some(slice) = pixels.get_mut(start_idx..end_idx) {
            slice.fill(SOLID_BLACK);
        }
    }
}

#[derive(Clone, Copy)]
struct BlitRect {
    origin_x: usize,
    origin_y: usize,
    cell_w: usize,
    cell_h: usize,
}

fn blit_bitmap_glyph(
    pixels: &mut [u8],
    width: usize,
    glyph: &GlyphBitmap,
    rect: BlitRect,
    ramp: u8,
) {
    let glyph_w = usize::from(glyph.width());
    let glyph_h = usize::from(glyph.height());
    let cell_w = rect.cell_w;
    let cell_h = rect.cell_h;
    if glyph_w == 0 || glyph_h == 0 || cell_w == 0 || cell_h == 0 {
        return;
    }

    // Reserve a 1px horizontal/vertical breathing margin when cells are large enough so
    // neighboring characters and lines remain cleanly separated.
    let inner_w = if cell_w >= glyph_w.saturating_add(2) {
        cell_w.saturating_sub(2)
    } else {
        cell_w
    };
    let inner_h = if cell_h >= glyph_h.saturating_add(2) {
        cell_h.saturating_sub(2)
    } else {
        cell_h
    };
    let pad_x = cell_w.saturating_sub(inner_w).checked_div(2).unwrap_or(0);
    let pad_y = cell_h.saturating_sub(inner_h).checked_div(2).unwrap_or(0);

    let full_ink = ramp.saturating_add(COVERAGE_STEPS.saturating_sub(1));
    let total_rows = pixels.len().checked_div(width).unwrap_or(0);

    for local_y in 0..inner_h {
        let Some(dest_y) = rect
            .origin_y
            .checked_add(pad_y)
            .and_then(|val| val.checked_add(local_y))
        else {
            break;
        };
        if dest_y >= total_rows {
            break;
        }
        let src_row_usize = local_y
            .saturating_mul(glyph_h)
            .checked_div(inner_h)
            .unwrap_or(0);
        let Ok(src_row) = u8::try_from(src_row_usize) else {
            continue;
        };
        let Some(row_offset) = dest_y.checked_mul(width) else {
            break;
        };
        for local_x in 0..inner_w {
            let Some(dest_x) = rect
                .origin_x
                .checked_add(pad_x)
                .and_then(|val| val.checked_add(local_x))
            else {
                break;
            };
            if dest_x >= width {
                break;
            }
            let src_col_usize = local_x
                .saturating_mul(glyph_w)
                .checked_div(inner_w)
                .unwrap_or(0);
            let Ok(src_col) = u8::try_from(src_col_usize) else {
                continue;
            };
            if glyph.pixel(src_col, src_row) {
                let Some(pixel_idx) = row_offset.checked_add(dest_x) else {
                    break;
                };
                if let Some(slot) = pixels.get_mut(pixel_idx) {
                    *slot = full_ink;
                }
            }
        }
    }
}

/// Compact used palette colors, pack indices into the smallest PNG bit depth (`1`, `2`, `4`, or
/// `8` bpp), and encode a valid indexed PNG enforcing `max_png_bytes` (`CS-37`).
pub(crate) fn encode_indexed_png(
    mut pixels: Vec<u8>,
    width: u32,
    height: u32,
    max_png_bytes: usize,
) -> Result<Vec<u8>, SnapcompactError> {
    let width_usize = usize::try_from(width).map_err(|_| SnapcompactError::ArithmeticOverflow {
        context: "encode width to usize",
    })?;
    let height_usize =
        usize::try_from(height).map_err(|_| SnapcompactError::ArithmeticOverflow {
            context: "encode height to usize",
        })?;

    let mut used = [false; FRAME_COLORS];
    for &palette_idx in &pixels {
        if let Some(slot) = used.get_mut(usize::from(palette_idx)) {
            *slot = true;
        }
    }

    let frame_palette = build_frame_palette();
    let mut remap = [0u8; FRAME_COLORS];
    let mut palette: Vec<[u8; 3]> = Vec::new();
    for (idx, rgb) in frame_palette.into_iter().enumerate() {
        if !used.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let mapped_slot = if let Some(existing) = palette.iter().position(|entry| entry == &rgb) {
            existing
        } else {
            palette.push(rgb);
            palette.len().saturating_sub(1)
        };
        if let (Some(remap_slot), Ok(slot_u8)) = (remap.get_mut(idx), u8::try_from(mapped_slot)) {
            *remap_slot = slot_u8;
        }
    }
    if palette.is_empty() {
        palette.push(PALETTE[0]);
    }

    let (bit_depth, bits_per_pixel): (png::BitDepth, usize) = match palette.len() {
        0..=2 => (png::BitDepth::One, 1),
        3..=4 => (png::BitDepth::Two, 2),
        5..=16 => (png::BitDepth::Four, 4),
        _ => (png::BitDepth::Eight, 8),
    };

    if bits_per_pixel == 8 {
        for px in &mut pixels {
            *px = remap.get(usize::from(*px)).copied().unwrap_or(0);
        }
    } else {
        let group = 8usize.checked_div(bits_per_pixel).unwrap_or(1);
        let row_bytes = width_usize.div_ceil(group);
        let packed_len =
            height_usize
                .checked_mul(row_bytes)
                .ok_or(SnapcompactError::ArithmeticOverflow {
                    context: "packed PNG buffer length",
                })?;
        let mut packed_buf = vec![0u8; packed_len];

        for row_y in 0..height_usize {
            let Some(src_row_start) = row_y.checked_mul(width_usize) else {
                break;
            };
            let Some(dst_row_start) = row_y.checked_mul(row_bytes) else {
                break;
            };
            for col_byte in 0..row_bytes {
                let start_col = col_byte.saturating_mul(group);
                let mut byte_val: u8 = 0;
                for sub_idx in 0..group {
                    let col_x = start_col.saturating_add(sub_idx);
                    if col_x >= width_usize {
                        break;
                    }
                    let src_idx = src_row_start.saturating_add(col_x);
                    let raw_px = pixels.get(src_idx).copied().unwrap_or(0);
                    let mapped = remap.get(usize::from(raw_px)).copied().unwrap_or(0);
                    let shift = 8usize
                        .saturating_sub(sub_idx.saturating_add(1).saturating_mul(bits_per_pixel));
                    if let Some(shifted) = u32::try_from(shift)
                        .ok()
                        .and_then(|shift_u32| mapped.checked_shl(shift_u32))
                    {
                        byte_val |= shifted;
                    }
                }
                if let Some(dst_slot) = packed_buf.get_mut(dst_row_start.saturating_add(col_byte)) {
                    *dst_slot = byte_val;
                }
            }
        }
        pixels = packed_buf;
    }

    let mut flat_palette = Vec::with_capacity(palette.len().saturating_mul(3));
    for rgb in &palette {
        flat_palette.extend_from_slice(rgb);
    }

    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Indexed);
        encoder.set_depth(bit_depth);
        encoder.set_palette(Cow::Borrowed(flat_palette.as_slice()));
        encoder.set_compression(png::Compression::High);
        encoder.set_filter(png::Filter::NoFilter);
        let mut writer = encoder
            .write_header()
            .map_err(|err| SnapcompactError::PngEncode(err.to_string()))?;
        writer
            .write_image_data(&pixels)
            .map_err(|err| SnapcompactError::PngEncode(err.to_string()))?;
        writer
            .finish()
            .map_err(|err| SnapcompactError::PngEncode(err.to_string()))?;
    }

    if out.len() > max_png_bytes {
        return Err(SnapcompactError::ByteBudgetExceeded {
            actual: out.len(),
            max: max_png_bytes,
        });
    }
    Ok(out)
}

/// Maximum internal decoder scratch/metadata bytes allowed by `png::Limits` during `read_info()`
/// and scanline decoding (covers `IHDR`, `PLTE`, `tRNS`, standard metadata, and 16-bit RGBA
/// scanline scratch for `MAX_FRAME_DIM`, while capping ancillary chunk allocations far below the
/// 64 MiB crate default).
const MAX_DECODER_INTERNAL_BYTES: usize = 256 * 1024;

/// Decode an indexed or RGB PNG into bounded 8-bit RGB pixels, enforcing strict decoder memory
/// limits before `read_info()`, skipping untrusted text/ICC chunks, and validating `IHDR`
/// dimensions and pixel count prior to allocating buffers (`CS-37`).
pub fn decode_png_rgb(png_bytes: &[u8]) -> Result<DecodedPng, SnapcompactError> {
    let max_decode_bytes = usize::try_from(MAX_FRAME_PIXELS)
        .unwrap_or(usize::MAX)
        .saturating_mul(4);
    if png_bytes.len() > max_decode_bytes {
        return Err(SnapcompactError::ByteBudgetExceeded {
            actual: png_bytes.len(),
            max: max_decode_bytes,
        });
    }
    let limits = png::Limits {
        bytes: MAX_DECODER_INTERNAL_BYTES.min(max_decode_bytes),
    };
    let mut decoder = png::Decoder::new_with_limits(Cursor::new(png_bytes), limits);
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    // Validate `IHDR` dimensions and pixel budget BEFORE `read_info()` parses ancillary chunks or
    // allocates row buffers (`CS-37`).
    let header_info = decoder
        .read_header_info()
        .map_err(|err| SnapcompactError::PngDecode(err.to_string()))?;
    let width = header_info.width;
    let height = header_info.height;
    if width == 0 || width > MAX_FRAME_DIM {
        return Err(SnapcompactError::DimensionLimitExceeded {
            dimension: "width",
            actual: width,
            max: MAX_FRAME_DIM,
        });
    }
    if height == 0 || height > MAX_FRAME_DIM {
        return Err(SnapcompactError::DimensionLimitExceeded {
            dimension: "height",
            actual: height,
            max: MAX_FRAME_DIM,
        });
    }
    let pixels = u64::from(width).checked_mul(u64::from(height)).ok_or(
        SnapcompactError::ArithmeticOverflow {
            context: "decoded PNG pixels",
        },
    )?;
    if pixels > MAX_FRAME_PIXELS {
        return Err(SnapcompactError::PixelBudgetExceeded {
            width,
            height,
            pixels,
            max_pixels: MAX_FRAME_PIXELS,
        });
    }

    let mut reader = decoder
        .read_info()
        .map_err(|err| SnapcompactError::PngDecode(err.to_string()))?;

    let buf_size = reader
        .output_buffer_size()
        .ok_or_else(|| SnapcompactError::PngDecode("unknown PNG output buffer size".to_owned()))?;
    if buf_size > max_decode_bytes {
        return Err(SnapcompactError::ByteBudgetExceeded {
            actual: buf_size,
            max: max_decode_bytes,
        });
    }

    let mut raw = vec![0u8; buf_size];
    let frame_info = reader
        .next_frame(&mut raw)
        .map_err(|err| SnapcompactError::PngDecode(err.to_string()))?;
    let Some(frame_slice) = raw.get(..frame_info.buffer_size()) else {
        return Err(SnapcompactError::PngDecode(
            "decoded PNG frame exceeded buffer size".to_owned(),
        ));
    };

    let rgb_pixels = match frame_info.color_type {
        png::ColorType::Rgb => frame_slice.to_vec(),
        png::ColorType::Rgba => {
            let mut rgb = Vec::with_capacity(
                frame_slice
                    .len()
                    .checked_div(4)
                    .unwrap_or(0)
                    .saturating_mul(3),
            );
            for &[red, green, blue, _] in frame_slice.as_chunks::<4>().0 {
                rgb.push(red);
                rgb.push(green);
                rgb.push(blue);
            }
            rgb
        }
        png::ColorType::Grayscale => {
            let mut rgb = Vec::with_capacity(frame_slice.len().saturating_mul(3));
            for &luma in frame_slice {
                rgb.push(luma);
                rgb.push(luma);
                rgb.push(luma);
            }
            rgb
        }
        other => {
            return Err(SnapcompactError::PngDecode(format!(
                "unsupported decoded PNG color type: {other:?}"
            )));
        }
    };

    Ok(DecodedPng {
        width: frame_info.width,
        height: frame_info.height,
        rgb_pixels,
    })
}
