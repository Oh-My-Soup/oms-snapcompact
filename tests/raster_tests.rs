//! Behavior-named integration tests for `oms_snapcompact::raster` (`CS-36`, `CS-37`, `CS-55`,
//! `CS-84`).

use std::collections::BTreeMap;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use oms_contracts::BlobRef;
use oms_snapcompact::{
    SnapRedactor, SnapRedactorConfig, SnapcompactError,
    raster::{
        BitmapFont, DEFAULT_BYTE_BUDGET, DIM_OFF, DIM_ON, GlyphBitmap, InkVariant,
        MAX_FONT_GLYPH_DIM, MAX_FRAME_DIM, MAX_FRAMES, MIN_FRAME_HEIGHT, NEWLINE_GLYPH,
        SnapFramePlanSlice, SnapRasterConfig, SnapShapePreset, decode_png_rgb,
        estimate_frame_count, measure_untruncated_frame_count, render_plan_frames,
        render_snapcompact_png, render_text_frames,
    },
};

#[test]
fn redact_before_rasterize_eliminates_secret_pixels_from_rendered_png() {
    let custom_secret = "CUSTOM_VAULT_SECRET_XYZ987";
    let api_token = "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz1234";
    let input_with_secrets = format!("header {api_token} mid {custom_secret} trailer");
    let pre_redacted_text = "header [REDACTED] mid [REDACTED] trailer";

    let strict_redactor = SnapRedactor::with_literals(&[custom_secret]).unwrap();
    let passthrough_redactor = SnapRedactor::new(&SnapRedactorConfig {
        literal_rules: Vec::new(),
        enable_builtin_detectors: false,
        ..SnapRedactorConfig::default()
    })
    .unwrap();

    let font = BitmapFont::builtin();
    let cfg = SnapRasterConfig {
        frame_size: 256,
        cell_width: 8,
        cell_height: 16,
        ..SnapRasterConfig::default()
    };

    let redacted_frame =
        render_snapcompact_png(&input_with_secrets, &cfg, &font, &strict_redactor).unwrap();
    let expected_frame =
        render_snapcompact_png(pre_redacted_text, &cfg, &font, &passthrough_redactor).unwrap();
    let leaked_baseline =
        render_snapcompact_png(&input_with_secrets, &cfg, &font, &passthrough_redactor).unwrap();

    assert!(redacted_frame.redaction_applied);
    assert_eq!(redacted_frame.png_bytes, expected_frame.png_bytes);
    assert_eq!(redacted_frame.png_base64, expected_frame.png_base64);
    assert_ne!(redacted_frame.png_bytes, leaked_baseline.png_bytes);

    let decoded_redacted = decode_png_rgb(&redacted_frame.png_bytes).unwrap();
    let decoded_expected = decode_png_rgb(&expected_frame.png_bytes).unwrap();
    let decoded_baseline = decode_png_rgb(&leaked_baseline.png_bytes).unwrap();
    assert_eq!(decoded_redacted, decoded_expected);
    assert_ne!(decoded_redacted.rgb_pixels, decoded_baseline.rgb_pixels);
}

#[test]
fn png_header_ihdr_dimensions_and_pixel_roundtrip_match_rendered_grid() {
    let font = BitmapFont::builtin();
    let redactor = SnapRedactor::default_strict().unwrap();
    let cfg = SnapRasterConfig {
        frame_size: 128,
        cell_width: 8,
        cell_height: 16,
        line_repeat: 2,
        variant: InkVariant::BlackAndWhite,
        normalize_input: false,
        ..SnapRasterConfig::default()
    };

    let sample = format!("{NEWLINE_GLYPH}{DIM_ON}A{DIM_OFF}b");
    let frame = render_snapcompact_png(&sample, &cfg, &font, &redactor).unwrap();

    assert_eq!(frame.width, 128);
    assert_eq!(frame.height, MIN_FRAME_HEIGHT);
    assert_eq!(frame.cols, 16);
    assert_eq!(frame.rows, 4);
    assert_eq!(frame.chars_rendered, 3);
    assert!(!frame.redaction_applied);

    // Verify canonical PNG signature, IHDR chunk, dimensions, and indexed color type (3).
    assert_eq!(
        &frame.png_bytes[0..8],
        &[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
    );
    assert_eq!(&frame.png_bytes[12..16], b"IHDR");
    assert_eq!(
        u32::from_be_bytes([
            frame.png_bytes[16],
            frame.png_bytes[17],
            frame.png_bytes[18],
            frame.png_bytes[19]
        ]),
        128
    );
    assert_eq!(
        u32::from_be_bytes([
            frame.png_bytes[20],
            frame.png_bytes[21],
            frame.png_bytes[22],
            frame.png_bytes[23]
        ]),
        64
    );
    assert_eq!(frame.png_bytes[25], 3);

    // Base64 roundtrip and SHA-256 BlobRef verification.
    let decoded_b64 = BASE64_STANDARD.decode(&frame.png_base64).unwrap();
    assert_eq!(decoded_b64, frame.png_bytes);
    let blob_ref = BlobRef::from_sha256_digest(&frame.content_digest());
    assert!(blob_ref.verify_sha256_bytes(&frame.png_bytes).is_ok());

    // Pixel roundtrip checks: full-block solid black, repeated pale-yellow band, white padding.
    let img = decode_png_rgb(&frame.png_bytes).unwrap();
    assert_eq!(img.width, 128);
    assert_eq!(img.height, 64);
    assert_eq!(img.pixel_rgb(0, 0), Some([0, 0, 0]));
    assert_eq!(img.pixel_rgb(7, 31), Some([0, 0, 0]));
    assert_eq!(img.pixel_rgb(40, 20), Some([255, 247, 194]));
    assert_eq!(img.pixel_rgb(40, 40), Some([255, 255, 255]));
    let has_dim_gray_a =
        (0..16).any(|row| (8..16).any(|col| img.pixel_rgb(col, row) == Some([128, 128, 128])));
    let has_black_b =
        (0..16).any(|row| (16..24).any(|col| img.pixel_rgb(col, row) == Some([0, 0, 0])));
    assert!(has_dim_gray_a);
    assert!(has_black_b);

    // Height hugs used rows above the 64px floor.
    let five_rows = "A".repeat(16 * 5);
    let taller_cfg = SnapRasterConfig {
        line_repeat: 1,
        ..cfg
    };
    let taller = render_snapcompact_png(&five_rows, &taller_cfg, &font, &redactor).unwrap();
    assert_eq!(taller.height, 80);
}

#[test]
fn dimension_frame_cell_and_byte_caps_fail_closed_before_allocation() {
    let font = BitmapFont::builtin();
    let redactor = SnapRedactor::default_strict().unwrap();

    let oversized_dim = SnapRasterConfig {
        frame_size: MAX_FRAME_DIM + 1,
        ..SnapRasterConfig::default()
    };
    assert!(matches!(
        render_snapcompact_png("hello", &oversized_dim, &font, &redactor),
        Err(SnapcompactError::DimensionLimitExceeded { .. })
    ));

    let too_small_dim = SnapRasterConfig {
        frame_size: MIN_FRAME_HEIGHT - 1,
        ..SnapRasterConfig::default()
    };
    assert!(matches!(
        render_snapcompact_png("hello", &too_small_dim, &font, &redactor),
        Err(SnapcompactError::InvalidConfig {
            field: "frame_size",
            ..
        })
    ));

    let too_many_cells = SnapRasterConfig {
        frame_size: MAX_FRAME_DIM,
        cell_width: 2,
        cell_height: 2,
        ..SnapRasterConfig::default()
    };
    assert!(matches!(
        render_snapcompact_png("hello", &too_many_cells, &font, &redactor),
        Err(SnapcompactError::CellLimitExceeded { .. })
    ));

    let bad_columns = SnapRasterConfig {
        columns: 3,
        ..SnapRasterConfig::default()
    };
    assert!(matches!(
        render_snapcompact_png("hello", &bad_columns, &font, &redactor),
        Err(SnapcompactError::InvalidConfig {
            field: "columns",
            ..
        })
    ));

    let tiny_byte_budget = SnapRasterConfig {
        frame_size: 128,
        max_frame_bytes: 16,
        ..SnapRasterConfig::default()
    };
    assert!(matches!(
        render_snapcompact_png("hello world", &tiny_byte_budget, &font, &redactor),
        Err(SnapcompactError::ByteBudgetExceeded { .. })
    ));

    let over_max_frames = SnapRasterConfig {
        max_frames: MAX_FRAMES + 1,
        ..SnapRasterConfig::default()
    };
    assert!(matches!(
        over_max_frames.validate(),
        Err(SnapcompactError::FrameLimitExceeded { .. })
    ));

    let over_max_bytes = SnapRasterConfig {
        max_total_bytes: DEFAULT_BYTE_BUDGET + 1,
        ..SnapRasterConfig::default()
    };
    assert!(matches!(
        over_max_bytes.validate(),
        Err(SnapcompactError::ByteBudgetExceeded { .. })
    ));

    let slice = SnapFramePlanSlice {
        frame_index: 0,
        text: "slice".to_owned(),
        config: SnapRasterConfig {
            frame_size: 64,
            cell_width: 8,
            cell_height: 16,
            ..SnapRasterConfig::default()
        },
    };
    let too_many_slices = vec![slice; MAX_FRAMES + 1];
    assert!(matches!(
        render_plan_frames(
            &too_many_slices,
            &font,
            &redactor,
            MAX_FRAMES,
            DEFAULT_BYTE_BUDGET
        ),
        Err(SnapcompactError::FrameLimitExceeded { .. })
    ));
}

#[test]
fn doc_columns_sentence_hues_stopword_dim_and_plan_frames_render_deterministically() {
    let font = BitmapFont::builtin();
    let redactor = SnapRedactor::with_literals(&["PLAN_TOP_SECRET_9911"]).unwrap();

    let doc_cfg = SnapRasterConfig {
        frame_size: 256,
        stopword_dim: true,
        ..SnapRasterConfig::for_preset(SnapShapePreset::Doc8x16Sent)
    };
    let prose =
        "The first sentence ends here. Another sentence checks 漢字 wide cells! Third check.";
    let frame_a = render_snapcompact_png(prose, &doc_cfg, &font, &redactor).unwrap();
    let frame_b = render_snapcompact_png(prose, &doc_cfg, &font, &redactor).unwrap();
    assert_eq!(frame_a.png_bytes, frame_b.png_bytes);

    let decoded = decode_png_rgb(&frame_a.png_bytes).unwrap();
    let mut saw_red = false;
    let mut saw_amber = false;
    let mut saw_dim = false;
    for row in 0..decoded.height {
        for col in 0..decoded.width {
            match decoded.pixel_rgb(col, row) {
                Some([109, 2, 2]) => saw_red = true,
                Some([109, 53, 2]) => saw_amber = true,
                Some([128, 128, 128]) => saw_dim = true,
                _ => {}
            }
        }
    }
    assert!(saw_red);
    assert!(saw_amber);
    assert!(saw_dim);

    // Multi-slice foveated plan rendering with per-slice redaction.
    let head_cfg = SnapRasterConfig {
        frame_size: 192,
        ..SnapRasterConfig::for_preset(SnapShapePreset::Anthropic11x16Bw)
    };
    let dense_cfg = SnapRasterConfig {
        frame_size: 192,
        ..SnapRasterConfig::for_preset(SnapShapePreset::Dense8x16Bw)
    };
    let slices = vec![
        SnapFramePlanSlice {
            frame_index: 0,
            text: "Head frame with PLAN_TOP_SECRET_9911 redacted".to_owned(),
            config: head_cfg.clone(),
        },
        SnapFramePlanSlice {
            frame_index: 1,
            text: "Dense middle frame with metrics 14.2ms and 99% pass".to_owned(),
            config: dense_cfg,
        },
        SnapFramePlanSlice {
            frame_index: 2,
            text: "Tail frame closest to live turn".to_owned(),
            config: head_cfg,
        },
    ];
    let rendered = render_plan_frames(&slices, &font, &redactor, 8, DEFAULT_BYTE_BUDGET).unwrap();
    assert_eq!(rendered.len(), 3);
    assert!(rendered[0].redaction_applied);
    assert!(!rendered[1].redaction_applied);
    assert_eq!(rendered[0].frame_index, 0);
    assert_eq!(rendered[1].frame_index, 1);
    assert_eq!(rendered[2].frame_index, 2);

    // Multi-frame pagination helper produces multiple bounded frames.
    let long_text = "alpha beta gamma delta ".repeat(60);
    let paginated = render_text_frames(
        &long_text,
        &SnapRasterConfig {
            frame_size: 96,
            cell_width: 8,
            cell_height: 16,
            max_frames: 4,
            ..SnapRasterConfig::default()
        },
        &font,
        &redactor,
    )
    .unwrap();
    assert!(paginated.len() >= 2 && paginated.len() <= 4);
}

#[test]
fn custom_bitmap_font_overrides_glyph_and_rejects_out_of_range_dimensions() {
    let oversized_dim = u8::try_from(MAX_FONT_GLYPH_DIM + 1).unwrap();
    assert!(GlyphBitmap::new(oversized_dim, 7, vec![0; 7]).is_err());
    assert!(GlyphBitmap::new(5, 7, vec![0; 6]).is_err());

    let solid_glyph = GlyphBitmap::new(5, 7, vec![0b11111; 7]).unwrap();
    let custom_font = BitmapFont::builtin()
        .with_glyph('A', solid_glyph.clone())
        .unwrap();
    assert_eq!(custom_font.glyph_for('A'), &solid_glyph);

    let redactor = SnapRedactor::default_strict().unwrap();
    let cfg = SnapRasterConfig {
        frame_size: 64,
        cell_width: 8,
        cell_height: 16,
        ..SnapRasterConfig::default()
    };
    let default_png = render_snapcompact_png("A", &cfg, &BitmapFont::builtin(), &redactor).unwrap();
    let custom_png = render_snapcompact_png("A", &cfg, &custom_font, &redactor).unwrap();
    assert_ne!(default_png.png_bytes, custom_png.png_bytes);

    let from_map = BitmapFont::from_glyphs(
        "tiny",
        5,
        7,
        solid_glyph.clone(),
        BTreeMap::from([('Z', solid_glyph)]),
    )
    .unwrap();
    assert_eq!(from_map.name(), "tiny");
    assert_eq!(from_map.glyph_count(), 1);
}

#[test]
fn ansi_wrapped_secrets_and_injected_dim_markers_never_leak_into_rasterized_png() {
    let font = BitmapFont::builtin();
    let strict = SnapRedactor::default_strict().unwrap();
    let passthrough = SnapRedactor::new(&SnapRedactorConfig {
        literal_rules: Vec::new(),
        enable_builtin_detectors: false,
        ..SnapRedactorConfig::default()
    })
    .unwrap();
    let cfg = SnapRasterConfig {
        frame_size: 256,
        cell_width: 8,
        cell_height: 16,
        normalize_input: true,
        ..SnapRasterConfig::default()
    };

    // ANSI SGR prefix AND mid-token ANSI split must both redact to exact `[REDACTED]` pixels.
    let ansi_prefixed = "\x1b[31msk-proj-AbCdEfGhIjKlMnOpQrStUvWx\x1b[0m";
    let ansi_split = "sk-proj-\x1b[31mAbCdEfGhIjKlMnOpQrStUvWx\x1b[0m";
    let expected = render_snapcompact_png("[REDACTED]", &cfg, &font, &passthrough).unwrap();
    let rendered_prefixed = render_snapcompact_png(ansi_prefixed, &cfg, &font, &strict).unwrap();
    let rendered_split = render_snapcompact_png(ansi_split, &cfg, &font, &strict).unwrap();

    assert!(rendered_prefixed.redaction_applied);
    assert!(rendered_split.redaction_applied);
    assert_eq!(rendered_prefixed.png_bytes, expected.png_bytes);
    assert_eq!(rendered_split.png_bytes, expected.png_bytes);

    // Untrusted DIM_ON/DIM_OFF markers must be stripped during normalization so untrusted input
    // cannot forge dim gray ink pixels.
    let forged = format!("{DIM_ON}FORGED_DIM{DIM_OFF}");
    let normalized_frame = render_snapcompact_png(&forged, &cfg, &font, &strict).unwrap();
    let decoded = decode_png_rgb(&normalized_frame.png_bytes).unwrap();
    let saw_dim_gray = (0..decoded.height).any(|row| {
        (0..decoded.width).any(|col| decoded.pixel_rgb(col, row) == Some([128, 128, 128]))
    });
    assert!(!saw_dim_gray);
}

#[test]
fn decode_png_rgb_enforces_input_ceiling_and_ancillary_chunk_memory_limits() {
    let oversized_input = vec![0u8; 10 * 1024 * 1024];
    assert!(matches!(
        decode_png_rgb(&oversized_input),
        Err(SnapcompactError::ByteBudgetExceeded { .. })
    ));

    // Craft a tiny 1x1 PNG carrying a 512 KiB eXIf ancillary chunk (well under the 9.83 MiB input
    // cap and default 64 MiB png::Limits) that must fail closed inside `read_info()` under our
    // tight internal `png::Limits`.
    let mut exif_bomb_png = Vec::new();
    {
        let mut info = png::Info::with_size(1, 1);
        info.color_type = png::ColorType::Rgb;
        info.bit_depth = png::BitDepth::Eight;
        info.exif_metadata = Some(std::borrow::Cow::Owned(vec![0x42; 512 * 1024]));
        let encoder = png::Encoder::with_info(&mut exif_bomb_png, info).unwrap();
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[255, 255, 255]).unwrap();
        writer.finish().unwrap();
    }
    assert!(matches!(
        decode_png_rgb(&exif_bomb_png),
        Err(SnapcompactError::PngDecode(_))
    ));

    // A tiny 1x1 PNG carrying a 12 MiB compressed iCCP chunk (~12 KiB on wire) must be skipped
    // without decompressing the ICC profile (`set_ignore_iccp_chunk(true)`).
    let mut iccp_bomb_png = Vec::new();
    {
        let mut info = png::Info::with_size(1, 1);
        info.color_type = png::ColorType::Rgb;
        info.bit_depth = png::BitDepth::Eight;
        info.icc_profile = Some(std::borrow::Cow::Owned(vec![b'A'; 12 * 1024 * 1024]));
        let encoder = png::Encoder::with_info(&mut iccp_bomb_png, info).unwrap();
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[255, 255, 255]).unwrap();
        writer.finish().unwrap();
    }
    assert!(iccp_bomb_png.len() < 128 * 1024);
    let decoded_iccp = decode_png_rgb(&iccp_bomb_png).unwrap();
    assert_eq!(decoded_iccp.pixel_rgb(0, 0), Some([255, 255, 255]));

    // Oversized IHDR dimensions must be rejected at `read_header_info()` before `read_info()`.
    let mut oversized_dim_png = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut oversized_dim_png, MAX_FRAME_DIM + 1, 1);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        let row = vec![0u8; usize::try_from(MAX_FRAME_DIM + 1).unwrap()];
        writer.write_image_data(&row).unwrap();
        writer.finish().unwrap();
    }
    assert!(matches!(
        decode_png_rgb(&oversized_dim_png),
        Err(SnapcompactError::DimensionLimitExceeded {
            dimension: "width",
            ..
        })
    ));
}

#[test]
fn two_column_single_frame_wraps_text_when_normalize_input_is_disabled() {
    let font = BitmapFont::builtin();
    let redactor = SnapRedactor::default_strict().unwrap();

    // 256px / 8x16 -> 32 cols, gutter = 3, doc_col_w = 14, rows = 16 (capacity = 448 cells).
    let cfg = SnapRasterConfig {
        frame_size: 256,
        normalize_input: false,
        ..SnapRasterConfig::for_preset(SnapShapePreset::Doc8x16Bw)
    };

    // Prose with no newlines and far longer than one 14-cell column must wrap instead of dropping
    // every character after column 14, matching the multi-frame path bit-for-bit.
    let prose = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega";
    let single = render_snapcompact_png(prose, &cfg, &font, &redactor).unwrap();
    let multi = render_text_frames(prose, &cfg, &font, &redactor).unwrap();
    assert_eq!(multi.len(), 1);
    assert_eq!(single.cols, 14);
    assert_eq!(single.png_bytes, multi[0].png_bytes);
    assert_eq!(single.chars_rendered, multi[0].chars_rendered);
    assert!(single.chars_rendered > single.cols * 6);
    assert!(single.height > MIN_FRAME_HEIGHT);

    // Continuous 300-character token (exceeds 14 * 16 = 224 cells in the left column) must wrap
    // across all rows of column 1 and continue into column 2 with zero characters dropped.
    let continuous = "A".repeat(300);
    let wrapped = render_snapcompact_png(&continuous, &cfg, &font, &redactor).unwrap();
    let wrapped_multi = render_text_frames(&continuous, &cfg, &font, &redactor).unwrap();
    assert_eq!(wrapped_multi.len(), 1);
    assert_eq!(wrapped.chars_rendered, 300);
    assert_eq!(wrapped.png_bytes, wrapped_multi[0].png_bytes);
    assert_eq!(wrapped.height, 256);

    let decoded = decode_png_rgb(&wrapped.png_bytes).unwrap();
    let left_col_has_ink = (0..decoded.height)
        .any(|row| (0..14 * 8).any(|col| decoded.pixel_rgb(col, row) == Some([0, 0, 0])));
    let gutter_all_white = (0..decoded.height).all(|row| {
        (14 * 8..17 * 8).all(|col| decoded.pixel_rgb(col, row) == Some([255, 255, 255]))
    });
    let right_col_has_ink = (0..decoded.height)
        .any(|row| (17 * 8..31 * 8).any(|col| decoded.pixel_rgb(col, row) == Some([0, 0, 0])));
    assert!(left_col_has_ink);
    assert!(gutter_all_white);
    assert!(right_col_has_ink);

    // Wide CJK glyphs with normalize_input disabled must also wrap without dropping cells.
    let cjk = "\u{6F22}".repeat(30);
    let cjk_single = render_snapcompact_png(&cjk, &cfg, &font, &redactor).unwrap();
    let cjk_multi = render_text_frames(&cjk, &cfg, &font, &redactor).unwrap();
    assert_eq!(cjk_multi.len(), 1);
    assert_eq!(cjk_single.chars_rendered, 30);
    assert_eq!(cjk_single.png_bytes, cjk_multi[0].png_bytes);

    // Planned single-frame slices share the same wrapping behavior.
    let planned = render_plan_frames(
        &[SnapFramePlanSlice {
            frame_index: 0,
            text: continuous,
            config: cfg,
        }],
        &font,
        &redactor,
        4,
        DEFAULT_BYTE_BUDGET,
    )
    .unwrap();
    assert_eq!(planned.len(), 1);
    assert_eq!(planned[0].chars_rendered, 300);
    assert_eq!(planned[0].png_bytes, wrapped.png_bytes);
}

#[test]
fn two_column_raw_mode_preserves_spaces_tabs_indentation_and_blank_lines_while_wrapping() {
    let font = BitmapFont::builtin();
    let redactor = SnapRedactor::default_strict().unwrap();

    // 256px / 8x16 -> 32 cols, gutter = 3, doc_col_w = 14, rows = 16 (32 lines/page).
    let raw_cfg = SnapRasterConfig {
        frame_size: 256,
        normalize_input: false,
        ..SnapRasterConfig::for_preset(SnapShapePreset::Doc8x16Bw)
    };
    let normalized_cfg = SnapRasterConfig {
        normalize_input: true,
        ..raw_cfg.clone()
    };

    let cell_has_color =
        |img: &oms_snapcompact::raster::DecodedPng, col: u32, row: u32, rgb: [u8; 3]| -> bool {
            (row * 16..(row + 1) * 16)
                .any(|py| (col * 8..(col + 1) * 8).any(|px| img.pixel_rgb(px, py) == Some(rgb)))
        };
    let region_all_white = |img: &oms_snapcompact::raster::DecodedPng,
                            col_range: std::ops::Range<u32>,
                            row_range: std::ops::Range<u32>|
     -> bool {
        row_range.clone().all(|row| {
            (row * 16..(row + 1) * 16).all(|py| {
                (col_range.start * 8..col_range.end * 8)
                    .all(|px| img.pixel_rgb(px, py) == Some([255, 255, 255]))
            })
        })
    };

    // Leading spaces, leading tabs, consecutive blank lines, and internal spaces/tabs must all be
    // preserved verbatim in raw two-column mode rather than collapsed by `split_whitespace`.
    let structured = "    lead\n\t\ttabbed\n\n\na   b\t\tc\n\n\nend";
    let single = render_snapcompact_png(structured, &raw_cfg, &font, &redactor).unwrap();
    let multi = render_text_frames(structured, &raw_cfg, &font, &redactor).unwrap();
    let planned = render_plan_frames(
        &[SnapFramePlanSlice {
            frame_index: 0,
            text: structured.to_owned(),
            config: raw_cfg.clone(),
        }],
        &font,
        &redactor,
        4,
        DEFAULT_BYTE_BUDGET,
    )
    .unwrap();
    assert_eq!(multi.len(), 1);
    assert_eq!(planned.len(), 1);
    assert_eq!(single.png_bytes, multi[0].png_bytes);
    assert_eq!(single.png_bytes, planned[0].png_bytes);
    // 8 physical lines (rows 0..=7) * 16px = 128px height.
    assert_eq!(single.height, 8 * 16);
    assert_eq!(
        single.chars_rendered,
        structured.chars().filter(|&ch| ch != '\n').count()
    );

    let decoded = decode_png_rgb(&single.png_bytes).unwrap();
    // Row 0: "    lead" -> cols 0..4 white, col 4 has 'l'.
    assert!(region_all_white(&decoded, 0..4, 0..1));
    assert!(cell_has_color(&decoded, 4, 0, [0, 0, 0]));
    // Row 1: "\t\ttabbed" -> cols 0..2 white, col 2 has 't'.
    assert!(region_all_white(&decoded, 0..2, 1..2));
    assert!(cell_has_color(&decoded, 2, 1, [0, 0, 0]));
    // Rows 2..4: two blank lines completely white.
    assert!(region_all_white(&decoded, 0..14, 2..4));
    // Row 4: "a   b\t\tc" -> 'a' at 0, 3 spaces at 1..4, 'b' at 4, 2 tabs at 5..7, 'c' at 7.
    assert!(cell_has_color(&decoded, 0, 4, [0, 0, 0]));
    assert!(region_all_white(&decoded, 1..4, 4..5));
    assert!(cell_has_color(&decoded, 4, 4, [0, 0, 0]));
    assert!(region_all_white(&decoded, 5..7, 4..5));
    assert!(cell_has_color(&decoded, 7, 4, [0, 0, 0]));
    // Rows 5..7: two blank lines completely white.
    assert!(region_all_white(&decoded, 0..14, 5..7));
    // Row 7: "end" starts at col 0.
    assert!(cell_has_color(&decoded, 0, 7, [0, 0, 0]));

    // Contrast against normalized mode and collapsed whitespace: pixels must differ.
    let normalized_frame =
        render_snapcompact_png(structured, &normalized_cfg, &font, &redactor).unwrap();
    let collapsed_frame =
        render_snapcompact_png("lead tabbed a b c end", &raw_cfg, &font, &redactor).unwrap();
    assert_ne!(single.png_bytes, normalized_frame.png_bytes);
    assert_ne!(single.png_bytes, collapsed_frame.png_bytes);

    // CRLF blank lines preserve the exact same layout as LF blank lines without stray `\r` cells.
    let lf_blank = render_snapcompact_png("top\n\nbottom", &raw_cfg, &font, &redactor).unwrap();
    let crlf_blank =
        render_snapcompact_png("top\r\n\r\nbottom", &raw_cfg, &font, &redactor).unwrap();
    assert_eq!(lf_blank.png_bytes, crlf_blank.png_bytes);

    // Long indented line exceeding doc_col_w (4 spaces + 25 'X's = 29 cells across 3 rows) wraps
    // cleanly while preserving leading indentation on row 0 and dropping zero characters.
    let long_indented = format!("    {}", "X".repeat(25));
    let long_frame = render_snapcompact_png(&long_indented, &raw_cfg, &font, &redactor).unwrap();
    let long_multi = render_text_frames(&long_indented, &raw_cfg, &font, &redactor).unwrap();
    assert_eq!(long_multi.len(), 1);
    assert_eq!(long_frame.png_bytes, long_multi[0].png_bytes);
    assert_eq!(long_frame.chars_rendered, 29);
    let long_img = decode_png_rgb(&long_frame.png_bytes).unwrap();
    assert!(region_all_white(&long_img, 0..4, 0..1));
    assert!(cell_has_color(&long_img, 4, 0, [0, 0, 0]));
    assert!(cell_has_color(&long_img, 13, 0, [0, 0, 0]));
    assert!(cell_has_color(&long_img, 0, 1, [0, 0, 0]));
    assert!(cell_has_color(&long_img, 13, 1, [0, 0, 0]));
    assert!(cell_has_color(&long_img, 0, 2, [0, 0, 0]));
    assert!(region_all_white(&long_img, 1..14, 2..3));

    // Trailing spaces that cross the column boundary occupy a blank continuation row before the
    // explicit newline, so the following glyph lands one row lower than it does without them.
    let trailing = "ABCDEFGHIJKLMN  \nZ";
    let trailing_frame = render_snapcompact_png(trailing, &raw_cfg, &font, &redactor).unwrap();
    let trailing_multi = render_text_frames(trailing, &raw_cfg, &font, &redactor).unwrap();
    assert_eq!(trailing_multi.len(), 1);
    assert_eq!(trailing_frame.png_bytes, trailing_multi[0].png_bytes);
    assert_eq!(trailing_frame.chars_rendered, 17);
    let trailing_img = decode_png_rgb(&trailing_frame.png_bytes).unwrap();
    assert!(region_all_white(&trailing_img, 0..14, 1..2));
    assert!(cell_has_color(&trailing_img, 0, 2, [0, 0, 0]));

    let without_trailing =
        render_snapcompact_png("ABCDEFGHIJKLMN\nZ", &raw_cfg, &font, &redactor).unwrap();
    assert_ne!(trailing_frame.png_bytes, without_trailing.png_bytes);

    // Spilling indented lines into column 2 keeps the gutter white and preserves column 2 indent.
    let two_col_lines = (0..20)
        .map(|idx| {
            if idx % 5 == 2 {
                String::new()
            } else {
                format!("  row{idx:02}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let spill = render_snapcompact_png(&two_col_lines, &raw_cfg, &font, &redactor).unwrap();
    let spill_img = decode_png_rgb(&spill.png_bytes).unwrap();
    assert_eq!(spill.height, 256);
    // Gutter columns 14..17 stay all white across full frame height.
    assert!(region_all_white(&spill_img, 14..17, 0..16));
    // Line 16 ("  row16") starts at row 0 of column 2 (cell col 17..19 white, col 19 has 'r').
    assert!(region_all_white(&spill_img, 17..19, 0..1));
    assert!(cell_has_color(&spill_img, 19, 0, [0, 0, 0]));

    // Multi-page raw two-column text agrees across render_text_frames, estimate_frame_count, and
    // measure_untruncated_frame_count while keeping page 0 identical to render_snapcompact_png.
    let small_raw_cfg = SnapRasterConfig {
        frame_size: 128,
        normalize_input: false,
        ..SnapRasterConfig::for_preset(SnapShapePreset::Doc8x16Bw)
    };
    let multi_page_raw = (0..20)
        .map(|idx| {
            if idx % 4 == 1 {
                String::new()
            } else {
                format!("  r{idx:02}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let pages = render_text_frames(&multi_page_raw, &small_raw_cfg, &font, &redactor).unwrap();
    let page0_single =
        render_snapcompact_png(&multi_page_raw, &small_raw_cfg, &font, &redactor).unwrap();
    assert_eq!(pages.len(), 2);
    assert_eq!(pages[0].png_bytes, page0_single.png_bytes);
    assert_eq!(
        estimate_frame_count(&multi_page_raw, &small_raw_cfg, &redactor).unwrap(),
        2
    );
    assert_eq!(
        measure_untruncated_frame_count(&multi_page_raw, &small_raw_cfg, &redactor, 2).unwrap(),
        Some(2)
    );
    assert_eq!(
        measure_untruncated_frame_count(&multi_page_raw, &small_raw_cfg, &redactor, 1).unwrap(),
        None
    );

    // Stopword dimming with normalize_input = false preserves indentation/tabs/blank lines while
    // still dimming standalone stopwords in gray ink.
    let dim_raw_cfg = SnapRasterConfig {
        stopword_dim: true,
        ..raw_cfg
    };
    let dim_text = "  the   cat\n\n\t\tand  dog";
    let dim_frame = render_snapcompact_png(dim_text, &dim_raw_cfg, &font, &redactor).unwrap();
    let dim_img = decode_png_rgb(&dim_frame.png_bytes).unwrap();
    assert!(region_all_white(&dim_img, 0..2, 0..1));
    assert!(cell_has_color(&dim_img, 2, 0, [128, 128, 128]));
    assert!(region_all_white(&dim_img, 5..8, 0..1));
    assert!(cell_has_color(&dim_img, 8, 0, [0, 0, 0]));
    assert!(region_all_white(&dim_img, 0..14, 1..2));
    assert!(region_all_white(&dim_img, 0..2, 2..3));
    assert!(cell_has_color(&dim_img, 2, 2, [128, 128, 128]));
    assert!(region_all_white(&dim_img, 5..7, 2..3));
    assert!(cell_has_color(&dim_img, 7, 2, [0, 0, 0]));
}

#[test]
fn two_column_raw_mode_handles_standalone_cr_empty_input_cjk_boundaries_and_narrow_columns() {
    let font = BitmapFont::builtin();
    let redactor = SnapRedactor::default_strict().unwrap();

    // 256px / 8x16 -> 32 cols, gutter = 3, doc_col_w = 14, rows = 16.
    let raw_cfg = SnapRasterConfig {
        frame_size: 256,
        normalize_input: false,
        ..SnapRasterConfig::for_preset(SnapShapePreset::Doc8x16Bw)
    };

    let cell_has_black =
        |img: &oms_snapcompact::raster::DecodedPng, cell_w: u32, col: u32, row: u32| -> bool {
            (row * 16..(row + 1) * 16).any(|py| {
                (col * cell_w..(col + 1) * cell_w)
                    .any(|px| img.pixel_rgb(px, py) == Some([0, 0, 0]))
            })
        };
    let cell_all_white =
        |img: &oms_snapcompact::raster::DecodedPng, cell_w: u32, col: u32, row: u32| -> bool {
            (row * 16..(row + 1) * 16).all(|py| {
                (col * cell_w..(col + 1) * cell_w)
                    .all(|px| img.pixel_rgb(px, py) == Some([255, 255, 255]))
            })
        };

    // Standalone CR (`\r`), `\r`-only lines, and mixed `\r\r\n` match LF semantics identically
    // with zero stray `\r` control chars leaked into `chars_rendered`.
    let lf_two_breaks =
        render_snapcompact_png("top\n\nbottom", &raw_cfg, &font, &redactor).unwrap();
    let cr_two_breaks =
        render_snapcompact_png("top\r\rbottom", &raw_cfg, &font, &redactor).unwrap();
    assert_eq!(cr_two_breaks.png_bytes, lf_two_breaks.png_bytes);
    assert_eq!(cr_two_breaks.chars_rendered, 9);

    let single_lf = render_snapcompact_png("\n", &raw_cfg, &font, &redactor).unwrap();
    let single_cr = render_snapcompact_png("\r", &raw_cfg, &font, &redactor).unwrap();
    let single_crlf = render_snapcompact_png("\r\n", &raw_cfg, &font, &redactor).unwrap();
    assert_eq!(single_cr.png_bytes, single_lf.png_bytes);
    assert_eq!(single_crlf.png_bytes, single_lf.png_bytes);
    assert_eq!(single_cr.chars_rendered, 0);

    let double_lf = render_snapcompact_png("\n\n", &raw_cfg, &font, &redactor).unwrap();
    let double_cr = render_snapcompact_png("\r\r", &raw_cfg, &font, &redactor).unwrap();
    assert_eq!(double_cr.png_bytes, double_lf.png_bytes);
    assert_eq!(double_cr.chars_rendered, 0);

    let mixed_lf = render_snapcompact_png("a\n\nb", &raw_cfg, &font, &redactor).unwrap();
    let mixed_cr_crlf = render_snapcompact_png("a\r\r\nb", &raw_cfg, &font, &redactor).unwrap();
    assert_eq!(mixed_cr_crlf.png_bytes, mixed_lf.png_bytes);
    assert_eq!(mixed_cr_crlf.chars_rendered, 2);

    let pair_lf = render_snapcompact_png("a\nb", &raw_cfg, &font, &redactor).unwrap();
    let pair_cr = render_snapcompact_png("a\rb", &raw_cfg, &font, &redactor).unwrap();
    assert_eq!(pair_cr.png_bytes, pair_lf.png_bytes);
    assert_eq!(pair_cr.chars_rendered, 2);

    // Empty input in raw two-column mode stays empty and consistent across all entry points.
    let empty_single = render_snapcompact_png("", &raw_cfg, &font, &redactor).unwrap();
    assert_eq!(empty_single.chars_rendered, 0);
    assert_eq!(empty_single.height, MIN_FRAME_HEIGHT);
    assert_eq!(
        render_text_frames("", &raw_cfg, &font, &redactor)
            .unwrap()
            .len(),
        0
    );
    assert_eq!(estimate_frame_count("", &raw_cfg, &redactor).unwrap(), 0);
    assert_eq!(
        measure_untruncated_frame_count("", &raw_cfg, &redactor, 4).unwrap(),
        Some(0)
    );

    // Wide CJK glyph straddling the 14-cell column boundary (both after spaces and inside a word)
    // wraps cleanly onto row 1 without overflowing into the gutter or dropping cells.
    let spaces_then_wide = format!("{}\u{6F22}A", " ".repeat(13));
    let wide_ws_single =
        render_snapcompact_png(&spaces_then_wide, &raw_cfg, &font, &redactor).unwrap();
    let wide_ws_multi = render_text_frames(&spaces_then_wide, &raw_cfg, &font, &redactor).unwrap();
    assert_eq!(wide_ws_multi.len(), 1);
    assert_eq!(wide_ws_single.png_bytes, wide_ws_multi[0].png_bytes);
    assert_eq!(wide_ws_single.chars_rendered, 15);
    let wide_ws_img = decode_png_rgb(&wide_ws_single.png_bytes).unwrap();
    for col in 0..14 {
        assert!(cell_all_white(&wide_ws_img, 8, col, 0));
    }
    assert!(cell_has_black(&wide_ws_img, 8, 0, 1));
    assert!(cell_has_black(&wide_ws_img, 8, 2, 1));

    let word_straddle_wide = "abcdefghijklm\u{6F22}";
    let straddle_single =
        render_snapcompact_png(word_straddle_wide, &raw_cfg, &font, &redactor).unwrap();
    let straddle_multi =
        render_text_frames(word_straddle_wide, &raw_cfg, &font, &redactor).unwrap();
    assert_eq!(straddle_multi.len(), 1);
    assert_eq!(straddle_single.png_bytes, straddle_multi[0].png_bytes);
    assert_eq!(straddle_single.chars_rendered, 14);
    let straddle_img = decode_png_rgb(&straddle_single.png_bytes).unwrap();
    assert!(cell_has_black(&straddle_img, 8, 0, 0));
    assert!(cell_has_black(&straddle_img, 8, 12, 0));
    assert!(cell_all_white(&straddle_img, 8, 13, 0));
    assert!(cell_has_black(&straddle_img, 8, 0, 1));

    // Narrow two-column geometry with `doc_col_w == 1` (`64 / 11 = 5`, `(5 - 3) / 2 = 1`) and
    // `wide_cells = true`: wide CJK glyphs (2 cells > 1) are safely skipped without looping or
    // panicking while narrow characters and physical line slots stay intact.
    let narrow_cfg = SnapRasterConfig {
        frame_size: 64,
        cell_width: 11,
        cell_height: 16,
        wide_cells: true,
        columns: 2,
        normalize_input: false,
        ..SnapRasterConfig::default()
    };
    let narrow_input = "A\u{6F22}B\n\u{6F22}\nC";
    let narrow_single =
        render_snapcompact_png(narrow_input, &narrow_cfg, &font, &redactor).unwrap();
    let narrow_multi = render_text_frames(narrow_input, &narrow_cfg, &font, &redactor).unwrap();
    assert_eq!(narrow_single.cols, 1);
    assert_eq!(narrow_multi.len(), 1);
    assert_eq!(narrow_single.png_bytes, narrow_multi[0].png_bytes);
    assert_eq!(narrow_single.chars_rendered, 3);
    let narrow_img = decode_png_rgb(&narrow_single.png_bytes).unwrap();
    assert!(cell_has_black(&narrow_img, 11, 0, 0));
    assert!(cell_has_black(&narrow_img, 11, 0, 1));
    assert!(cell_all_white(&narrow_img, 11, 0, 2));
    assert!(cell_has_black(&narrow_img, 11, 0, 3));

    let wide_only_narrow =
        render_snapcompact_png("\u{6F22}", &narrow_cfg, &font, &redactor).unwrap();
    assert_eq!(wide_only_narrow.cols, 1);
    assert_eq!(wide_only_narrow.chars_rendered, 0);
}
