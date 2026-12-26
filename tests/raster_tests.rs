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
        SnapFramePlanSlice, SnapRasterConfig, SnapShapePreset, decode_png_rgb, render_plan_frames,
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
