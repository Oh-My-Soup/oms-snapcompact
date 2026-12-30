# oms-snapcompact

Standalone opt-in contextual and bitmap compaction crate for
[OMS](https://github.com/Oh-My-Soup/oms-next).

## Subsystems

`oms-snapcompact` provides three pure-Rust subsystems guarded by additive Cargo features
(`snapcompact` and `compaction-contextual`, both enabled by default):

1. **`raster`** (`feature = "snapcompact"`) — Pure-Rust, instance-scoped indexed PNG glyph
   rasterizer:
   - `BitmapFont` and `GlyphBitmap` provide deterministic, zero-global-state glyph rendering
     across printable ASCII and SnapCompact symbols, with optional validated custom glyph atlases.
   - `SnapRasterConfig`, `RenderedSnapFrame`, `render_snapcompact_png`, and `render_plan_frames`
     render normalized text into compact indexed PNG frames supporting row-major grids,
     two-column document layouts, sentence-hue cycling, stopword dimming, line-repeat highlight
     bands, and wide-glyph cell padding.
   - Enforces hard pre-allocation bounds (`MAX_FRAME_DIM = 1568`, `MAX_FRAMES = 80`,
     `DEFAULT_BYTE_BUDGET = 3_000_000`, and bounded cell counts) before allocating pixel buffers.
   - Enforces **redact-before-rasterize** through `oms-redaction-kernel` so secret bytes can never
     be rendered into PNG pixels.
2. **`inline`** (`feature = "snapcompact"`) — Non-mutating per-request inline imaging and token
   savings journaling:
   - `encode_indented_read_brackets` preserves leading tabs and spaces in read tool outputs as
     unambiguous bounded count brackets (`[»2·4]`, `[0]`) while lifting canonical `[path#TAG]`
     snapshot headers back out to crisp text. Encoding and decoding share a 1 MiB cumulative
     indentation ceiling; over-budget read output remains unencoded crisp text.
   - `InlineImagingConfig` and `InlineImageTransform` swap eligible large tool results and
     configured system-prompt sections for pre-redacted PNG frame references without mutating the
     persisted `CanonicalMessage` history, honoring vision gating, error exclusion, exact integer
     savings gates, and stepped provider-cap retractions.
   - `SavingsJournal` and `SavingsEntry` deduplicate savings by `(session_id, tool_call_id)`,
     bound journal entry count and byte size, and persist atomically to owner-private (`0600`)
     files via `oms_platform_user::private::replace_file`.
3. **`smolscan`** (`feature = "compaction-contextual"`) — Contextual cell-marking compaction with
   a deterministic local algorithmic relevance ranker:
   - `SmolscanConfig`, `SmolscanCell`, `SmolscanSelectorPort`, `SmolscanLedger`,
     `LocalRelevanceRanker`, and `compact_with_smolscan` partition earlier transcript turns into
     bounded cells, extract a deterministic session ledger, and assemble budget-capped marked
     transcripts.
   - Enforces Verus-verified `oms-compaction-kernel` exchange-atomic cut boundaries and monotonic
     `compaction_epoch` fencing so `ToolCall`/`ToolResult` pairs and protected spans are never
     split.
   - Runs mandatory **redact-before-summarize** via `oms-redaction-kernel` prior to cell
     construction, selector prompting, and summary assembly, with a pure local algorithmic
     fallback and zero external cloud service dependencies.

## RFC-0001 / RFC-0002 Security Model

- **`#![forbid(unsafe_code)]`**: Zero `unsafe` across the crate (`CS-15`, `CS-64`), zero N-API,
  and zero mutable process-global state (`CS-21`, `CS-22`).
- **Redact-Before-Rasterize & Redact-Before-Summarize (`CS-55`)**: Both rasterization and
  contextual compaction require a `SnapRedactor` backed by
  `oms_redaction_kernel::VerifiedMultiLiteralRedactor` combined with built-in credential pattern
  detectors.
- **Explicit Pre-Allocation Bounds & Checked Arithmetic (`CS-36`, `CS-37`)**:
  `#![warn(clippy::arithmetic_side_effects)]`, hard dimension/pixel/frame/byte/cell/journal caps
  verified prior to buffer allocation.
- **Exchange-Atomic & Epoch-Fenced Compaction (`CS-41`, `R12`)**: Delegates atomic boundary
  validation and stage selection to `oms-compaction-kernel`.
- **Private Atomic Persistence (`CS-49`)**: `SavingsJournal` writes owner-private files atomically
  through `oms_platform_user::private::replace_file` and validates confined paths via
  `oms-platform-fs-safe`.

## Development

Requires Rust `1.100.1` with `oms-contracts`, `oms-engine`, and `oms-platform` checked out
alongside this repository.

```bash
cargo test --all-features
```

## License

[MIT](LICENSE)
