---
name: haidass-pdf-translate
description: Translate academic PDF papers into layout-preserving mono and bilingual dual PDFs using the offline pure-Rust haidass-pdf-translate engine (DocLayout-YOLO layout detection + formula placeholder protection + CJK subset re-typesetting) paired with the current Agent or a local/intranet LLM.
---

# HAIDASS Local PDF Paper Translation Skill

This skill orchestrates a strictly offline, layout-preserving PDF translation pipeline using `haidass-pdf-translate` (100% pure Rust, zero external dynamic libraries, zero LLM credentials inside the binary).

## Step 0: Locate or Download Engine & ONNX Weights

Look for `haidass-pdf-translate` (or `haidass-pdf-translate.exe` on Windows) and `doclayout_yolo_docstructbench_imgsz1024.onnx` in `~/.haidass/pdf-translate/` (or alongside this skill / on `PATH`).

If either file is missing (or if the local binary is an older `v0.1.0` build without multi-font math fallback — check `"<engine_path>" --version`) and the machine has internet access, pull the verified assets from the official Release (`https://github.com/Haidass/Haidass_rs/releases/tag/pdf-translate-v0.1.1`) and **verify every `.sha256` before extracting**:

- **Windows x64**: `https://github.com/Haidass/Haidass_rs/releases/download/pdf-translate-v0.1.1/haidass-pdf-translate-v0.1.1-x86_64-pc-windows-msvc.zip` (+ `.sha256`)
- **macOS Apple Silicon (arm64)**: `https://github.com/Haidass/Haidass_rs/releases/download/pdf-translate-v0.1.1/haidass-pdf-translate-v0.1.1-aarch64-apple-darwin.tar.gz` (+ `.sha256`)
- **macOS Intel (x64)**: `https://github.com/Haidass/Haidass_rs/releases/download/pdf-translate-v0.1.1/haidass-pdf-translate-v0.1.1-x86_64-apple-darwin.tar.gz` (+ `.sha256`)
- **Linux x64**: `https://github.com/Haidass/Haidass_rs/releases/download/pdf-translate-v0.1.1/haidass-pdf-translate-v0.1.1-x86_64-unknown-linux-gnu.tar.gz` (+ `.sha256`)
- **DocLayout-YOLO ONNX weights (all platforms, 71.8 MB)**:
  - `https://github.com/Haidass/Haidass_rs/releases/download/pdf-translate-v0.1.1/doclayout_yolo_docstructbench_imgsz1024.onnx` (+ `.sha256`)
  - Pinned SHA-256: `fece9af02f618b603ff7921ccec6861d13e7e1f9830e091dfb7e8ad9311e5b21`

Keep both files in `~/.haidass/pdf-translate/` (with `chmod +x` on macOS/Linux) and delete only temporary download archives. Once stored locally, all future runs work 100% offline.

## Step 1: Extract Layout & Formula-Protected Paragraphs

Run local DocLayout-YOLO inference and PDF structure extraction:

```sh
"<engine_path>" extract \
  --model "<path/to/doclayout_yolo_docstructbench_imgsz1024.onnx>" \
  "<input.pdf>" \
  --output "<work_dir>/plan.json"
```

Use `--pages 1-5` when translating a subset of pages.

## Step 2: Three-Step Academic Translation (Preserving `{vN}` Placeholders)

Read `<work_dir>/plan.json` and translate every entry in `blocks` (preserving each block's `id`) using a three-pass academic workflow (either directly in the Agent or via your company's intranet OpenAI-compatible model):

1. **Pass 1 (Literal & Terminology)**: Translate `source_text` accurately while keeping every `{v0}`, `{v1}`, ... formula placeholder intact and unchanged.
2. **Pass 2 (Reflection & Glossary Check)**: Ensure domain terminology (architecture names, metrics, datasets, symbols) is consistent across all blocks and remove awkward translationese.
3. **Pass 3 (Academic Refinement)**: Polish phrasing to read naturally like a native Chinese academic paper without expanding length excessively beyond the original box.

Write the resulting map to `<work_dir>/translations.json`:

```json
{
  "p1-b0": "……",
  "p1-b1": "……"
}
```

Rules:
- Never drop, rename, or renumber `{v0}`, `{v1}`, ... tokens.
- Keep citation markers (e.g., `[1]`, `(Vaswani et al., 2017)`) and figure/table references accurate.
- For large papers, translate in batches of ~15–25 blocks while keeping a shared glossary across batches.

## Step 3: Re-Typeset Layout-Preserving Mono & Dual PDFs

```sh
"<engine_path>" render "<input.pdf>" \
  --plan "<work_dir>/plan.json" \
  --translations "<work_dir>/translations.json" \
  --output-mono "<output_dir>/<stem>-zh-mono.pdf" \
  --output-dual "<output_dir>/<stem>-zh-dual.pdf"
```

Pass `--font "<path/to/NotoSansSC-Regular.ttf>"` if you want a specific CJK typeface rather than the auto-discovered system CJK font. Math/symbol fallback fonts (e.g. Cambria Math, Segoe UI Symbol, STIXTwoMath, NotoSansMath, DejaVuSans) are auto-discovered per platform; you can also pass one or more `--fallback-font "<path>"` flags explicitly in minimal/container environments.

## Verification

- Confirm both `-zh-mono.pdf` and `-zh-dual.pdf` exist and are non-empty.
- Spot-check rendered pages to ensure figures, tables, isolated equations, and inline formulas are intact and translated text fits cleanly inside each column.
