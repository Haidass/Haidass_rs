---
name: haidass-pdf-translate
description: Translate academic PDF papers into layout-preserving mono and bilingual dual PDFs using the offline pure-Rust haidass-pdf-translate engine (DocLayout-YOLO layout detection + formula placeholder protection + CJK subset re-typesetting) paired with the current Agent or a local/intranet LLM.
---

# HAIDASS Local PDF Paper Translation Skill

This skill orchestrates a strictly offline, layout-preserving PDF translation pipeline using `haidass-pdf-translate` (pure Rust, zero external dynamic libraries, zero LLM credentials inside the binary).

## Prerequisites

1. `haidass-pdf-translate` binary (built from `pdf-translate/Cargo.toml` or downloaded from release archives).
2. `doclayout_yolo_docstructbench_imgsz1024.onnx` (75 MB, SHA-256 `fece9af02f618b603ff7921ccec6861d13e7e1f9830e091dfb7e8ad9311e5b21`).
3. Optional CJK TrueType/OpenType font (if omitted, `haidass-pdf-translate` auto-discovers a system CJK font).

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

## Step 3: Re-Typeset Layout-Preserving Mono & Dual PDFs

```sh
"<engine_path>" render "<input.pdf>" \
  --plan "<work_dir>/plan.json" \
  --translations "<work_dir>/translations.json" \
  --output-mono "<output_dir>/<stem>-zh-mono.pdf" \
  --output-dual "<output_dir>/<stem>-zh-dual.pdf"
```

Pass `--font "<path/to/NotoSansSC-Regular.ttf>"` if you want a specific CJK typeface rather than the system default.

## Verification

- Confirm both `-zh-mono.pdf` and `-zh-dual.pdf` exist and are non-empty.
- Spot-check rendered pages to ensure figures, tables, isolated equations, and inline formulas are intact and translated text fits cleanly inside each column.
