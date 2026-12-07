# HAIDASS PDF Translate

A 100% pure-Rust, zero-dynamic-library local CPU engine for layout-preserving academic PDF translation workflows (DocLayout-YOLO layout detection, positioned text & inline formula extraction, and CJK PDF re-typesetting).

Following the same security boundary as [HAIDASS ASR](../asr/README.md), this engine performs **local inference and PDF processing only** — it makes zero network requests and accepts no LLM credentials. Any external caller (an intranet LLM script, Umeko Desktop, or an AI Agent via [the PDF translation skill](../skills/haidass-pdf-translate/SKILL.md)) translates the extracted JSON blocks and passes them back to `render` to produce layout-preserving `-mono.pdf` and `-dual.pdf` outputs.

## Architecture

1. **Pure-Rust DocLayout-YOLO Inference (`src/onnx/`, `src/layout.rs`)**
   - Memory-maps `doclayout_yolo_docstructbench_imgsz1024.onnx` directly via a zero-dependency ONNX protobuf reader (no ONNX Runtime, no Python, no C++ dynamic libraries).
   - Executes the full YOLOv10 + G2L-CRM + PSA + v10Detect graph in pure Rust with automatic `Sigmoid + Mul -> SiLU` fusion, liveness-based intermediate buffer reclamation, Rayon parallelism, and Apple Accelerate BLAS (`cblas_sgemm`) on macOS or `matrixmultiply` on Windows/Linux.
   - Detects all 10 DocStructBench layout classes (`title`, `plain text`, `abandon`, `figure`, `figure_caption`, `table`, `table_caption`, `table_footnote`, `isolate_formula`, `formula_caption`).

2. **Pure-Rust PDF Rasterization & Text/Formula Extraction (`src/pdf/raster.rs`, `extract.rs`, `formula.rs`, `paragraph.rs`)**
   - Renders pages directly to RGB via `hayro` (no PDFium / Poppler / MuPDF).
   - Extracts positioned glyphs, font metadata, and Unicode strings via `hayro-interpret`.
   - Orders multi-column layouts using recursive XY-Cut, preserves figures/tables/isolated formulas/headers verbatim, and replaces inline mathematical formulas with `{v0}`, `{v1}`, ... placeholders (aligned with PDFMathTranslate / BabelDOC).

3. **Pure-Rust CJK Subsetting & Layout-Preserving PDF Rebuild (`src/pdf/font.rs`, `rebuild.rs`)**
   - Subsets any TrueType/OpenType/TTC CJK font via `subsetter` + `ttf-parser` and embeds a standard PDF Type0 (`Identity-H`) CIDFont with a `/ToUnicode` CMap (keeping output PDFs small while preserving text selection and search).
   - Masks only tight per-line prose boxes, wraps translated text using real glyph metrics, auto-fits font size to avoid overlapping figures/tables/equations, restores `{vN}` inline formulas, and writes `-mono.pdf` (translated) and/or `-dual.pdf` (interleaved original + translated).

## Downloads & Model Weights

Prebuilt pure-Rust binaries (Windows x64, macOS Apple Silicon, macOS Intel, Linux x64), the archived DocLayout-YOLO ONNX weights, and the Agent Skill ZIP are all published together under the [`pdf-translate-v0.1.1`](https://github.com/Haidass/Haidass_rs/releases/tag/pdf-translate-v0.1.1) release (with `.sha256` checksums for every file):

- **Model file**: `doclayout_yolo_docstructbench_imgsz1024.onnx` (71.8 MB, shared across all platforms)
- **Archived mirror (recommended)**: `https://github.com/Haidass/Haidass_rs/releases/download/pdf-translate-v0.1.1/doclayout_yolo_docstructbench_imgsz1024.onnx`
- **Upstream Hugging Face source**: `https://huggingface.co/wybxc/DocLayout-YOLO-DocStructBench-onnx/resolve/main/doclayout_yolo_docstructbench_imgsz1024.onnx`
- **SHA-256**: `fece9af02f618b603ff7921ccec6861d13e7e1f9830e091dfb7e8ad9311e5b21`

## CLI Usage

### 1. Extract layout and formula-protected paragraphs from a PDF

```sh
./haidass-pdf-translate extract \
  --model ./doclayout_yolo_docstructbench_imgsz1024.onnx \
  paper.pdf \
  --pages 1-5 \
  --output plan.json
```

Each block in `plan.json` has a stable `id` (e.g. `"p1-b0"`), semantic `class`, `bbox`, `source_text` (with `{v0}` placeholders), and `formulas`.

### 2. Translate blocks externally (e.g. intranet OpenAI-compatible LLM or Agent)

Produce a `translations.json` mapping block IDs to translated text (preserving `{v0}` placeholders):

```json
{
  "p1-b0": "注意力机制即是一切",
  "p1-b1": "主流的序列转导模型基于包含编码器和解码器的复杂循环或卷积神经网络……"
}
```

### 3. Rebuild layout-preserving mono and dual PDFs

```sh
./haidass-pdf-translate render paper.pdf \
  --plan plan.json \
  --translations translations.json \
  --font /path/to/NotoSansSC-Regular.ttf \
  --output-mono paper-zh-mono.pdf \
  --output-dual paper-zh-dual.pdf
```

Omit `--font` to auto-discover a compatible system CJK font on macOS, Linux, or Windows.

### 4. Detect layout on a single page image

```sh
./haidass-pdf-translate detect \
  --model ./doclayout_yolo_docstructbench_imgsz1024.onnx \
  page.png
```

### 5. Long-lived stdio JSONL server (`serve`)

Keep the DocLayout-YOLO model loaded in memory across requests over stdin/stdout:

```sh
./haidass-pdf-translate serve --model ./doclayout_yolo_docstructbench_imgsz1024.onnx
```

- On startup, emits `{"type":"ready","protocol":1,"load_ms":...}`.
- Requests (one JSON object per line):
  - `{"type":"detect","id":"r1","image":"page.png"}` -> `{"type":"detected",...}`
  - `{"type":"extract","id":"r2","pdf":"paper.pdf","pages":"1-3"}` -> `{"type":"extracted",...}`
  - `{"type":"render","id":"r3","pdf":"paper.pdf","plan":{...},"translations":{...},"output_mono":"out.pdf"}` -> `{"type":"rendered",...}`
- Malformed or failed requests emit `{"type":"error","id":...,"message":...}`.

## Build and Release

Build with Rust 1.100.0 (zero external runtime libraries required):

```sh
cargo build --manifest-path pdf-translate/Cargo.toml --locked --release
cargo test --manifest-path pdf-translate/Cargo.toml --locked
```

Package standalone archives from the repository root:

```sh
python3 tools/pdf-translate/package.py engine \
  --target aarch64-apple-darwin \
  --bin-dir pdf-translate/target/release \
  --out dist/pdf-translate/engine
```
