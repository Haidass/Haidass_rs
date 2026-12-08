---
name: haidass-mt-batch
description: High-throughput local batch translation using the pure-Rust haidass-mt (Hy-MT3-1.8B) engine with large batch_size batched decoding (INT4 Q4K128 / INT8 Q8K128 / BF16), glossary enforcement, and JSON/JSONL I/O for bulk documents, subtitles, datasets, and game localization.
---

# HAIDASS Local Batch Translation (`haidass-mt batch`)

Use this skill when the user needs to translate **many texts in bulk** (dozens to thousands of sentences, JSON/JSONL records, PDF extracted blocks, subtitle lines, or game localization strings) completely offline with high throughput.

Unlike single-request chat calls, `haidass-mt batch` groups texts by length and runs **true batched KV-cache decoding** (`--batch-size 16` to `64`), amortizing weight memory bandwidth across all active sequences on x86 AVX2/VNNI and Apple Silicon NEON SDOT/USDOT.

## Prerequisites & Auto-Download

- `haidass-mt` (or `haidass-mt.exe` on Windows) binary available locally (e.g. `~/.haidass/hy-mt3-1.8b/haidass-mt`, inside the installed Umeko Provider directory, or on `PATH`).
- Model directory (default `~/.haidass/hy-mt3-1.8b/`) containing `tokenizer.json` and either:
  - `hy-mt3-1.8b-int4.himg` (Q4K128, 1.28 GiB — **recommended for fastest bulk throughput**), or
  - `hy-mt3-1.8b-int8.himg` (Q8K128, 2.00 GiB — near-lossless vs BF16), or
  - official `config.json` + `model.safetensors` (`--precision bf16`).
- If the binary or weights are missing, pull them directly from the official Release (`https://github.com/Haidass/Haidass_rs/releases/tag/engine-v0.5.0`) and verify every `.sha256`:
  - Tokenizer: `https://github.com/Haidass/Haidass_rs/releases/download/engine-v0.5.0/hy-mt3-1.8b-tokenizer.json` -> save as `<model_dir>/tokenizer.json`
  - INT4 weights (single file): `https://github.com/Haidass/Haidass_rs/releases/download/engine-v0.5.0/hy-mt3-1.8b-int4.himg` (+ `.sha256`) -> save as `<model_dir>/hy-mt3-1.8b-int4.himg`
  - INT8 weights (2 parts, concatenate `part-001` + `part-002` into `hy-mt3-1.8b-int8.himg`): `hy-mt3-1.8b-int8.himg.part-001` & `hy-mt3-1.8b-int8.himg.part-002` (+ `.parts.sha256` & `.sha256`)

## Step 1: Prepare Batch Input (JSON / JSONL / Plain Lines)

Write the items to translate into a UTF-8 file (e.g. `batch_in.json` or `batch_in.jsonl`).
Accepted formats:
- **JSON array of objects** (preserves `id` in output):
  ```json
  [
    {"id": "p1-b0", "text": "Attention Is All You Need."},
    {"id": "p1-b1", "text": "We propose a new simple network architecture."}
  ]
  ```
- **JSON array of strings**: `["Sentence 1.", "Sentence 2."]`
- **JSONL** (one `{"id": "...", "text": "..."}` per line) or **plain text lines**.

If the user provides domain terms, write a glossary JSON (`{"RoPE": "旋转位置编码", "KV Cache": "键值缓存"}`).

## Step 2: Run Batched Translation Tool Call

Invoke `haidass-mt batch` via shell tool call:

```sh
"<haidass_mt_path>" batch \
  --model-dir "<model_dir>" \
  --precision int4 \
  --weights "<model_dir>/hy-mt3-1.8b-int4.himg" \
  --target-lang "中文" \
  --batch-size 16 \
  --max-tokens 512 \
  --greedy \
  --input "<work_dir>/batch_in.json" \
  --output "<work_dir>/batch_out.json"
```

### Tuning Flags
- `--batch-size <N>` (default `16`, up to `128`): increase to `24`–`32` on 16+ GB RAM machines with short/medium sentences for maximum tokens/sec; lower to `8` for very long paragraphs.
- `--precision int8 --weights <model_dir>/hy-mt3-1.8b-int8.himg`: use INT8 when maximum fidelity is preferred over peak speed.
- `--glossary "<work_dir>/glossary.json"`: inject Hy-MT3 official terminology constraints into every item.
- `--style "学术严谨"`: enforce translation register/style.
- `--output "<work_dir>/batch_out.jsonl"`: use `.jsonl` extension for streaming-friendly line-by-line output.

## Step 3: Verify & Deliver Output

1. Read `<work_dir>/batch_out.json` (contains `items: [{id, source, translation, prompt_tokens, completion_tokens}]` plus `tokens_per_sec` and `items_per_sec`).
2. Verify `count` matches the input item count and no translations are empty.
3. Map translations back into the user's target format (e.g. `translations.json` for `haidass-pdf-translate`, `.srt`, `.csv`, or `.json`) and report throughput stats.
