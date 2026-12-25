<p align="center">
  <img src="docs/images/haidass_rs_logo.png" alt="Haidass_rs" width="460" />
</p>

# Haidass_rs

Local Rust inference engines for image synthesis, text-to-speech, speech recognition, text embeddings, machine translation, layout-preserving PDF translation, and OCR.

| Engine | Entry point | Model files |
| --- | --- | --- |
| [Image synthesis](#image-synthesis) | `haidass-infer`, `haidass-convert` | `.himg` bundles |
| [Speech synthesis](#speech-synthesis) | `umeko-local`, `haidass-qwen3-tts` | GPT-SoVITS `.gsvpack` / Qwen3-TTS GGUF + `.qvoice` |
| [Speech recognition](#speech-recognition) | `haidass-asr` | X-ASR INT8 model files |
| [Text embeddings](#text-embeddings) | `haidass-embed` | Qwen3-Embedding 0.6B / 4B, BGE-small-zh-v1.5 and Youtu-Embedding-2B (native, INT8, INT4) |
| [Machine translation](#machine-translation) | `haidass-mt` | Hy-MT3-1.8B (or Hy-MT2/HY-MT1.5 1.8B) BF16 / INT8 / INT4 `.himg` |
| [PDF layout & translation](#pdf-layout--translation) | `haidass-pdf-translate` | `doclayout_yolo_docstructbench_imgsz1024.onnx` |
| [Quick OCR](#quick-ocr) | `haidass-quick-ocr` | PP-OCRv6 Small and angle classifier, optionally embedded |
| [Document OCR prototype](#document-ocr) | `haidass-ocr` | Xiaomi-OCR-0 language GGUF and vision projector GGUF |

## Downloads

- [Umeko Providers](https://github.com/Haidass/Haidass_rs/releases/latest) for image generation, TTS, and speech recognition. Includes the TTS engines and voice-cloning assets.
- [Rust engines, embedding, Hy-MT3 & Qwen3-TTS Provider ZIPs, and batch translation Skill](https://github.com/Haidass/Haidass_rs/releases/tag/engine-v0.5.0) for Apple Silicon macOS, Windows x64, and Linux x64.
- [Qwen3-TTS-GGUF Weights](https://github.com/Haidass/Haidass_rs/releases/tag/Qwen3-TTS-GGUF-weights) for `haidass-qwen3-tts` (shared 12Hz codec, 0.6B CustomVoice 9 official speakers, 0.6B Base zero-shot cloning, and 1.7B BanG Dream! 49 speakers including `mygo_tomori` and `mygo_anon`).
- [Offline All-in-One packages](https://github.com/Haidass/Haidass_rs/releases/tag/umeko-all-in-one-packages) for image generation, TTS, speech recognition, and embeddings.
- [Standalone PDF layout & translation engine, ONNX weights, and Skill](https://github.com/Haidass/Haidass_rs/releases/tag/pdf-translate-v0.1.1) for Windows x64, macOS (Apple Silicon & Intel), and Linux x64.
- [Standalone image weights](docs/model-weights.md) and [standalone ASR engine and weights](asr/README.md).

## Quick OCR

The [Quick OCR engine](quick-ocr/README.md) packages the models used by Umeko Cowork Quick OCR into an offline CPU executable. It runs PP-OCRv6 detection and recognition with the mobile 180° classifier and emits Quick OCR JSON. The single-file build includes ONNX Runtime and the three models.

## Document OCR

The [standalone OCR prototype](ocr/README.md) runs Xiaomi-OCR-0 locally on an Apple Silicon CPU. It extracts text and parses document images into Markdown with OTSL tables and LaTeX formulas. The Rust library and CLI use llama.cpp's CPU kernels via native bindings. Build the prototype separately and supply the two GGUF files at runtime.

## Qwen3-TTS (ZH-EN Speech & Voice Cloning)

`haidass-qwen3-tts` (`qwen3-tts/`) is a single-binary inference engine with a Rust CPU backend and an Apple Silicon MLX backend for `Qwen3-TTS-GGUF` (0.6B & 1.7B Talker + 5-layer Code Predictor + 12Hz Speech Codec + ECAPA-TDNN Speaker Encoder). It excels at Chinese-English mixed technical speech, preserves all 9 official `CustomVoice` speakers (`vivian`, `serena`, `uncle_fu`, `dylan`, `eric`, `ryan`, `aiden`, `ono_anna`, `sohee`), supports community fine-tunes (such as 49-character BanG Dream! including `mygo_tomori` and `mygo_anon`), and retains full offline zero-shot voice cloning into reusable `.qvoice` packs.

On Windows and Linux x64, the CPU backend detects AVX2 at runtime for Q4_K matrix-vector products. It keeps weights packed, reuses input sums across rows and preserves scalar accumulation order. Other CPUs retain the portable path.

On Apple Silicon with macOS 14 or later, `synth --backend auto` (the default) runs the Talker, Code Predictor and waveform decoder on Metal via MLX. The same GGUF and `.qvoice` files work on CPU and GPU. Q4_K and Q8_0 transformer matrices retain their quantization. Text processing, sampling, speaker extraction and reference encoding run on the CPU. The first run can take longer while Metal compiles kernels. Look for `generate backend=mlx` and `decode backend=mlx` on stderr.

Use `--backend mlx` to require GPU execution, or `--backend cpu` to force CPU. Auto retries on CPU on MLX errors. Other targets use CPU. The Apple Silicon build needs Python 3, Xcode Command Line Tools and network access on the first build to fetch checksum-pinned MLX sources. The built engine runs offline with system frameworks and needs no Python or external MLX installation. Build with `cargo build --release --no-default-features` to omit MLX.

```sh
cd qwen3-tts && cargo build --release

# List built-in speakers and local .qvoice packs
./target/release/haidass-qwen3-tts speakers --talker ./models/qwen-talker-0.6b-customvoice-Q4_K_M.gguf

# Synthesize Chinese-English mixed speech (24 kHz mono WAV)
./target/release/haidass-qwen3-tts synth \
  --talker ./models/qwen-talker-0.6b-customvoice-Q4_K_M.gguf \
  --tokenizer ./models/qwen-tokenizer-12hz-Q8_0.gguf \
  --speaker vivian --language auto \
  --text "我们可以直接用 PyTorch 导出 ONNX 权重，再通过 Rust 的 KV Cache 加速推理。" \
  --output out.wav

# Extract a reusable offline .qvoice pack from 3-15s reference audio (requires 0.6B Base)
./target/release/haidass-qwen3-tts clone \
  --talker ./models/qwen-talker-0.6b-base-Q4_K_M.gguf \
  --tokenizer ./models/qwen-tokenizer-12hz-Q8_0.gguf \
  --reference ref.wav --ref-text "参考音频完整文本" \
  --output voices/custom.qvoice
```

For repeated utterances, add `--serve` to `synth` and omit both `--text` and `--output`. Send one UTF-8 JSON object per stdin line, such as `{"text":"今天想聊点什么？","output":"/tmp/speech.wav"}`. Each reply is a flushed stdout line containing `{"ok":true}` after the WAV is closed, or `{"ok":false,"error":"..."}`. If the CLI text/output pair is supplied it runs first. The engine keeps the models and voice in memory, resetting KV caches and the seeded sampler per request. Restart to change other options. EOF or 150 idle seconds unloads the process. Use `--idle-timeout` to change the interval in seconds.

The Umeko Provider reuses the process for matching voices, models and settings, and releases it after 120 seconds of inactivity. Direct reference-WAV calls and older CLI versions run once per request.

Run `cargo test --locked --release` in `qwen3-tts/` for the regular tests. To check the decoder against CPU and exercise session resets with local weights, set `QWEN3_TTS_TEST_TALKER`, `QWEN3_TTS_TEST_CODEC` and `QWEN3_TTS_TEST_VOICE` to a Base GGUF, 12Hz GGUF and cloned voice file, then run `cargo test --locked --release -- --ignored --test-threads=1` on an Apple Silicon Mac.

Weights are hosted in the [`Qwen3-TTS-GGUF-weights`](https://github.com/Haidass/Haidass_rs/releases/tag/Qwen3-TTS-GGUF-weights) release, and the importable Umeko Desktop Speech Provider (`haidass-qwen3-tts-<platform>.zip`) is published in [`engine-v0.5.0`](https://github.com/Haidass/Haidass_rs/releases/tag/engine-v0.5.0) and [`umeko-provider`](https://github.com/Haidass/Haidass_rs/releases/latest).

## Machine translation

`haidass-mt` runs [Tencent Hy-MT3-1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B) (and compatible `HunYuanDenseV1ForCausalLM` 1.8B models such as `Hy-MT2-1.8B` and `HY-MT1.5-1.8B`) locally on CPU (x86 AVX-512/AVX2 VNNI) and Apple Silicon (NEON SDOT/USDOT & Accelerate). It supports BF16 Safetensors, INT8 (`Q8K128`, ~2.0 GB), and INT4 (`Q4K128`, ~1.28 GB) checkpoints, with two workflows:

1. **Umeko Desktop LLM Provider (`haidass-hy-mt3-<platform>.zip`)**: streaming chat/translation provider matching the embedding provider layout (`chat --stream`).
2. **Large-batch translation CLI & Umeko Skill (`haidass-mt-batch-skill.zip`)**: length-sorted micro-batching with true batched KV-cache decode (`--batch-size 1..128`), glossary constraints, and JSON/JSONL I/O.

```sh
cargo build --locked --release --bin haidass-mt

# Quantize official BF16 checkpoint to INT8 (Q8K128) or INT4 (Q4K128)
target/release/haidass-mt quantize --model-dir ./Hy-MT3-1.8B --precision int8 --output ./Hy-MT3-1.8B/hy-mt3-1.8b-int8.himg
target/release/haidass-mt quantize --model-dir ./Hy-MT3-1.8B --precision int4 --output ./Hy-MT3-1.8B/hy-mt3-1.8b-int4.himg

# High-throughput batched translation (Route 2)
target/release/haidass-mt batch --model-dir ./Hy-MT3-1.8B --precision int4 \
  --weights ./Hy-MT3-1.8B/hy-mt3-1.8b-int4.himg --target-lang "中文" \
  --batch-size 16 --greedy --input batch_in.json --output batch_out.json
```

FLORES-200 `devtest` benchmark (`tools/eval_flores_mt.py`, 32-sample CPU greedy, `batch_size=16`):

| Direction | Precision | Size | sacreBLEU | chrF++ | Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| EN → ZH | BF16 | 3.42 GB | 46.09 | 30.35 | 19.9 tok/s |
| EN → ZH | INT8 (Q8K128) | 2.00 GB | 47.53 | 31.24 | 107.2 tok/s |
| EN → ZH | INT4 (Q4K128) | 1.28 GB | 45.61 | 29.76 | 132.0 tok/s |
| ZH → EN | INT8 (Q8K128) | 2.00 GB | 26.93 | 58.13 | 110.5 tok/s |
| ZH → EN | INT4 (Q4K128) | 1.28 GB | 22.82 | 55.13 | 118.8 tok/s |

## Text embeddings

[Standalone downloads](https://github.com/Haidass/Haidass_rs/releases/tag/embedding-v1.0.1) · [Local setup, supported models and precision evaluation](docs/local-embeddings.md)

The standalone engine supports Qwen3-Embedding-0.6B and 4B, BGE-small-zh-v1.5 and Youtu-Embedding-2B. Use `serve` to keep a checkpoint loaded behind a loopback OpenAI-compatible endpoint. The existing Umeko Provider and the following examples use Qwen3-Embedding-4B.

### 4B compatibility

`haidass-embed` runs [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) locally. It pools the last token and L2-normalizes the result. The default vector has 2560 dimensions. The `dimensions` option selects a Matryoshka prefix from 32 to 2560 dimensions and normalizes that prefix. Text is tokenized with the official tokenizer and its special-token template. Format retrieval queries as instructed on the model card when your retrieval task calls for it.

Keep `config.json`, `tokenizer.json`, `model.safetensors.index.json`, and both official Safetensors shards in `./qwen3-embedding-4b`. BF16 uses the original weights with FP32 computation. The INT8 converter quantizes the linear and token embedding weights and retains FP32 normalization. On Apple Silicon, the engine uses Accelerate for BF16-weight projections and the existing integer dot-product kernels for INT8 projections.

```sh
cargo build --locked --release --bin haidass-embed

printf '%s\n' '{"input":["上海的天气","What is the capital of China?"],"dimensions":256}' |
  target/release/haidass-embed embed --precision bf16 --model-dir ./qwen3-embedding-4b

target/release/haidass-embed quantize --model-dir ./qwen3-embedding-4b \
  --output ./qwen3-embedding-4b/qwen3-embedding-4b-int8.himg

printf '%s\n' '{"input":"上海的天气"}' |
  target/release/haidass-embed embed --precision int8 --model-dir ./qwen3-embedding-4b \
    --int8-file ./qwen3-embedding-4b/qwen3-embedding-4b-int8.himg
```

Each invocation memory-maps only the selected checkpoint and releases the mappings on exit. INT8 inference needs the converted file and official `tokenizer.json`. The CLI accepts strings or Qwen token IDs, singly or in batches of up to 64. For pretokenized input, include the special tokens required by your application. The default sequence limit is 2048 tokens. Use `--max-tokens` to raise it up to 32768 if your memory and latency budget permit.

### Umeko Provider

The Provider ZIP requires an Umeko build with the `embedding` Provider capability and the OpenAI `/v1/embeddings` route. In **Settings → Providers → Custom providers**, import the ZIP, set the model directory, and optionally enter the INT8 file path. Sign in to register the models discovered on disk, then enable the OpenAI proxy. The ZIP includes the native executable for its platform. Checkpoints stay on disk outside the ZIP and are opened only when a request calls for them.

```sh
# Build a ZIP for the Apple Silicon binary shown above.
python3 tools/umeko/pack_embedding_provider.py --platform macos-arm64 \
  --engine target/release/haidass-embed --output haidass-qwen3-embedding-macos-arm64.zip

# UMEKO_BASE_URL is the proxy URL including /v1. UMEKO_API_KEY is its API key.
curl "$UMEKO_BASE_URL/embeddings" -H "Authorization: Bearer $UMEKO_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-embedding-4b-int8","input":["你好","hello"],"dimensions":256}'
```

Use `qwen3-embedding-4b-bf16` for BF16. The proxy's `GET /v1/models` lists the configured model aliases. The response provides OpenAI-style vector rows and token usage, with `encoding_format` set to `float` or `base64`. The Provider runs one local inference at a time to limit memory use.

### Offline All-in-One

The [All-in-One release](https://github.com/Haidass/Haidass_rs/releases/tag/umeko-all-in-one-packages) offers separate BF16 and INT8 archives. Each archive contains the weights for that precision, the official tokenizer, and the three platform-specific Provider ZIPs with native engines. Files ending in `.zip.part-*` are consecutive bytes of a single ZIP. Download every part of the same precision and version, verify the part checksums, then concatenate them in numeric order.

```sh
archive=umeko-embedding-4b-int8-v0.4.0.zip
shasum -a 256 -c "$archive.parts.sha256"
cat "$archive".part-* > "$archive"
shasum -a 256 -c "$archive.sha256"
unzip "$archive"
```

On Windows, run `copy /b part-001+part-002+part-003 output.zip` in Command Prompt, substituting the real ordered filenames and including every part. Compare `certutil -hashfile output.zip SHA256` to the downloaded ZIP checksum before extracting. Import the inner Provider ZIP for your platform and point its model directory to the extracted `weights` folder.

## Speech synthesis

The [GPT-SoVITS engine](tts/README.md) runs v2, v2Pro, and v2ProPlus models on the CPU via ONNX Runtime. `umeko-local` can synthesize WAV files from the command line or serve the Umeko-compatible HTTP and MCP APIs on localhost. Python is required only for [exporting model packs](tts/export/README.md).

On macOS, set `MACOSX_DEPLOYMENT_TARGET=13.4` for the bundled ONNX Runtime.

```sh
cargo build --locked --release --manifest-path tts/Cargo.toml
./tts/target/release/umeko-local --data-dir ./models/tts/runtime synth \
  --voice narrator_female --text '你好，欢迎使用离线语音合成。' --lang zh --output speech.wav
```

`umeko-local clone` turns a reference WAV and its transcript into a reusable `.refpack`. It loads an optional ONNX encoder pack and shares the same executable as `synth`. See the [voice cloning guide](tts/README.md#参考音频克隆).

See the [TTS guide](tts/README.md#准备模型) for the required voice and base files and the [pack format](tts/PACK_FORMAT.md) for custom models.

## Speech recognition

[HAIDASS ASR](asr/README.md) is a separate Rust CPU engine for streaming and
file transcription of mixed Mandarin and English on Windows, macOS (Intel
and Apple Silicon), and Linux. ASR binaries and the shared X-ASR INT8 weights
are versioned and released independently from the image engine.

## PDF layout & translation

[HAIDASS PDF Translate](pdf-translate/README.md) is a 100% pure-Rust, zero-dynamic-library local CPU engine for layout-preserving academic PDF translation workflows. It runs `doclayout_yolo_docstructbench_imgsz1024.onnx` directly in Rust (no ONNX Runtime, no PDFium, no Python), extracts multi-column text with `{vN}` inline formula protection, and re-typesets externally translated text (from an intranet LLM or [the PDF translation skill](skills/haidass-pdf-translate/SKILL.md)) into subsetted-CJK `-mono.pdf` and `-dual.pdf` outputs.

## Image synthesis

Rust CPU inference engine and weight quantizer for [`DALabCommunity/Haidass-Image-Instruct`](https://huggingface.co/DALabCommunity/Haidass-Image-Instruct) (`Qwen-Image-2.1` 0.6B single-stream DiT + `Qwen/Qwen3-0.6B` text encoder + `AutoencoderKLQwenImage21` VAE + on-demand rank-128 Writing LoRA). It runs without a Python runtime.

### Gallery

[![48 Haidass-Image-Instruct examples covering scenes, portraits, products, counting, and lettering](https://huggingface.co/DALabCommunity/Haidass-Image-Instruct/resolve/7b0b7bcf3933d76ac5746bb58a3cc73f5e4d5ff3/assets/gallery.jpg)](https://huggingface.co/DALabCommunity/Haidass-Image-Instruct)

These 512 × 512 examples come from the [original Haidass-Image-Instruct model card](https://huggingface.co/DALabCommunity/Haidass-Image-Instruct).

### Architecture

![Engine architecture. Safetensors are converted to .himg weights, then the inference CLI uses those weights and a prompt to produce a PNG. The benchmark exercises the CPU kernels.](docs/images/engine-architecture.png)

The converter writes memory-mapped `.himg` bundles. Inference dispatches the same packed weights to Apple Silicon, x86-64, or scalar CPU kernels.

![Model architecture. Qwen3-0.6B encodes the prompt, a 34-block single-stream DiT denoises seeded latents, and the VAE decodes them into RGB. An optional pre-merged Writing LoRA supplies alternate DiT weights.](docs/images/model-architecture.png)

The DiT reuses the text prefix KV cache during sampling. Quoted text selects the pre-merged Writing LoRA bundle when it is available. The fox in the diagram is an illustration.

### Apple Silicon

Build and run natively in an arm64 terminal with Rust 1.100.0.

```sh
cargo build --locked --release
./target/release/haidass-bench 8
./target/release/haidass-convert \
  --model-dir models/Haidass-Image-Instruct \
  --text-encoder-dir models/Qwen3-0.6B \
  --quant q8 --output models/haidass-q8.himg
./target/release/haidass-infer 'A red fox in a frosted field' \
  --model models/haidass-q8.himg --seed 71204 --preset balanced --output fox.png
```

The macOS arm64 build selects NEON USDOT on CPUs with I8MM, NEON SDOT on CPUs with DotProd, and scalar kernels when neither dot-product path is available. These kernels accelerate Q8/Q4 linear layers, quantized attention, and the VAE's quantized convolutions. Larger FP32 matrix multiplications use Apple's Accelerate BLAS. The startup line reports the selected quantized backend. Existing `.himg` bundles work without reconversion. All of these paths run on the CPU.

An experimental Core ML backend is available on macOS 15 and newer. It runs all 34 image-token denoising blocks with CPU and Neural Engine enabled. See [Core ML export, usage, and measurements](docs/coreml.md).

#### Apple M4 microbenchmarks

Release builds compiled with Rust 1.100.0 and run with 8 Rayon threads. The scalar baseline is the upstream kernel on the same M4.

| Workload | Scalar | Apple M4 USDOT | Speedup |
|---|---:|---:|---:|
| Fused QKV GEMM (2048 × 3456 × 1152), Q8 | 175.99 ms | 11.24 ms | 15.7× |
| Fused QKV GEMM (2048 × 3456 × 1152), Q4 | 193.43 ms | 12.88 ms | 15.0× |
| 18-head quantized attention, 1024 queries × 1056 keys | 136.64 ms | 20.19 ms | 6.8× |

### Key Engineering & Optimization Highlights

1. **Custom x86-64 AVX-VNNI (`_mm256_dpbusd_avx_epi32`) `6×16` Quantized GEMM (`Q8K128` / `Q4K128`)**
   - Offline-packed `NR=16, K_group=128` 64-byte aligned weight blocks with precomputed `w_bias` and per-group scales (`Q8K128` cosine similarity vs FP32: **0.999959**, peak **3.27–3.31 TOPS** on Intel Core i7-12700).
   - Online AVX2 dynamic per-128-group activation quantization (`f32 -> u8`), with non-VNNI AVX2 and scalar fallbacks.
   - Fused `QKV` (`[3456, 1152]`) and fused `GateUp` (`[6912, 1152]`) projections cut 7 matmuls/layer down to 4 and quantize activations once per fused projection.

2. **Custom AVX-VNNI SageAttention (`Q8 QK^T` + `U8×I8 PV`)**
   - Uses a dedicated 1-group register-only `6×16` VNNI kernel for `Q @ K^T` (`head_dim=128 == GROUP_SIZE`), AVX2 fast `exp256_ps` Softmax (`max rel err < 2e-7`), and zero-point-0 unsigned `P_u8 @ V_i8^T`.
   - Cuts 18-head CFG attention from `21.9 ms/layer` (AVX2 FP32) down to **`10.16 ms/layer`** (`0.999912` cosine similarity).

3. **Exact Prefix KV-Cache (`causal_condition=True`) + CFG-Batched Execution**
   - Exploits Qwen-Image-2.1's `t=0` causal text conditioning: text tokens run through all 34 blocks **once** (~160 ms), caching post-RoPE `(K_text, V_text)` for all denoising steps with zero accuracy loss.
   - Denoising steps batch conditional & unconditional image streams (`M = 2048`) into a single GEMM pass per projection with zero heap allocations inside the loop.

4. **Zero-Overhead Pre-Merged Writing LoRA + 0.2.0 Prompt Routing & Counting Head**
   - Exact Rust port of 0.2.0 `runtime/prompt_routing.py` (`display_text_routing`), `runtime/spelling.py`, and `counting_head/` (`count_vocab.py`, `count_parser.py`, `count_n_rank.py`, `sampling.py`).
   - Rank-128 / alpha-256 `writing_lora` is merged in FP32 during conversion (`haidass-q8-writing.himg`), loaded on demand via `mmap` when prompts contain quoted display text (`"..."`, `“...”`, `「...」`, etc.) with **0% runtime LoRA overhead**.
   - `counting_head/head.npz` is packed directly into the `.himg` bundle; when an exact COCO object count prompt is detected (e.g. `"three red apples on a wooden table"`), `haidass-infer` automatically runs 8 candidate 5-step prefixes tapping layer-25 conditional tokens, ranks them in pure Rust, and finishes only the highest-scoring candidate (`--count-head on|off`, default `on`).
   - Folds any legacy `dit_norm_precision.safetensors` FP32 remainders automatically (optional in 0.2.0 where `dit.safetensors` is already FP32).

5. **Stripped & Quantized 2D VAE Decoder + Qwen3-0.6B Text Encoder**
   - Strips unused VAE `encoder`, `quant_conv`, and video `time_conv` weights (`1,288 MB -> ~210 MB`), keeps boundary convs (`post_quant_conv`, `conv_in`, `conv_out`) in FP32, and runs all inner 3×3 convolutions via tiled `HWC` im2col + AVX-VNNI GEMM (~3.8–4.5 s for 512×512).
   - Strips unused Qwen3 `lm_head.weight` (311 MB), embeds `tokenizer.json` directly into the `.himg` file, and encodes prompts in **~115 ms** (vs ~2.4 s in PyTorch CPU).

6. **Optional Fast Sampling Presets**
   - `--preset quality`: Exact 50-step Euler, CFG 8.0, no caching (reference parity).
   - `--preset balanced`: 28-step Euler + light TeaCache (`0.08`) + late CFG skip (`t <= 0.10`) — visually nearly indistinguishable from 50-step quality at **2.6× speedup**.
   - `--preset fast`: 20-step Euler + TeaCache (`0.14`) + late CFG skip (`t <= 0.18`) — **4.4× speedup** (**~17.3 s** total!).

### Benchmarks (Intel Core i7-12700, 12C/20T, AVX-VNNI, `--threads 16`, 512×512)

#### Model Size Compression
| Bundle | Original HF Safetensors | `.himg` (`f32`, Pure FP32) | `.himg` (`bf16`, Lossless Native) | `.himg` (`q8`, Fast) | `.himg` (`q4-mixed`) |
|---|---:|---:|---:|---:|---:|
| Main (Qwen3 + DiT Base + VAE + Tokenizer) | 3,862 MB | **5,531 MB** | **3,275 MB** (100% lossless vs F32) | **1,503 MB** (2.57× smaller) | **1,013 MB** (3.81× smaller) |
| Writing LoRA (pre-merged DiT) | +383 MB (F32 LoRA) | **2,279 MB** | **1,161 MB** | **636 MB** (0% overhead) | **356 MB** |

#### End-to-End 512×512 Generation Latency (Same PyTorch Initial Latent `seed=71204`)
| Mode | Quant | Attn | Steps (Evals / Cached) | Qwen3 | DiT Denoise | VAE Decode | **Total E2E** | PSNR / MAE vs F32 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `--preset quality` | `f32` | `fp32` | 50 (50 / 0) | 316 ms | 236.43 s | 8.98 s | **246.44 s** | Baseline (`cos=1.000000` vs PyTorch) |
| `--preset quality` | `bf16` | `fp32` | 50 (50 / 0) | 265 ms | 232.76 s | 9.26 s | **242.92 s** | **PSNR ∞ / MAE 0.00** (pixel-identical to F32!) |
| `--preset balanced` | `f32` | `fp32` | 28 (16 / 12) | 287 ms | 69.98 s | 8.96 s | **79.92 s** | 17.98 dB / 16.94 (keeps exact pose & fur texture) |
| `--preset quality` | `q8` | `q8` | 50 (50 / 0) | 115 ms | 74.91 s | 3.83 s | **79.28 s** | 20.21 dB / 14.55 (layout/pose drift under CFG=8) |
| `--preset balanced` | `q8` | `q8` | 28 (17 / 11) | 110 ms | 23.97 s | 3.78 s | **28.28 s** | 17.33 dB / 23.00 (fast preview) |
| `--preset quality` | `q4-mixed` | `q8` | 50 (50 / 0) | 141 ms | 78.07 s | 4.45 s | **83.14 s** | 12.76 dB / 40.39 (degraded details) |

> **Full-Precision (`--quant f32` / `--quant bf16`)**: Unquantized bundles automatically use the register-blocked `6×16` AVX2+FMA SGEMM (or Apple Accelerate BLAS on macOS) and exact FP32 attention (`sdpa_f32_qchunk`), achieving `cosine = 1.00000000` (`rel_L2 = 3.7e-6`) against PyTorch FP32 while running ~2× faster than PyTorch CPU. Because original HF `dit.safetensors` and `Qwen3-0.6B` weights are natively BF16 while norms and VAE remain F32, `--quant bf16` produces **bit-for-bit identical 512×512 PNG pixels** to `--quant f32` at 41% smaller size (`3.28 GB` vs `5.53 GB`).

### Quick Start

#### 1. Build the portable CPU engine (Rust 1.100.0)
```powershell
cargo build --locked --release
```

The Windows x86-64 and Linux GNU x86-64 builds do not use `target-cpu=native`.
The end-to-end timings above were measured on one Windows AVX-VNNI machine.
Engine archives are independent of model data. See [model provenance and format](docs/model-weights.md)
before downloading or converting weights.

#### 2. Convert Hugging Face Models (Lossless Full-Precision or Quantized)
```powershell
# Lossless native full precision (BF16 DiT/Qwen3 + F32 norms & VAE, 3.28 GB, pixel-identical to F32)
.\target\release\haidass-convert.exe `
  --model-dir models\Haidass-Image-Instruct `
  --text-encoder-dir models\Qwen3-0.6B `
  --quant bf16 `
  --output models\haidass-bf16.himg `
  --writing-output models\haidass-bf16-writing.himg

# Pure unquantized F32 everywhere (5.53 GB)
.\target\release\haidass-convert.exe `
  --model-dir models\Haidass-Image-Instruct `
  --text-encoder-dir models\Qwen3-0.6B `
  --quant f32 `
  --output models\haidass-f32.himg `
  --writing-output models\haidass-f32-writing.himg

# Fast Q8 quantized bundle (1.50 GB)
.\target\release\haidass-convert.exe `
  --model-dir models\Haidass-Image-Instruct `
  --text-encoder-dir models\Qwen3-0.6B `
  --quant q8 `
  --output models\haidass-q8.himg `
  --writing-output models\haidass-q8-writing.himg
```

#### 3. Generate Images
```powershell
# Recommended balanced mode (~26-29s on CPU)
.\target\release\haidass-infer.exe "A red fox listening at the edge of a frosted field, its tail curled over brown leaves." `
  --model models\haidass-q8.himg --seed 71204 --preset balanced --threads 16 --output fox.png

# Ultra-fast mode (~17s on CPU)
.\target\release\haidass-infer.exe "A red fox listening at the edge of a frosted field, its tail curled over brown leaves." `
  --model models\haidass-q8.himg --seed 71204 --preset fast --threads 16 --output fox_fast.png

# Exact 50-step quality mode (~76s on CPU)
.\target\release\haidass-infer.exe "A red fox listening at the edge of a frosted field, its tail curled over brown leaves." `
  --model models\haidass-q8.himg --seed 71204 --preset quality --threads 16 --output fox_quality.png

# Text rendering (auto-activates spelling + merged writing LoRA)
.\target\release\haidass-infer.exe 'A teal enamel sign reading \"OPEN LATE\" in a rainy shop window' `
  --model models\haidass-q8.himg --seed 41 --preset balanced --threads 16 --output sign.png
```

#### 4. Run SIMD Micro-Benchmarks
```powershell
.\target\release\haidass-bench.exe 16
```

## Irodori-TTS v5

[Optional Rust speech worker and Umeko Provider](irodori-tts/README.md) for Windows, Linux and Apple Silicon (MLX). This component is separately licensed under [LicenseRef-MITNC-1.0](irodori-tts/LICENSE) with the exclusions in Section 2.
