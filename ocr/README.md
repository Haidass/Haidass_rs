# Xiaomi-OCR-0 CPU prototype

`haidass-ocr` runs [Xiaomi-OCR-0](https://huggingface.co/xiaomi-research/Xiaomi-OCR-0) locally on CPU (macOS Apple Silicon and Windows x64). Its Rust library runs inference in-process through `llama-cpp-2` and llama.cpp's `mtmd` vision backend. The executable reads both weight files from disk and can process multiple images with the same loaded model. Each image has its own generation context.

## Build

### macOS Apple Silicon

Use Rust 1.100 or newer, CMake, and the Xcode Command Line Tools. Run the build from the repository root.

```sh
GGML_METAL=OFF GGML_ACCELERATE=ON RUSTFLAGS='-C target-cpu=native' \
  cargo build --locked --release --manifest-path ocr/Cargo.toml
```

### Windows x64 (MSVC)

Use Rust 1.100 or newer (`x86_64-pc-windows-msvc`), CMake, and Visual Studio 2022 Build Tools.

```powershell
$env:RUSTFLAGS = '-C target-cpu=x86-64'
$env:GGML_NATIVE = 'OFF'
$env:GGML_CUDA = 'OFF'
$env:GGML_VULKAN = 'OFF'
$env:GGML_OPENCL = 'OFF'
$env:GGML_AVX = 'ON'
$env:GGML_AVX2 = 'ON'
$env:GGML_FMA = 'ON'
$env:GGML_F16C = 'ON'
$env:GGML_AVX512 = 'OFF'
cargo build --locked --release --manifest-path ocr/Cargo.toml
```

`llama.cpp`, `ggml`, and `mtmd` are statically linked into `haidass-ocr.exe` (no extra third-party DLLs are bundled in `haidass-ocr-windows-x64.zip`). At runtime on Windows 10/11 x64, `haidass-ocr.exe` only requires the standard Windows OS UCRT and Microsoft Visual C++ 2015–2022 Redistributable (`VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`, `MSVCP140.dll`), plus an x86-64 CPU with AVX2/FMA/F16C support.

`target-cpu=native` optimizes for the build machine. Use a portable target for binaries you intend to run on a different CPU. At runtime the language model, generation context, and vision projector all select CPU execution.

## Run

Download the Xiaomi-OCR-0 language weights in Q4_K_M or Q8_0 format and their matching `mmproj-f16.gguf` asset from the [xzl01 conversion](https://github.com/xzl01/Xiaomi-OCR-0-GGUF/releases/tag/v1.0.0). Assemble the language weight parts in numeric order and verify the [published SHA256 values](https://github.com/xzl01/Xiaomi-OCR-0-GGUF/blob/main/scripts/fetch-model.sh).

The community asset stores 50 of its vision matrices in BF16. Convert them to FP16 once to use the faster Apple Silicon CPU path. The optional `--precision q8_0` reduces the projector's size and can change recognition. The conversion tool keeps the original convolution and normalization tensors. The engine reads the converted file directly.

```sh
python3 -m venv "$HOME/.venvs/haidass-ocr"
"$HOME/.venvs/haidass-ocr/bin/python" -m pip install 'gguf==0.19.0'
"$HOME/.venvs/haidass-ocr/bin/python" ocr/prepare_projector.py \
  /path/to/mmproj-f16.gguf /path/to/mmproj-cpu-fp16.gguf
```

```sh
./ocr/target/release/haidass-ocr \
  --model /path/to/model-q4_k_m.gguf --mmproj /path/to/mmproj-cpu-fp16.gguf \
  --task document --threads 4 --json page-1.jpg page-2.png
```

`--task document` reads the page in order and generates Markdown with OTSL tables and LaTeX equations. Use `text`, `table`, or `formula` for cropped regions. Images are capped at a 2048-pixel long edge. Use `--max-tokens` to set the per-image output budget and `--verbose` for backend diagnostics. JSON Lines output contains the raw text, the image and output token counts, per-image timings, and whether generation reached the token limit.

The prototype takes JPEG and PNG images. A PDF workflow can render pages to images and use the same model session for the page batch. The upstream two-stage layout detector and table rendering are outside this prototype's scope.

Xiaomi publishes the original checkpoint under Apache-2.0. The model files used here are community conversions. Image resizing, quantization, and decoder implementation can change the recognized content, especially formulas and handwriting.

## Apple M4 measurements

Apple M4 with 16 GiB of memory, 4 CPU threads, and Q4_K_M language weights. Times exclude loading the weights and include image preparation, vision encoding, prefill, and text generation. The screenshot is a 640 × 220 synthetic Chinese and English sample. Its result is the median of three requests after the first request in each model session. The document images are [Xiaomi's examples](https://huggingface.co/xiaomi-research/Xiaomi-OCR-0/tree/bbd8cf8d21f256b3644b44cb860f3a7cecb93c30/example_pics).

| Input | Original BF16 vision matrices | Prepared FP16 vision matrices |
| --- | ---: | ---: |
| Screenshot, 28 output tokens | 7.44 s | 1.05 s |
| Receipt, about 295 output tokens | 83.8 s | 16.1 s |
| Handwritten page, 24 output tokens | 27.1 s | 3.54 s |
| Dense equations, 1,840 output tokens | 155.3 s | 46.3 s |

The FP16 run used about 1.37 GiB of peak memory footprint on the three document samples. Screenshot transcription matched across both projector files. The receipt output differed in whitespace and a stray asterisk. Both projector files produced identical handwriting and dense-equation outputs in these runs. The generated equations still differ from some of the published example text.

[Umeko Desktop v0.8.3 Quick OCR](https://github.com/umeiko/umeko-desktop/blob/v0.8.3/cowork-skills/local-image-ocr/scripts/recognize.py) took 0.89 s for the screenshot and 1.91 s for the receipt on the same machine, including Python startup and engine loading. Its output is plain text. Xiaomi-OCR-0 adds document structure and formula transcription.
