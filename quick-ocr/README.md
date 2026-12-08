# Haidass Quick OCR

`haidass-quick-ocr` runs text detection, rotation classification, and recognition on the CPU. It uses the same PP-OCRv6 Small detection and recognition models and PP-OCRv4 mobile angle classifier as [Umeko Desktop Quick OCR v0.8.3](https://github.com/umeiko/umeko-desktop/blob/v0.8.3/cowork-skills/local-image-ocr/scripts/recognize.py). Rust handles image decoding and pre/post-processing. ONNX Runtime is statically linked. Inference works offline and requires only the executable when the models are embedded.

## Build

Use Rust 1.100. The default build reads the three ONNX models from a `models` folder next to the executable, or from `--model-dir`. The embedding build verifies the same model hashes at compile time and includes the files in the executable.

Get the three exact model files from RapidOCR 3.10.0. Use the original bytes from the `rapidocr/models/` folder of its [wheel archive](https://pypi.org/project/rapidocr/3.10.0/#files) or download them individually.

| Model | File |
| --- | --- |
| Detector | [PP-OCRv6_det_small.onnx](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx) |
| Angle classifier | [ch_ppocr_mobile_v2.0_cls_mobile.onnx](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx) |
| Recognizer | [PP-OCRv6_rec_small.onnx](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx) |

```sh
HAIDASS_QUICK_OCR_MODEL_DIR=/absolute/path/to/models \
  cargo build --locked --release --manifest-path quick-ocr/Cargo.toml --features embed-models
./quick-ocr/target/release/haidass-quick-ocr --check
./quick-ocr/target/release/haidass-quick-ocr screenshot.png
```

Invoke the executable with an image path or `--check`, as with the original Quick OCR script. A successful request emits one JSON line and exits with status zero. On failure it emits an error code and exits with nonzero status. Multiple images share one model session and emit one JSON line each in input order. Use `--verbose` to send runtime diagnostics to stderr.

```json
{"ok":true,"text":"Example\nSecond line","truncated":false}
```

The engine takes still PNG, JPEG, BMP, WebP, and TIFF, applies EXIF orientation, composites transparency over white, and limits output to 12,000 Unicode characters. The input limits are 40 MiB, a 10,000-pixel maximum side length, and 20 million pixels. Rust image decoding and box geometry can produce differences in recognition and whitespace compared with the Python/OpenCV implementation.

## Apple M4 measurements

On the same M4, with one inference thread and a fresh process per request, the median of five runs for a 640 × 220 Chinese and English screenshot was 0.93 s with the Umeko Python script and 0.55 s with the embedded executable. For Xiaomi's 932 × 1644 receipt example, the medians were 1.98 s and 1.60 s. These times include process startup and model loading.

## Attribution

The embedded PaddleOCR weights are the RapidOCR ONNX conversions, copyright Baidu and the applicable PaddleOCR rights holders and licensed under Apache-2.0. The binary incorporates Microsoft ONNX Runtime under its MIT license. See the [model hashes](src/model_specs.rs), [Apache-2.0 license](../licenses/Apache-2.0.txt), and [ONNX Runtime license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE). RapidOCR's wheel includes its model attribution notice in `rapidocr-3.10.0.dist-info/licenses/MODEL_LICENSES.md`.
