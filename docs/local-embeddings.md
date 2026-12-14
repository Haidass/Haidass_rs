# Standalone Rust embeddings

Download one executable for [your platform](https://github.com/Haidass/Haidass_rs/releases/tag/embedding-v1.0.1) and the ZIP associated with a single model. Use the checksum files to verify the executable, each part and the joined ZIP. For split archives concatenate all numbered parts in ascending order before extraction. The model directory contains `tokenizer.json`, `model.himg`, `LICENSE` and `NOTICE`. The engine needs no Python runtime, network connection or external API key.

| Bundle | Model identifier | Width | Context limit | Pooling |
| --- | --- | ---: | ---: | --- |
| qwen06 | Qwen3-Embedding-0.6B | 1024 | 32768 | last token |
| bge | bge-small-zh-v1.5 | 512 | 512 | CLS |
| youtu | Youtu-Embedding-2B | 2048 | 8192 | mean, excluding BOS and query instruction |
| qwen4 | Qwen3-Embedding-4B | 2560 | 32768 | last token |

All vectors are normalized. Only Qwen supports a reduced `dimensions` value (32 through its native width). The default input limit is the smaller of 2048 and the model limit. Increase `--max-tokens` for longer sequences. Long sequences increase memory use and attention cost. Oversized input fails unless you explicitly enable `--truncate` for text. The tokenizer preserves required special tokens. Tencent states [Youtu-Embedding is not intended for use within the EU](https://huggingface.co/tencent/Youtu-Embedding/blob/main/LICENSE).

## One request

For example, on Apple Silicon, after checking the hashes and extracting the qwen06 ZIP to `./weights`:

```sh
chmod +x ./haidass-embed-macos-arm64
printf '%s\n' '{"input":["最近的会议记录","怎么启动测试服务"],"input_type":"query"}' |
  ./haidass-embed-macos-arm64 embed --model-dir ./weights --precision int8 --weights ./weights/model.himg
```

Use plain `input` for documents. Set `input_type` to `query` for the model-specific retrieval prompt on raw query text. Leave it out for inputs already formatted with your own instructions. Pretokenized ids must already have the model's special tokens. The one-shot command accepts a model alias for compatibility with the 4B Umeko Provider.

## Resident OpenAI-compatible endpoint

Use `serve` with the same flags. The parent supplies a fresh secret of at least 32 printable ASCII characters as the first line of stdin and keeps the pipe open. Read the first stdout line for `base_url`, `model` and `dimensions`. The server binds an ephemeral port on 127.0.0.1 and requires the bearer secret on both `GET /v1/models` and `POST /v1/embeddings`. Use the reported model name. Closing the pipe stops the child. Both API and CLI accept up to 64 inputs and 4 MiB of JSON per call.

## Conversion and evaluation

Use the pinned sources in [models.json](../tools/embeddings/models.json) and the [4B asset manifest](../tools/umeko/embedding_assets.json). Native mode reads the official FP32 (BGE, Youtu) or BF16 (Qwen) Safetensors directly. Conversion packs 128-element groups of projection weights, uses rowwise INT8 word embeddings and keeps norms, biases, BERT positions and token types in FP32.

```sh
cargo build --locked --release --bin haidass-embed
engine=target/release/haidass-embed
for mode in int8 int4; do
  "$engine" quantize --model-dir ./original --precision "$mode" --output "$mode.himg"
done
python3 tools/embeddings/benchmark.py "$engine" ./original int8.himg int4.himg results.json
```

The [paired test](../tools/embeddings/benchmark.py) uses 16 short queries and 24 candidate memories with confusable Chinese, English and code-related examples. It reports cosine to the same engine at native precision, recall at ranks 1 and 3, mean reciprocal rank and wall time for two cold invocations. Timings include tokenization and file access. This small regression set cannot establish a language-wide model ranking. The release includes the raw results in each `*-evaluation.json`.

Prefer the smallest variant with mean cosine at least 0.99, minimum cosine at least 0.97, at most one fewer first-place hit and at most 0.04 lower MRR than native. When neither variant passes, packaging stages INT8 for review and warns. The workflow only creates a draft. Verify the uploaded assets with the **Check downloaded embedding bundles** workflow and inspect the metrics before publication. Keep the Umeko Provider as Latest.
