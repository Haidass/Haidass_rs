# HAIDASS ASR

A local CPU speech recognizer for Mandarin and English in the same utterance. It
uses the X-ASR 480 ms streaming Zipformer2 INT8 model with sherpa-onnx and ONNX
Runtime. One set of weights serves both file transcription and live dictation.

## Downloads

- [ASR engine](https://github.com/Haidass/Haidass_rs/releases/tag/asr-engine-v0.1.0)
  is available for Windows x64, Linux x64, and macOS Apple Silicon or Intel. Use
  the archive for your machine and keep its executable and libraries together.
- [ASR weights](https://github.com/Haidass/Haidass_rs/releases/tag/asr-weights-v0.1.0)
  are shared across platforms. The ZIP extracts to
  `x-asr-zh-en-480ms-punct-int8/`. Keep the model files together in that folder.
  The release includes a manifest and SHA-256 checksums.

### Transcribe a recording

```sh
./haidass-asr --model-dir ./x-asr-zh-en-480ms-punct-int8 transcribe recording.wav
./haidass-asr --model-dir ./x-asr-zh-en-480ms-punct-int8 --threads 1 transcribe recording.wav --json
```

Use `haidass-asr.exe` on Windows. The engine accepts uncompressed PCM and
32-bit float WAV from 8,000 to 48,000 Hz, and mixes multichannel input to mono.
The default is two CPU inference threads. The JSON result includes
`audio_seconds`, `load_ms`, `recognition_ms`, `rtf` (recognition time divided by
audio duration), and `text`. The recognition timing includes WAV I/O and
resampling. A silent file returns empty text.

#### Timestamps, SRT subtitles, and reference-text alignment (opt-in)

All timestamp and alignment options are **opt-in** on `transcribe` and leave
default plain-text, `--json`, and `serve` outputs unchanged:

```sh
# Export sentence-level SRT and include `tokens` + `segments` in JSON
./haidass-asr --model-dir ./x-asr-zh-en-480ms-punct-int8 transcribe recording.wav \
  --json --timestamps --srt recording.srt

# Align an exact reference script (e.g. TTS input text) to word/char-level SRT
./haidass-asr --model-dir ./x-asr-zh-en-480ms-punct-int8 transcribe tts.wav \
  --align-text-file script.txt --srt tts.srt --srt-level word --time-offset-ms -80
```

- `--timestamps`: adds word/character-level `tokens` (`{text, start, end}`) and
  sentence/phrase `segments` to `--json` (or prints `[start --> end] text` lines
  when `--json` and `--srt` are not used).
- `--srt <PATH>`: writes UTF-8 SubRip (`.srt`) subtitles (pass `-` for stdout).
- `--srt-level <sentence|word>`: subtitle cue granularity (default `sentence`).
- `--align-text <TEXT>` / `--align-text-file <FILE>`: aligns an exact reference
  transcript onto ASR token timestamps via edit-distance alignment, preserving
  100% of the reference text and punctuation.
- `--time-offset-ms <MS>`: optional millisecond shift (e.g. `-80`) applied to
  all timestamps, clamped to `[0, audio_seconds]`.

The optional `--hotwords-file` takes UTF-8 with one space-separated sequence of
tokens from `tokens.txt` per line. Each sequence begins with a word-start piece
such as `▁昨`. For example, `▁昨 ▁天` biases recognition toward 昨天. The included
`bpe.model` can be used to prepare tokens before starting the engine. Providing
hotwords enables a four-path beam search. The default uses greedy decoding.

### Stream from an application

Start `haidass-asr --model-dir DIR serve`. Keep the process running to reuse the
loaded model across utterances. The app owns the microphone and hotkey, and
exchanges UTF-8 newline-delimited JSON with the engine. Read stdout continuously
and drain stderr independently.

| Request | Fields | Result |
| --- | --- | --- |
| `start` | `id` and optional `sample_rate` (default 16000 Hz) | `started` |
| `audio` | `id` and `samples` (array of signed 16-bit mono PCM samples) | `partial` when the hypothesis changes |
| `finish` | `id` | Flushes the tail and emits `final` |
| `cancel` | `id` | Discards the active utterance and emits `cancelled` |

For example, send `{"type":"start","id":"utterance-1"}`, then send audio, then
`{"type":"finish","id":"utterance-1"}`. Each audio message can contain up to
200 ms. 20–100 ms chunks work for microphone input. Only one utterance is
active per process. Use a fresh ID per utterance and send any buffered audio
before `finish`. EOF closes the process.

- The process emits `{"type":"ready","protocol":1,"load_ms":…}` after loading.
- Every `partial` includes the full draft in `text`, a `stable_prefix` settled at
  speech boundaries, and an increasing `revision`. The tail of `text` can change.
- `final` includes the complete `text` and a revision after all partials.
- Malformed requests yield `error` with a `message` and an `id` when available.

For live LLM correction, submit stable text from `partial` to the app's text
correction service asynchronously and match replies by utterance ID and
revision. On hotkey release, send `finish` and use `final` for a second correction
pass with the full utterance. If that pass times out, commit the engine's final
text. The engine itself performs local recognition and accepts no LLM credentials.

## Build and release

Build with Rust 1.100.0 and the platform's native linker.

```sh
cargo +1.100.0 build --manifest-path asr/Cargo.toml --locked --release
```

The Rust sherpa-onnx dependency uses pinned prebuilt native libraries. macOS
links them statically. Windows and Linux load the shared libraries adjacent to
the executable in the release archive. Python 3.12 or newer is used only by
the packaging scripts.

From the repository root, local asset builds are:

```sh
python3 tools/asr/package.py weights --out dist/asr/weights
python3 tools/asr/package.py engine --target aarch64-apple-darwin \
  --bin-dir asr/target/release --out dist/asr/engine
```

`asr-engine-v*` tags must match the ASR Cargo package version and publish
platform-specific archives with SHA-256 files. `asr-weights-v*` tags must match
the pinned weights version in the packaging script and publish one
platform-independent ZIP with a manifest and SHA-256 files. The ASR workflow
does live and file recognition with the packaged engine and weights on every
target before publishing. GitHub's existing image-engine release flow keeps
its own tags.
