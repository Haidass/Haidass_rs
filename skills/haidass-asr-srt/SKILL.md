---
name: haidass-asr-srt
description: Use the bundled local CPU haidass-asr engine (X-ASR Zipformer2 INT8) to transcribe Mandarin/English audio, export word-level or sentence-level timestamps and SubRip (.srt) subtitles, and align an exact reference transcript (such as TTS script text) to audio timecodes without altering the script.
---

# HAIDASS ASR · 时间戳、SRT 字幕与原文对齐

本 Skill 自带 4 平台原生 CPU 引擎（Windows x64 / Linux x64 / macOS Apple Silicon / macOS Intel），开箱支持中英混说语音转写、字/词级与句级时间戳、`.srt` 字幕导出，以及**给已知原稿（如 TTS 配音文本）精准回填时间点**。

## 1. 引擎二进制路径

按当前操作系统与架构选择 Skill 目录内的可执行文件（请保持同目录下的动态库 `.dll` / `.so` 与可执行文件在一起）：

| 平台 | 相对路径 |
| :--- | :--- |
| Windows x64 | `bin/windows-x64/haidass-asr.exe` |
| macOS Apple Silicon (arm64) | `bin/macos-arm64/haidass-asr` |
| macOS Intel (x64) | `bin/macos-x64/haidass-asr` |
| Linux x64 | `bin/linux-x64/haidass-asr` |

> macOS / Linux 如遇权限不足，先执行 `chmod +x bin/<platform>/haidass-asr`。

## 2. 准备 X-ASR 共享权重（跨平台通用，~124 MB）

运行前需要 `x-asr-zh-en-480ms-punct-int8/` 权重目录（包含 `encoder.int8.onnx`、`decoder.onnx`、`joiner.int8.onnx`、`tokens.txt`）：

1. **优先复用本机已有权重**：若用户已在 Umeko Desktop 中安装过本地语音转写（HAIDASS ASR），优先在 Umeko 数据目录（如 `local-capabilities` 或 `provider-plugins` 的 state 目录）下查找 `x-asr-zh-en-480ms-punct-int8/`，直接传给 `--model-dir`，无需重复下载。
2. **若本机无权重，下载官方发布包**：
   - Release 地址：`https://github.com/Haidass/Haidass_rs/releases/tag/asr-weights-v0.1.0`
   - 解压 ZIP 后得到 `x-asr-zh-en-480ms-punct-int8/`，将其路径传给 `--model-dir`。

## 3. 常用命令

> 输入音频要求：未压缩 PCM 或 32-bit float WAV（8,000–48,000 Hz，多声道会自动混为单声道）。若输入是 MP3 / M4A / MP4 / OGG，先用 `ffmpeg -i input.mp3 -ar 16000 -ac 1 input.wav` 转成 WAV。

### 3.1 生成句级 SRT 字幕 + JSON 时间戳

```sh
<ENGINE> --model-dir <MODEL_DIR> transcribe input.wav \
  --json --timestamps --srt output.srt
```

- `--srt <PATH>`：写入标准 UTF-8 `.srt` 字幕文件（传 `-` 输出到 stdout，不可与 `--json` 同用）。
- `--timestamps`：在 `--json` 结果中附加：
  - `tokens`：逐字（中文）/ 逐词（英文）数组 `[{"text": "...", "start": 0.12, "end": 0.34}, ...]`
  - `segments`：按标点与停顿切分的句级字幕数组 `[{"text": "...", "start": ..., "end": ...}, ...]`

### 3.2 用 TTS 原稿做原文对齐（不改字，保留原标点）

给 TTS 生成的配音 WAV 配字幕时，推荐传入原始文案，引擎会将 ASR 识别到的 token 时间戳通过编辑距离对齐回填到原稿（专有名词、术语、标点均 100% 保留原文）：

```sh
# 句级字幕（短视频 / 讲解旁白推荐）
<ENGINE> --model-dir <MODEL_DIR> transcribe tts.wav \
  --align-text-file script.txt \
  --srt tts.srt \
  --time-offset-ms -60

# 逐字 / 逐词字幕（卡拉 OK 高亮 / 精细剪辑）
<ENGINE> --model-dir <MODEL_DIR> transcribe tts.wav \
  --align-text-file script.txt \
  --srt tts_word.srt \
  --srt-level word \
  --time-offset-ms -60
```

- 短文本可直接用 `--align-text "你好，欢迎使用 Haidass 语音引擎。"` 代替 `--align-text-file`。
- `--time-offset-ms <MS>`：可选毫秒级时间微调（默认 `0`；流式 RNN-T 发射时间通常略晚于实际起音，如觉得字幕略慢半拍可设为 `-60` 到 `-100`）。

### 3.3 原有纯转写模式（100% 兼容）

```sh
# 纯文本输出
<ENGINE> --model-dir <MODEL_DIR> transcribe input.wav

# 仅输出基础 JSON（text / audio_seconds / load_ms / recognition_ms / rtf）
<ENGINE> --model-dir <MODEL_DIR> transcribe input.wav --json
```

## 4. 执行建议

1. 收到“生成字幕 / 提取时间点 / 给配音对齐 SRT”等任务时，先检查输入是否为 WAV；非 WAV 时先转换。
2. 如果用户同时提供了原始文案（或刚用 TTS 合成出音频），**务必传 `--align-text` 或 `--align-text-file`**，避免专有名词识别误差进入字幕。
3. 生成 `.srt` 后，抽查前几条与末尾时间轴是否落在音频总时长内，再把输出文件路径汇报给用户。
