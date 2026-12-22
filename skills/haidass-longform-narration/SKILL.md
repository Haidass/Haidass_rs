---
name: haidass-longform-narration
description: Produce style-consistent, controllable long-form speech narration (and synchronized .srt subtitles) from long articles, scripts, or Markdown documents using local Haidass TTS engines (Qwen3-TTS or GPT-SoVITS umeko-local). Includes verified engine/weight download URLs, semantic chunking, punctuation normalization, fixed-seed/fixed-instruct synthesis, EOS-drag protection, and RMS loudness normalization.
---

# 可控、风格一致的长文朗读 Skill（Haidass Long-Form Narration）

本 Skill 专门解决本地 TTS 朗读大段文本时常见的**语气漂移、情绪忽高忽低、短句飙高音、分段响度不一、低温拖音**问题，附带零依赖 Python 编排脚本 [`scripts/narrate.py`](scripts/narrate.py)，支持 **Qwen3-TTS（推荐）** 与 **GPT-SoVITS（`umeko-local`）** 双引擎，并自动输出精准句级 `.srt` 字幕。

---

## 1. 引擎与权重下载地址（按需下载，本包不含二进制与权重）

> 优先检查本机是否已在 Umeko Desktop 中部署过对应引擎/权重（通常位于 `~/.umeko/desktop/local-capabilities/` 或 `~/.umeko/desktop/provider-plugins/`）；若已有，直接复用本机路径，无需重复下载。

### 路线 A（推荐）：Qwen3-TTS（原生 `--instruct` 控语气、中英混读极佳、低温不拖音）

1. **引擎二进制（内嵌于对应平台 Provider ZIP 的 `engines/<platform>/` 目录）**：
   - Windows x64：`https://github.com/Haidass/Haidass_rs/releases/download/umeko-provider/haidass-qwen3-tts-windows-x86_64.zip`
   - macOS Apple Silicon (arm64)：`https://github.com/Haidass/Haidass_rs/releases/download/umeko-provider/haidass-qwen3-tts-macos-arm64.zip`
   - Linux x64：`https://github.com/Haidass/Haidass_rs/releases/download/umeko-provider/haidass-qwen3-tts-linux-x86_64.zip`

2. **GGUF 权重（下载后放同一目录，无需解压）**：
   - **【必选】12Hz 声学编解码器** `qwen-tokenizer-12hz-Q8_0.gguf`（~278 MiB）：
     - 主地址：`https://github.com/Haidass/Haidass_rs/releases/download/Qwen3-TTS-GGUF-weights/qwen-tokenizer-12hz-Q8_0.gguf`
     - HF 备地址：`https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-tokenizer-12hz-Q8_0.gguf`
     - HF 镜像：`https://hf-mirror.com/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-tokenizer-12hz-Q8_0.gguf`
   - **【推荐·正式播音】0.6B CustomVoice**（含 9 官方音色 `vivian`/`serena`/`eric`/`ryan`/`dylan`/`uncle_fu` 等，支持 `--instruct`）：
     - Q4_K_M（~577 MiB）：`https://github.com/Haidass/Haidass_rs/releases/download/Qwen3-TTS-GGUF-weights/qwen-talker-0.6b-customvoice-Q4_K_M.gguf`
       - HF 镜像：`https://hf-mirror.com/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-customvoice-Q4_K_M.gguf`
     - Q8_0 高保真（~924 MiB）：`https://github.com/Haidass/Haidass_rs/releases/download/Qwen3-TTS-GGUF-weights/qwen-talker-0.6b-customvoice-Q8_0.gguf`
   - **【可选·角色音色】1.7B BanG Dream!**（~1.13 GiB，含 49 角色如 `mygo_anon` 千早爱音 / `mygo_tomori` 高松灯）：
     - 主地址：`https://github.com/Haidass/Haidass_rs/releases/download/Qwen3-TTS-GGUF-weights/qwen-talker-1.7b-bangdream-Q4_K_M.gguf`
   - **【可选·自定义播音员克隆】0.6B Base**（~600 MiB，配合 5–8 秒平稳参考 WAV 生成 `.qvoice` 锚点）：
     - 主地址：`https://github.com/Haidass/Haidass_rs/releases/download/Qwen3-TTS-GGUF-weights/qwen-talker-0.6b-base-Q4_K_M.gguf`
     - HF 镜像：`https://hf-mirror.com/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-base-Q4_K_M.gguf`

### 路线 B（兼容）：GPT-SoVITS（`umeko-local`，播音女声 / 播音男声 `.refpack`）

- **引擎二进制**：
  - Windows x64：`https://github.com/Haidass/Haidass_rs/releases/download/umeko-provider/umeko-tts-engine-win-x64-v0.2.0.zip`
  - macOS Apple Silicon (arm64)：`https://github.com/Haidass/Haidass_rs/releases/download/umeko-provider/umeko-tts-engine-macos-arm64-v0.2.0.zip`
- **共享基础权重**（~618 MB，解压到 `<runtime>`）：
  - `https://github.com/Haidass/Haidass_rs/releases/download/umeko-provider/umeko-tts-weights-shared-v0.1.0.zip`
- **播音人音色包**（解压放入 `<runtime>/voices/`）：
  - 播音女声 `narrator_female`：`https://github.com/Haidass/Haidass_rs/releases/download/umeko-provider/umeko-tts-voice-narrator-female-v0.1.0.zip`
  - 播音男声 `narrator_male`：`https://github.com/Haidass/Haidass_rs/releases/download/umeko-provider/umeko-tts-voice-narrator-male-v0.1.0.zip`

---

## 2. 长文朗读风格一致的 5 条核心原则

1. **收紧采样 + 固定 `seed`，但避开极低温陷阱**：
   - **Qwen3-TTS**：推荐 `temperature=0.6`、`top_k=20`、`top_p=0.85`、固定 `seed=42`，且**全篇每一段传完全一致的 `--instruct`**。
   - **GPT-SoVITS**：推荐 `temperature=0.65`、`top_k=8`、`top_p=0.85`、固定 `seed=42`。**切忌压到 `temperature <= 0.4` 或 `top_k <= 3`**，否则 `narrator_female` 在疑问句/短句上极易触发 T2S 漏 EOS 拖音（时长翻倍）。
2. **按意群分块（60–110 字），绝不逐短句切分**：
   - `<15` 字的孤立短句（如“你知道吗？”、“接下来。”）缺少韵律上下文，最容易突然飙高音或变腔。脚本会自动合并相邻短句到 50–110 字意群，段间补 300 ms 静音（段落间 550 ms）。
3. **标点与 Markdown 预处理**：
   - 自动剥离 Markdown 标题/加粗/链接语法；开启 `--normalize-punc` 可将多余感叹号 `！`、连续问号 `？！`、省略号收敛为平稳标点，防止模型被感叹号触发情绪突变。
4. **全局单一风格锚点**：
   - Qwen3-TTS 全篇固定同一句 `--instruct`（或固定同一份 5–8 秒平稳播音 `.qvoice` 克隆包）；
   - GPT-SoVITS 如需长期稳定旁白，建议用 5–8 秒平稳干净的真人录音通过 `umeko-local clone` 制作专用 `.refpack`（内置 3.46 秒合成参考音锚定力较弱）。
5. **分段 RMS 响度归一化 + 淡入淡出 + 异常时长自动重试**：
   - 每段合成后先检查语速/时长是否异常（自动拦截 GPT-SoVITS 偶发拖音并换派生 seed 重试），再统一归一化到 `-18 dBFS` 并加 `15 ms` 淡入淡出，彻底消除段间音量落差与拼接爆音。

---

## 3. 一键使用 `scripts/narrate.py`

脚本仅使用 Python 标准库（Python 3.10+），无需 `pip install`。

### 3.1 Qwen3-TTS 长文朗读（推荐）

```sh
python scripts/narrate.py \
  --engine qwen3 \
  --bin /path/to/haidass-qwen3-tts \
  --talker /path/to/qwen-talker-0.6b-customvoice-Q4_K_M.gguf \
  --tokenizer /path/to/qwen-tokenizer-12hz-Q8_0.gguf \
  --speaker vivian \
  --style broadcast \
  --normalize-punc \
  --input article.md \
  --output narration.wav \
  --srt narration.srt
```

- 内置 `--style` 风格预设（自动配置对应的 `temperature` / `top_k` / `top_p` / `instruct`）：
  - `broadcast`（默认，沉稳正式新闻播音腔，`temp=0.58, top_k=20, top_p=0.85`）
  - `calm`（平和舒缓纪录片/知识讲解，`temp=0.55, top_k=18, top_p=0.82`）
  - `warm`（亲切自然播客/有声书，`temp=0.65, top_k=24, top_p=0.88`）
  - `story`（略带起伏的故事讲述，`temp=0.72, top_k=30, top_p=0.90`）
- 也可通过 `--instruct "用低沉平稳的语速朗读"`、`--temperature`、`--top-k`、`--top-p`、`--seed` 精确覆盖任意参数。
- 使用自定义克隆锚点 `.qvoice` 时，用 `--voice /path/to/anchor.qvoice` 代替 `--speaker`（搭配 `0.6b-base` 权重）。

### 3.2 GPT-SoVITS (`umeko-local`) 长文朗读

```sh
python scripts/narrate.py \
  --engine gsv \
  --bin /path/to/umeko-local \
  --data-dir /path/to/runtime \
  --voice narrator_female \
  --style broadcast \
  --normalize-punc \
  --input article.md \
  --output narration.wav \
  --srt narration.srt
```

- 脚本对 GPT-SoVITS 默认锁定在安全采样区间（`temperature=0.65, top_k=8, top_p=0.85, seed=42`），并启用异常时长检测（单段超过预期时长 2.2 倍自动重试，防止漏 EOS 拖音）。

---

## 4. Agent 执行流程

1. 确认用户已有引擎和权重路径；若缺失，按第 1 节给出精确下载链接并优先复用本机已有资产。
2. 优先向用户确认期望的朗读风格预设（`broadcast` / `calm` / `warm` / `story`）以及是否保留感叹号情绪（默认建议开启 `--normalize-punc` 保持全篇平稳）。
3. 调用 `scripts/narrate.py` 生成最终拼接 WAV 与同步 `.srt` 字幕，汇报总时长、分段数、是否有异常重试及输出文件路径。
