# Haidass Qwen3-TTS (Local)

纯 Rust 离线 Qwen3-TTS-GGUF 语音合成与声音克隆 Provider，专为高质量中英混读、常见技术术语读音、多角色内置音色与离线零样本声音克隆设计。

## 权重目录与下载地址

权重默认保存在 Provider 状态目录的 `models/` 下（也可在配置中自定义 `model_directory`）。所有权重文件均提供三套下载地址（主地址为 Haidass Release，备地址为 Hugging Face，另附 HF 镜像站）：

| 权重文件 | 用途 | 大小 | 主地址 (GitHub Release) | 备地址 (Hugging Face) | 镜像备地址 (HF Mirror) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `qwen-tokenizer-12hz-Q8_0.gguf` *(必选，与 BF16 二选一)* | 共享 12Hz 声学编解码器（轻量推荐） | ~278 MiB | `https://github.com/Haidass/Haidass_rs/releases/download/Qwen3-TTS-GGUF-weights/qwen-tokenizer-12hz-Q8_0.gguf` | `https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-tokenizer-12hz-Q8_0.gguf` | `https://hf-mirror.com/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-tokenizer-12hz-Q8_0.gguf` |
| `qwen-tokenizer-12hz-BF16.gguf` *(可选高精度)* | 共享 12Hz 声学编解码器（BF16 原精度） | ~342 MiB | `https://github.com/Haidass/Haidass_rs/releases/download/Qwen3-TTS-GGUF-weights/qwen-tokenizer-12hz-BF16.gguf` | `https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-tokenizer-12hz-BF16.gguf` | `https://hf-mirror.com/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-tokenizer-12hz-BF16.gguf` |
| `qwen-talker-0.6b-customvoice-Q4_K_M.gguf` *(推荐默认)* | 9 个官方内置音色（`vivian`, `serena`, `uncle_fu`, `dylan`, `eric`, `ryan`, `aiden`, `ono_anna`, `sohee`） | ~577 MiB | `https://github.com/Haidass/Haidass_rs/releases/download/Qwen3-TTS-GGUF-weights/qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-customvoice-Q4_K_M.gguf` | `https://hf-mirror.com/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-customvoice-Q4_K_M.gguf` |
| `qwen-talker-0.6b-customvoice-Q8_0.gguf` *(可选高音质)* | 9 个官方内置音色（Q8_0 更高保真） | ~924 MiB | `https://github.com/Haidass/Haidass_rs/releases/download/Qwen3-TTS-GGUF-weights/qwen-talker-0.6b-customvoice-Q8_0.gguf` | `https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-customvoice-Q8_0.gguf` | `https://hf-mirror.com/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-customvoice-Q8_0.gguf` |
| `qwen-talker-0.6b-base-Q4_K_M.gguf` *(声音克隆必选)* | 离线零样本声音克隆（内置 ECAPA-TDNN 声纹编码器） | ~600 MiB | `https://github.com/Haidass/Haidass_rs/releases/download/Qwen3-TTS-GGUF-weights/qwen-talker-0.6b-base-Q4_K_M.gguf` | `https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-base-Q4_K_M.gguf` | `https://hf-mirror.com/Serveurperso/Qwen3-TTS-GGUF/resolve/main/qwen-talker-0.6b-base-Q4_K_M.gguf` |
| `qwen-talker-1.7b-bangdream-Q4_K_M.gguf` *(可选角色包)* | BanG Dream! 49 角色音色（含 `mygo_tomori` 高松灯、`mygo_anon` 千早爱音等） | ~1.13 GiB | `https://github.com/Haidass/Haidass_rs/releases/download/Qwen3-TTS-GGUF-weights/qwen-talker-1.7b-bangdream-Q4_K_M.gguf` | 源仓 `https://huggingface.co/starrydark/BanG_Dream_Qwen3_TTS` | 镜像 `https://hf-mirror.com/starrydark/BanG_Dream_Qwen3_TTS` |

## 离线声音克隆（.qvoice）

下载 `qwen-talker-0.6b-base-Q4_K_M.gguf` 和 `qwen-tokenizer-12hz-Q8_0.gguf` 后，可对任意 3~15 秒清晰参考音频提取可复用 `.qvoice` 音色包：

```bash
haidass-qwen3-tts clone \
  --talker <models>/qwen-talker-0.6b-base-Q4_K_M.gguf \
  --tokenizer <models>/qwen-tokenizer-12hz-Q8_0.gguf \
  --reference ref.wav \
  --ref-text "参考音频对应的完整文本" \
  --output <voices>/my_voice.qvoice
```
