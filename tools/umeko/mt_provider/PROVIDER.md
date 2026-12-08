# Haidass Hy-MT3 1.8B Local LLM Provider

在 Umeko Desktop 中作为本地标准对话/翻译 LLM 供应商使用（支持流式输出），底层由纯 Rust 引擎 `haidass-mt` 驱动。

## 配置说明
1. 在「设置 → 账号与供应商 → 添加自定义供应商」导入本 Provider ZIP。
2. 填写包含 `tokenizer.json` 的模型目录（如 `tencent/Hy-MT3-1.8B`）。
3. 目录下存在对应权重时会自动注册可用模型：
   - `hy-mt3-1.8b-int4`：INT4 `Q4K128`（约 1.29 GB，CPU 解码最快）
   - `hy-mt3-1.8b-int8`：INT8 `Q8K128`（约 2.0 GB，近无损）
   - `hy-mt3-1.8b-bf16`：官方原始 BF16 `model.safetensors`（约 3.33 GB）
4. 点击登录并刷新模型即可在聊天、文本纠错或翻译场景直接选用。
