# Third-party notices for the engine

The engine archives contain no weights or original Python sources.
The Rust implementation references these code components from
Haidass-Image-Instruct revision a23047cd6598ef11decc466bcdcc8853eb55a4ab:

- `runtime/qwenimage21_transformer.py`: Copyright 2026 Qwen-Image Team,
  The HuggingFace Team. All rights reserved.
- `runtime/qwenimage21_vae.py`: Copyright 2026 The Qwen Team and
  The HuggingFace Team. All rights reserved.

The two reference Python modules are licensed under the Apache License,
Version 2.0. Related Rust files are reimplemented/modified versions;
the reference license is in `licenses/Apache-2.0.txt`.
The prompt routing and spelling implementation is a Rust translation
of the Haidass Instruct project's routing and spelling code.
Rust dependencies retain their respective upstream terms.
This notice does not grant an Apache license to the whole engine,
nor does it license model weights.

### Standalone embedding bundles

These are separate optional downloads. Each contains its original model license,
the upstream revision and a conversion notice. BAAI BGE-small-zh-v1.5 is MIT
(`licenses/BGE-MIT.txt`). Qwen3-Embedding-0.6B and 4B are Apache-2.0
(`licenses/Apache-2.0.txt`). Tencent Youtu-Embedding is subject to the
[upstream license](https://huggingface.co/tencent/Youtu-Embedding/blob/main/LICENSE)
(`licenses/Youtu-Embedding.txt`). Tencent states it is not intended for use within the EU.
