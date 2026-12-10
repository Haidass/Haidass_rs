# Haidass Image model files

Engine releases and model weights are distributed separately. The Engine CI
builds and tests the executables without weights. Compatible HIMG0001 research
bundles are available under:

- [`weights-v0.3.0`](https://github.com/Haidass/Haidass_rs/releases/tag/weights-v0.3.0):
  **Haidass-Image-Instruct 0.2.0** bundles (both **Q8** and lossless native **BF16**,
  with embedded `counting_head/head.npz` for 8-candidate prefix count ranking and
  0.2.0 `writing_lora`). Requires `engine-v0.5.0` (0.2.0 core) or newer.
- [`weights-v0.2.0`](https://github.com/Haidass/Haidass_Image_rs/releases/tag/weights-v0.2.0):
  lossless native **BF16** bundles (`haidass-bf16.himg` split into two `< 2 GiB`
  ZIP parts + `haidass-bf16-writing.zip`), requiring `engine-v0.3.0` or newer.
  Matches original PyTorch FP32 outputs bit-for-bit (`PSNR = inf`, `MAE = 0.00`)
  because DiT and Qwen3-0.6B weights are natively BF16 while all norm remainders
  and VAE weights remain FP32, with exact FP32 attention.
- [`weights-v0.1.0`](https://github.com/Haidass/Haidass_Image_rs/releases/tag/weights-v0.1.0):
  quantized **Q8** and **Q4-Mixed** bundles for faster CPU inference.

## Source revisions used for conversion

- [DALabCommunity/Haidass-Image-Instruct (`v0.2.0`)](https://huggingface.co/DALabCommunity/Haidass-Image-Instruct/tree/26b4eacc8e0f):
  `dit.safetensors` (FP32), `counting_head/head.npz`,
  `vae/diffusion_pytorch_model.safetensors`, and
  `writing_lora/adapter_model.safetensors`.
- Legacy 0.0.1 snapshot: [DALabCommunity/Haidass-Image-Instruct (`a23047cd`)](https://huggingface.co/DALabCommunity/Haidass-Image-Instruct/tree/a23047cd6598ef11decc466bcdcc8853eb55a4ab)
  (which included `dit_norm_precision.safetensors`).
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca):
  the text encoder and tokenizer, licensed under Apache-2.0.
- The VAE file matches [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1/tree/d26bb61231c349cf6b7896fa83353113880e1ba3/vae)
  (SHA-256 `a07a1b7c4ee2966a1b3bdc37de9b4f983d56937e46619f709a80b6e490675417`).
  The [Qwen Research License](https://github.com/QwenLM/Qwen-Image-2.1/blob/main/LICENSE)
  applies to that VAE. It permits non-commercial research/evaluation only;
  separate permission is needed for commercial use. The Instruct snapshot
  does not declare a redistribution license. A public model URL is not a grant.

## Artifacts

The converter produces a main .himg bundle and an optional, pre-merged
writing bundle for each quantization. Keep the main file and its matching
writing file together if you want quoted-text routing. Q8 was the better
default in the documented Windows measurements. See the README for the
conversion command. Do not commit model files into Git history.
