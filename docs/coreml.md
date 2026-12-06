# Core ML DiT on Apple Silicon

Use macOS 15 or newer and a native arm64 terminal with the macOS Command Line Tools. The optional `coreml` feature uses Core ML to run the 34 image-token DiT blocks during denoising. Rust handles text prefill, timestep modulation, classifier-free guidance, sampling, the boundary projections, and VAE decoding.

## Export and run

The macOS arm64 [engine archive](https://github.com/Haidass/Haidass_rs/releases/tag/engine-v0.4.0) includes the Core ML backend. Run the commands below from the extracted directory and use `./haidass-infer` as the executable. In a source checkout, build with `cargo build --locked --release --features coreml` and use `./target/release/haidass-infer`.

Export a fixed-shape Core ML program from your local weight bundle. The exporter uses Python and Core ML Tools. The inference binary loads the compiled programs directly from macOS.

```sh
python3 -m venv /tmp/haidass-coreml-venv
/tmp/haidass-coreml-venv/bin/pip install 'coremltools==9.0' numpy
/tmp/haidass-coreml-venv/bin/python tools/coreml/export_dit.py \
  --model models/haidass-q8.himg --output models/dit-coreml-512 --compile
./haidass-infer 'A red fox in a frosted field' \
  --model models/haidass-q8.himg --coreml-dit models/dit-coreml-512 \
  --resolution 512 --seed 71204 --preset quality --steps 3 --threads 8 --output fox.png
```

The default export targets two CFG streams, 1024 image tokens and up to 64 text tokens per stream. For a different resolution, pass `--tokens (resolution / 16)²` as an integer. For longer prompts, set `--prefix-tokens` at export. Use `--prefix dit_writing` with the matching merged Writing LoRA bundle. The loader checks the model bundle hash and the stage shapes before inference.

The exporter converts packed Q8/Q4 matrices to FP16. The Rust backend uses dynamically quantized activations and quantized attention. These differences can change the final image for a given seed. Omit `--coreml-dit` for the Rust CPU backend. Add `--coreml-cpu-only` to run the same Core ML graph with ANE disabled.

## Inspect device placement

```sh
/tmp/haidass-coreml-venv/bin/python tools/coreml/plan.py models/dit-coreml-512/stage-00.mlmodelc
```

The report lists Core ML's preferred and supported devices for each operation. Xcode's Core ML performance report shows which device runs each operation. Hardware energy counters can corroborate ANE activity across an inference run. [Apple Core ML performance documentation](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode)

## Measurements on Apple M4

The same local Q8 bundle, 512 × 512 resolution, seed 71204, 8 Rayon threads, CFG 8, and three uncached Euler steps were used in both runs on macOS 26.5.1. Core ML used nine compiled stages containing four blocks each, with two blocks in the last stage.

| Measurement | Rust CPU Q8 | Core ML CPU + ANE |
|---|---:|---:|
| Denoising for three steps | 8.05 s | 2.12 s |
| Mean denoising time per evaluation | 2.684 s | 0.706 s |
| Process start through PNG | 15.68 s | 9.93 s |
| ANE energy during the DiT interval | 0 J | 5.75 J |

Denoising was 3.80× faster. The cached Core ML load, including bundle verification, took 1.37 s. The first observed load with a competing CPU workload took 28.23 s. Both runs produced valid 512 × 512 RGB PNGs. Final latent cosine similarity was 0.987849.

In the complete graph, the compute plans reported 1,625 operations with ANE as the preferred device and 113 with CPU as the preferred device. All 34 blocks preferred ANE for QKV, output, gate/up and MLP down projections, the Q/K RMSNorm and RoPE groups, LayerNorm, SwiGLU and fused scaled dot-product attention. CPU assignments were split, squeeze and gather operations that unpack modulation and prefix inputs.

The system-wide ANE energy counter rose during the complete graph and stayed at zero during Rust CPU inference. Isolated production-shape probes independently detected ANE activity for the QKV, output, gate/up and MLP down projections, Q/K RMSNorm, RoPE and SwiGLU. The matching CPU-only probes all measured 0 J. Standalone LayerNorm and fused attention recorded no ANE activity under the same measurement. Their placement in the complete graph is taken from the compute plan. Xcode Instruments was unavailable on the test machine, so there is no per-operation runtime trace of the full graph.
