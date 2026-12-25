# Haidass Irodori-TTS v5

Optional local speech synthesis for Umeko. The standalone and Provider ZIPs contain the same Rust worker. No Python ML runtime, HTTP server or cloud service is required for synthesis. CPU builds target x86-64 Windows and Linux. The macOS 14+ arm64 build includes CPU and MLX/Metal. In auto mode the worker probes a real GPU matrix product and uses CPU if that probe fails. MLX handles large BF16 projections. Language processing, sampling, small layers and audio decoding remain in Rust.

## Install

Choose the ZIP for your system and verify it against SHA256SUMS. For Umeko import the intact **-provider.zip** via the existing provider installer, activate with empty credentials and select speech model **irodori-tts-v5**. Ask the agent for the account state directory and run the bundled installer there. Keep weights outside the plugin code directory. For standalone use, unpack the regular ZIP and run from that directory.

~~~sh
python3 fetch_weights.py .
./haidass-irodori-tts check --config irodori.json
echo '{"text":"こんにちは。","output":"hello.wav"}' | ./haidass-irodori-tts serve --config irodori.json
~~~

The installer uses Python 3.9+ and curl. It downloads about 5.24 GB from pinned Hugging Face revisions in weights.json, resumes partial downloads, verifies SHA-256 before installing and preserves existing configuration. Model weights are separate. Review the model cards for [Japanese MeanFlow](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF), [codec](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) and [distilled decoder](https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder). Use only authorized voices and recordings.

## Agent configuration

Edit the account's UTF-8 **irodori.json** atomically. Relative paths resolve beside that file. The provider restarts its own worker when the file changes at the next synthesis. The idle worker exits after 180 seconds by default. In standalone mode restart the process after editing. The check command validates syntax, settings and backend availability. Synthesize a short sample to verify actual weights.

- Required keys are checkpoint (Small v5 safetensors), tokenizer (directory) and codec (weights.pth). Use at most one decoder override, distilled_decoder or fast_decoder.
- language can be ja, zh, auto or raw. The sample weights are Japanese. For Mandarin supply a compatible Chinese checkpoint via zh_checkpoint. ja_checkpoint can also override the primary model. Auto chooses Japanese for kana and Mandarin for Han without kana. Changing checkpoints releases the previous model. G2P alone cannot teach a model a language.
- backend is auto, cpu or mlx. Optional threads 1–128, steps 1–64 (omit for model defaults), low_ram boolean, seed unsigned 64-bit, speed 0.5–2, idle_seconds 10–3600. Voice request speed multiplies engine speed and is clamped to 0.5–2.
- voices maps named IDs to objects. Set default_voice to one ID. Each entry may use a reference WAV or .irospk (reference), optional style_caption and, on compatible RF weights without a reference, voice_caption. MeanFlow does not accept voice_caption. Example entry under voices follows below.
- Standard input is one JSON request per line. Required text (up to 4096 characters) and output WAV path. Optional voice ID, speed, language and instructions. Standard output returns one JSON reply per request with ok, backend, samples and sample_rate or error. Closing stdin ends the worker.

~~~json
{"reader": {"reference":"voices/reader.wav","style_caption":"穏やかに"}}
~~~

## Source and notices

The Rust CPU kernels, model readers, dictionaries and tests in crates/iro-cpu and crates/iro-model are adapted from [creegon2/irodori-rs](https://github.com/creegon2/irodori-rs/tree/2a9b70739f1c7ebfcc7ceabaabe7fd1b6373742c) © 2026 creegon2. The Irodori component and its derivatives are distributed separately under the included **LicenseRef-MITNC-1.0**, including Section 2 exclusions. This differs from standard MIT. Preserve the full LICENSE when redistributing. Apple builds include MLX and metal-cpp notices under licenses/.

Build inside irodori-tts with cargo build --locked --release. On Apple Silicon add --features mlx and set MACOSX_DEPLOYMENT_TARGET=14.0. This reuses the repository's pinned qwen3-tts/mlx/build.py. It needs Xcode command line tools and Python 3.
