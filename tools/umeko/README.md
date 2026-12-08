# Build the Umeko offline image bundle

This recipe builds a Q8 Umeko All-in-One ZIP with the current Rust engines, the Umeko Provider, and the two original Q8 archives. The Apple Silicon Provider enables Core ML for 512×512 on macOS 15 or newer. It compiles Core ML stages locally from the selected model bundle. A cache is maintained for each DiT variant.

## Release inputs

- The Q8 Provider ZIP from the `umeko-provider` release, with SHA-256 `a98d1281d6b7155600ed2833d658d91f49628d906cc290f9e268e0297420883e`.
- The three engine archives from [`engine-v0.5.0`](https://github.com/Haidass/Haidass_rs/releases/tag/engine-v0.5.0).
- `haidass-q8.zip` and `haidass-q8-writing.zip` from `weights-v0.1.0`, plus the extracted main `haidass-q8.himg` for preparing the build templates.

The packer checks the published archive checksums. Build-time template preparation uses Core ML Tools. The shipped preparation executable uses the macOS system frameworks.

## Build

Run on Apple Silicon with the macOS command line tools and the export environment from the [Core ML guide](../../docs/coreml.md). Set paths to the release inputs and working directory before running the following commands.

```sh
python tools/coreml/export_dit.py --model "$BASE_HIMG" --compile \
  --tokens 1024 --prefix-tokens 256 --output "$WORK/exported"
python3 tools/umeko/coreml_templates.py "$WORK/exported" "$WORK/templates"
xcrun --sdk macosx clang -arch arm64 -mmacosx-version-min=15.0 -O3 -fobjc-arc \
  tools/umeko/prepare-coreml.m -framework Foundation -framework CoreML \
  -o "$WORK/prepare-coreml"
python3 - "$WEIGHTS" "$WORK/weight-layer.zip" <<'PY'
from pathlib import Path
import sys
import zipfile

weights = Path(sys.argv[1])
with zipfile.ZipFile(sys.argv[2], "x", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    for name in ("haidass-q8.zip", "haidass-q8-writing.zip"):
        archive.write(weights / name, "weights/" + name)
PY
python3 tools/umeko/pack_all_in_one.py --provider-base "$ORIGINAL_PROVIDER_ZIP" \
  --weight-layer "$WORK/weight-layer.zip" --engines "$ENGINE_ARCHIVES" \
  --templates "$WORK/templates" --helper "$WORK/prepare-coreml" \
  --output "$WORK/umkeo-image-gen.zip"
```

The build emits the bundle and a SHA-256 file. The ZIP contains the deployment guide, checksums of the inner archives, and release provenance.
