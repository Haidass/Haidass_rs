#!/usr/bin/env python3
"""Build the Umeko offline Q8 image bundle from verified release assets."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
RELEASES = "https://github.com/Haidass/Haidass_rs/releases"
ENGINE = "engine-v0.5.0"
PROVIDER = "haidass-image-q8-umeko-provider-latest.zip"
PROVIDER_HASH = "a98d1281d6b7155600ed2833d658d91f49628d906cc290f9e268e0297420883e"
ENGINE_ASSETS = {
    "macos-arm64": ("aarch64-apple-darwin.tar.gz", "b8a9c2e9bdfa29ba41c76b33e88c917643fdd9744f20bcf53e8459a2d8ef1db3"),
    "linux-x86_64": ("x86_64-unknown-linux-gnu.tar.gz", "87f2cf7159fa8279d249e8e8668edc77c0016a3b3388b16f20c5bcfaff49f7c2"),
    "windows-x86_64": ("x86_64-pc-windows-msvc.zip", "a6913a574b1d8a126d3973738a4810c1ba41768c142dcc01eba51d3574a5465f"),
}
ASSET_LIMIT = 2 * 1024 ** 3
PROVIDER_LIMIT = 20 * 1024 ** 2


def sha256(file):
    digest = hashlib.sha256()
    while block := file.read(8 * 1024 * 1024):
        digest.update(block)
    return digest.hexdigest()


def digest(path):
    with path.open("rb") as handle:
        return sha256(handle)


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Bad SHA-256 for {path.name}")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def engine_files(path, binary):
    wanted = {binary, "BUILD-INFO.txt"}
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            return {PurePosixPath(name).name: archive.read(name)
                    for name in archive.namelist() if PurePosixPath(name).name in wanted}
    with tarfile.open(path) as archive:
        return {PurePosixPath(info.name).name: archive.extractfile(info).read()
                for info in archive if info.isfile() and PurePosixPath(info.name).name in wanted}


def pack_provider(args, temporary):
    check(args.provider_base, PROVIDER_HASH)
    folder = temporary / "source"
    with zipfile.ZipFile(args.provider_base) as archive:
        archive.extractall(folder)
    assets_path = folder / "assets.json"
    assets = json.loads(assets_path.read_text())
    sources = {}
    revision = None
    for platform, (suffix, expected) in ENGINE_ASSETS.items():
        name = f"haidass-image-rs-{ENGINE.removeprefix('engine-')}-{suffix}"
        source = args.engines / name
        check(source, expected)
        binary = assets["engines"][platform]["name"]
        files = engine_files(source, binary)
        target = folder / "engines" / platform / binary
        target.write_bytes(files[binary])
        target.chmod(0o755)
        info = files["BUILD-INFO.txt"]
        (folder / "notices" / f"BUILD-INFO-{platform}.txt").write_bytes(info)
        sha = next(line.removeprefix("Source revision: ") for line in info.decode().splitlines()
                   if line.startswith("Source revision: "))
        if revision not in (None, sha):
            raise ValueError("Engine archives were built from different commits")
        revision = sha
        assets["engines"][platform] = dict(name=binary, sha256=digest(target),
                                          archive=name, archiveSha256=expected)
        sources[platform] = dict(url=f"{RELEASES}/download/{ENGINE}/{name}", sha256=expected)
    assets["sourceCommit"] = revision
    assets["engineRelease"] = ENGINE
    assets["coreml"] = dict(cache="coreml-512-256-v1", helperSha256=digest(args.helper))
    write_json(assets_path, assets)

    shutil.copyfile(ROOT / "coreml_provider.py", folder / "scripts/coreml_provider.py")
    shutil.copytree(args.templates, folder / "coreml/templates")
    helper = folder / "coreml/prepare-coreml"
    shutil.copyfile(args.helper, helper)
    helper.chmod(0o755)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(version="0.2.0", entrypoint="scripts/coreml_provider.py:create_provider",
                    description="Offline image generation. Core ML on macOS 15+ Apple Silicon at 512 × 512. CPU on Windows, Linux and other supported size settings.",
                    **{"提示词说明": "此模型仅支持英文提示词"})
    write_json(manifest_path, manifest)
    config_path = folder / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["提示词说明"] = "此模型仅支持英文提示词"
    write_json(config_path, config)
    schema_path = folder / "config.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema.setdefault("properties", {})["提示词说明"] = {
        "type": "string",
        "title": "提示词说明",
        "description": "给模型阅读的当前供应商提示词模板 / Prompt guide for the chat model",
        "default": "此模型仅支持英文提示词",
    }
    write_json(schema_path, schema)
    with (folder / "PROVIDER.md").open("a", encoding="utf-8") as out:
        out.write("\n## 0.2.0 Core ML on macOS\n\n"
                  "At 512 × 512 on macOS 15 or newer, the Provider prepares Core ML stages "
                  "locally from the supplied weights and caches them for later requests. "
                  "It supports both base generation and Writing LoRA. "
                  "The Rust CPU backend handles other resolutions and systems, and an unavailable Core ML backend.\n")
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    if sum(path.stat().st_size for path in files) > PROVIDER_LIMIT:
        raise ValueError("Provider ZIP exceeds Umeko's 20 MiB expanded package limit")
    output = temporary / PROVIDER
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for file in files:
            archive.write(file, file.relative_to(folder).as_posix())
    print("Provider bytes:", output.stat().st_size, flush=True)
    return output, assets, sources


def build(args):
    with tempfile.TemporaryDirectory(prefix="umeko-provider-") as work:
        package, assets, engines = pack_provider(args, Path(work))
        expected = {f"weights/{asset['archive']}": asset for asset in assets["weights"]}
        with zipfile.ZipFile(args.weight_layer) as layer:
            if {entry.filename for entry in layer.infolist()} != set(expected):
                raise ValueError("Unexpected entries in the weight ZIP layer")
            for name, asset in expected.items():
                with layer.open(name) as weight:
                    if sha256(weight) != asset["archiveSha256"]:
                        raise ValueError(f"Bad archive inside the weight ZIP layer: {name}")
        with args.weight_layer.open("rb") as source, args.output.open("xb") as target:
            shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
        manifests = {f"provider/{PROVIDER}": digest(package),
                     **{name: asset["archiveSha256"] for name, asset in expected.items()}}
        with zipfile.ZipFile(args.output, "a", zipfile.ZIP_DEFLATED) as archive:
            archive.write(ROOT / "offline-setup.md", "AGENTS.md")
            archive.write(package, f"provider/{PROVIDER}", compress_type=zipfile.ZIP_STORED)
            archive.writestr("SHA256SUMS.txt", "".join(f"{sha}  {name}\n" for name, sha in sorted(manifests.items())))
            sources = dict(
                providerVersion="0.2.0", engineCommit=assets["sourceCommit"], engines=engines,
                originalProviderSha256=PROVIDER_HASH, weightsRelease="weights-v0.1.0",
                weights={name: {"sha256": asset["archiveSha256"],
                                "url": f"{RELEASES}/download/weights-v0.1.0/{asset['archive']}"}
                         for name, asset in expected.items()},
            )
            archive.writestr("SOURCES.json", json.dumps(sources, indent=2) + "\n")
        if args.output.stat().st_size >= ASSET_LIMIT:
            raise ValueError("The result exceeds GitHub's 2 GiB per-asset limit")
        checksum = args.output.with_name(args.output.name + ".sha256")
        checksum.write_text(f"{digest(args.output)}  {args.output.name}\n")
        print(args.output, args.output.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("provider-base", "weight-layer", "engines", "templates", "helper", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    build(parser.parse_args())
