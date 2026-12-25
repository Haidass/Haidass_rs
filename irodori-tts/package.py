"""Produce standalone and Umeko SDK distributions from the same executable."""
import argparse
import hashlib
import json
from pathlib import Path
import stat
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PROVIDER = REPO / "tools/umeko/irodori_provider"
NAME = "haidass-irodori-tts"


def package(binary, platform, dest):
    manifest = json.loads((PROVIDER / "manifest.json").read_text("utf-8"))
    stem = f"{NAME}-v{manifest['version']}-{platform}"
    version = subprocess.check_output([str(binary.resolve()), "--version"], text=True).strip()
    assert version == NAME + " " + manifest["version"] and manifest["id"] == NAME
    files = {name: HERE / name for name in (
        "LICENSE", "README.md", "irodori.example.json", "weights.json", "fetch_weights.py")}
    if platform == "macos-arm64":
        for notice in ("licenses/Qwen3-TTS-MLX.txt", "licenses/Apache-2.0.txt"):
            files[notice] = REPO / notice
        links = subprocess.check_output(["otool", "-L", binary], text=True)
        assert "Metal.framework" in links and "libmlx" not in links
    dest.mkdir(parents=True, exist_ok=True)
    for provider in (False, True):
        entries = dict(files)
        if provider:
            for name in ("manifest.json", "config.json", "config.schema.json", "scripts/provider.py"):
                entries[name] = PROVIDER / name
            entries[f"engines/{platform}/{binary.name}"] = binary
            assert sum(p.stat().st_size for p in entries.values()) <= 20 * 1024 * 1024
        else:
            entries[binary.name] = binary
        target = dest / (stem + ("-provider.zip" if provider else ".zip"))
        with zipfile.ZipFile(target, "w") as out:
            for name, path in sorted(entries.items()):
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | (0o755 if path == binary else 0o644)) << 16
                out.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(target) as archive:
            assert archive.testzip() is None
        print(hashlib.sha256(target.read_bytes()).hexdigest(), target.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("platform", choices=["windows-x86_64", "linux-x86_64", "macos-arm64"])
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    package(args.binary, args.platform, args.dest)
