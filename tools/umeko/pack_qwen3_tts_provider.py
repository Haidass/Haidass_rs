#!/usr/bin/env python3
"""Build the importable Umeko Speech Provider ZIP for Haidass Qwen3-TTS. Files > 20 MiB are rejected."""
import argparse
from pathlib import Path
import stat
import zipfile

PACKAGE = Path(__file__).resolve().with_name("qwen3_tts_provider")
REPO = PACKAGE.parents[2]
MAX_PACKAGE_BYTES = 20 * 1024 * 1024
PLATFORMS = ("macos-arm64", "macos-x86_64", "linux-x86_64", "linux-arm64", "windows-x86_64")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine", type=Path, required=True, help="Built haidass-qwen3-tts binary"
    )
    parser.add_argument("--platform", choices=PLATFORMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    exe = (
        "haidass-qwen3-tts.exe"
        if args.platform.startswith("windows-")
        else "haidass-qwen3-tts"
    )
    paths = [
        (path.relative_to(PACKAGE).as_posix(), path, 0o644)
        for path in sorted(PACKAGE.rglob("*"))
        if path.is_file()
        and not any(
            part.startswith(".") or part == "__pycache__"
            for part in path.relative_to(PACKAGE).parts
        )
    ]
    paths.append((f"engines/{args.platform}/{exe}", args.engine, 0o755))
    if args.platform == "macos-arm64":
        notice = "licenses/Qwen3-TTS-MLX.txt"
        paths.append((notice, REPO / notice, 0o644))
    for notice in ("THIRD_PARTY_NOTICES.md", "licenses/Apache-2.0.txt"):
        p = REPO / notice
        if p.is_file():
            paths.append((notice, p, 0o644))
    if sum(path.stat().st_size for _, path, _ in paths) > MAX_PACKAGE_BYTES:
        parser.error("Expanded ZIP exceeds Umeko's 20 MiB limit. Strip the engine first.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as stream:
        for name, path, mode in paths:
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG | mode) << 16
            stream.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    print(f"Built {args.output} ({args.output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
