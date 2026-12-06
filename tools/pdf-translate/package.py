"""Build release assets for the HAIDASS PDF Translate pure-Rust engine and its layout weights."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
MODEL_TAG = "pdf-translate-weights-v0.1.0"
MODEL_ID = "doclayout-yolo-docstructbench-imgsz1024"
MODEL_FILE = "doclayout_yolo_docstructbench_imgsz1024.onnx"
MODEL_URL = (
    "https://huggingface.co/wybxc/DocLayout-YOLO-DocStructBench-onnx/resolve/main/"
    "doclayout_yolo_docstructbench_imgsz1024.onnx"
)
MODEL_SHA256 = "fece9af02f618b603ff7921ccec6861d13e7e1f9830e091dfb7e8ad9311e5b21"
MODEL_SOURCE = "https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench"

TARGETS = (
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "x86_64-unknown-linux-gnu",
    "x86_64-pc-windows-msvc",
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_download(url: str, expected: str, path: Path) -> Path:
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as src, temp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if sha256(temp) != expected:
            raise ValueError(f"SHA-256 mismatch for {url}")
        temp.replace(path)
    elif sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def checksum_line(path: Path) -> str:
    return f"{sha256(path)}  {path.name}\n"


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def zip_tree(archive: Path, folder: Path) -> None:
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as bundle:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                entry = zipfile.ZipInfo(path.relative_to(folder.parent).as_posix())
                entry.compress_type = zipfile.ZIP_DEFLATED
                entry.external_attr = (0o100000 | (path.stat().st_mode & 0o777)) << 16
                with path.open("rb") as src, bundle.open(entry, "w") as dst:
                    shutil.copyfileobj(src, dst)


def copy_rust_licenses(target: str, folder: Path) -> None:
    metadata = json.loads(
        subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--locked",
                "--format-version",
                "1",
                "--manifest-path",
                str(ROOT / "pdf-translate/Cargo.toml"),
                "--filter-platform",
                target,
            ]
        )
    )
    packages = {package["id"]: package for package in metadata["packages"]}
    graph = {node["id"]: node["deps"] for node in metadata["resolve"]["nodes"]}
    root = metadata["resolve"]["root"]
    seen = {root}
    pending = [root]
    while pending:
        node = pending.pop()
        for dep in graph[node]:
            if dep["pkg"] in seen or not any(kind["kind"] is None for kind in dep["dep_kinds"]):
                continue
            seen.add(dep["pkg"])
            pending.append(dep["pkg"])
            package = packages[dep["pkg"]]
            source = Path(package["manifest_path"]).parent
            destination = folder / f'{package["name"]}-{package["version"]}'
            for path in source.iterdir():
                if path.is_file() and path.name.upper().startswith(("LICENSE", "COPYING", "NOTICE")):
                    destination.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, destination / path.name)


def package_weights(args: argparse.Namespace) -> None:
    if args.tag and args.tag != MODEL_TAG:
        raise ValueError(f"weights tag must be {MODEL_TAG}")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        onnx_path = verified_download(MODEL_URL, MODEL_SHA256, args.upstream or work / MODEL_FILE)
        folder = work / MODEL_ID
        folder.mkdir()
        shutil.copyfile(onnx_path, folder / MODEL_FILE)
        (folder / "NOTICE.txt").write_text(
            "DocLayout-YOLO DocStructBench ONNX weights (AGPL-3.0 upstream).\n"
            f"Model source: {MODEL_SOURCE}\n"
            f"ONNX export: {MODEL_URL}\n"
            f"SHA-256: {MODEL_SHA256}\n",
            encoding="utf-8",
        )
        manifest = {
            "schema": 1,
            "release": MODEL_TAG,
            "model": MODEL_ID,
            "format": "doclayout-yolo-onnx-opset19",
            "engine_min_version": "0.1.0",
            "license": "AGPL-3.0",
            "source": MODEL_SOURCE,
            "upstream": {"url": MODEL_URL, "sha256": MODEL_SHA256},
            "files": {
                name: {"bytes": (folder / name).stat().st_size, "sha256": sha256(folder / name)}
                for name in (MODEL_FILE, "NOTICE.txt")
            },
        }
        write_json(folder / "weights-manifest.json", manifest)
        archive = args.out / f"haidass-pdf-translate-{MODEL_TAG.removeprefix('pdf-translate-')}-{MODEL_ID}.zip"
        zip_tree(archive, folder)
        manifest["archive"] = {"file": archive.name, "bytes": archive.stat().st_size, "sha256": sha256(archive)}
        manifest_path = args.out / "weights-manifest.json"
        write_json(manifest_path, manifest)
        (args.out / "SHA256SUMS.txt").write_bytes(
            (checksum_line(archive) + checksum_line(manifest_path)).encode("ascii")
        )
        print(archive)


def package_engine(args: argparse.Namespace) -> None:
    with (ROOT / "pdf-translate/Cargo.toml").open("rb") as config:
        version = tomllib.load(config)["package"]["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version) or (
        args.tag and args.tag != f"pdf-translate-engine-v{version}"
    ):
        raise ValueError("PDF Translate engine tag must match the Cargo package version")
    stem = f"haidass-pdf-translate-v{version}-{args.target}"
    windows = args.target.endswith("-msvc")
    executable = "haidass-pdf-translate.exe" if windows else "haidass-pdf-translate"
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        folder = work / stem
        folder.mkdir()
        shutil.copy2(args.bin_dir / executable, folder / executable)
        (folder / executable).chmod(0o755)
        shutil.copyfile(ROOT / "pdf-translate/README.md", folder / "README.md")
        shutil.copyfile(ROOT / "pdf-translate/Cargo.lock", folder / "Cargo.lock")
        shutil.copyfile(ROOT / "licenses/Apache-2.0.txt", folder / "Apache-2.0.txt")
        copy_rust_licenses(args.target, folder / "licenses")
        (folder / "BUILD-INFO.txt").write_text(
            f"Version: {version}\nTarget: {args.target}\nSource revision: {args.revision}\n",
            encoding="ascii",
        )
        if windows:
            archive = args.out / f"{stem}.zip"
            zip_tree(archive, folder)
        else:
            archive = args.out / f"{stem}.tar.gz"
            with archive.open("wb") as output:
                with gzip.GzipFile(fileobj=output, filename="", mode="wb", mtime=0) as compressed:
                    with tarfile.open(fileobj=compressed, mode="w|") as bundle:
                        for path in sorted(folder.rglob("*")):
                            if not path.is_file():
                                continue
                            name = path.relative_to(folder.parent).as_posix()
                            info = bundle.gettarinfo(str(path), arcname=name)
                            info.uid = info.gid = info.mtime = 0
                            info.uname = info.gname = ""
                            with path.open("rb") as src:
                                bundle.addfile(info, src)
        (args.out / f"{archive.name}.sha256").write_bytes(checksum_line(archive).encode("ascii"))
        print(archive)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    weights = commands.add_parser("weights")
    weights.set_defaults(run=package_weights)
    weights.add_argument("--upstream", type=Path)
    engine = commands.add_parser("engine")
    engine.set_defaults(run=package_engine)
    engine.add_argument("--target", choices=TARGETS, required=True)
    engine.add_argument("--bin-dir", type=Path, required=True)
    engine.add_argument("--revision", default="local")
    for command in (weights, engine):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--tag")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.run(args)


if __name__ == "__main__":
    main()
