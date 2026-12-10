#!/usr/bin/env python3
"""Build lossless BF16 weights release, Umeko BF16 Provider, and All-in-One bundles."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
RELEASES = "https://github.com/Haidass/Haidass_Image_rs/releases"
PART_SPLIT_BYTES = 1_717_986_918  # ~1.60 GiB (well below GitHub's 2 GiB per-asset limit)
ASSET_LIMIT = 2 * 1024 ** 3
PROVIDER_LIMIT = 20 * 1024 ** 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_sha256_sidecar(path: Path) -> str:
    digest = sha256_file(path)
    path.with_name(path.name + ".sha256").write_text(f"{digest}  {path.name}\n", encoding="ascii")
    return digest


def build_bf16_readme(filename: str, raw_sha: str, extra: str = "") -> str:
    return f"""# Built with Qwen

File: {filename}

This HIMG0001 file is a lossless native-precision Rust-converted derivative
(BF16 for DiT and Qwen3-0.6B weights, FP32 for all normalization layers,
dit_norm_precision remainders, and the Qwen-Image-2.1 VAE decoder; computed
with full FP32 accumulation and exact FP32 attention). It requires
HAIDASS Image Rust engine-v0.3.0 or newer.
{extra}
Use of the Qwen-Image-2.1 VAE material is permitted only for non-commercial
research or evaluation under the included Qwen Research License. This
distribution does not grant commercial-use rights from that upstream.
See the included MODEL-PROVENANCE.md and component license texts.

Raw model SHA-256: {raw_sha}
"""


WEIGHTS_NOTICE = (
    "Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, "
    "Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights Reserved.\n"
)


def add_common_notices(z: zipfile.ZipFile, readme_text: str) -> None:
    z.writestr("README.txt", readme_text)
    z.writestr("NOTICE.txt", WEIGHTS_NOTICE)
    z.write(ROOT / "docs/model-weights.md", "MODEL-PROVENANCE.md")
    z.write(ROOT / "THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES.md")
    for lic in ("Apache-2.0.txt", "Qwen-Image-2.1-Research.txt", "Qwen3-0.6B-Apache-2.0.txt"):
        z.write(ROOT / "licenses" / lic, f"licenses/{lic}")


def pack_weights(args):
    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    main_path: Path = args.main_himg
    writing_path: Path = args.writing_himg

    print("Hashing raw BF16 .himg files...", flush=True)
    main_bytes = main_path.stat().st_size
    main_sha = sha256_file(main_path)
    writing_bytes = writing_path.stat().st_size
    writing_sha = sha256_file(writing_path)

    split_at = min(PART_SPLIT_BYTES, main_bytes // 2)
    part1_bytes = split_at
    part2_bytes = main_bytes - split_at

    # Stream split main_himg into two < 2 GiB ZIP archives (ZIP_STORED for fast local unpacking)
    part1_zip = out_dir / "haidass-bf16-part1.zip"
    part2_zip = out_dir / "haidass-bf16-part2.zip"
    writing_zip = out_dir / "haidass-bf16-writing.zip"

    split_note = (
        "\nBecause GitHub Releases limits individual assets to 2 GiB, `haidass-bf16.himg`\n"
        "is split into two parts (`haidass-bf16-part1.zip` + `haidass-bf16-part2.zip`).\n"
        "The Umeko BF16 Provider verifies and reassembles both parts automatically.\n"
        "For CLI use, extract both parts and join them:\n"
        "  Windows: copy /b haidass-bf16.himg.part1 + haidass-bf16.himg.part2 haidass-bf16.himg\n"
        "  macOS/Linux: cat haidass-bf16.himg.part1 haidass-bf16.himg.part2 > haidass-bf16.himg\n"
    )

    print("Creating haidass-bf16-part1.zip and haidass-bf16-part2.zip...", flush=True)
    with main_path.open("rb") as src:
        with zipfile.ZipFile(part1_zip, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z1:
            add_common_notices(z1, build_bf16_readme("haidass-bf16.himg (part 1 of 2)", main_sha, split_note))
            d1 = hashlib.sha256()
            with z1.open("haidass-bf16.himg.part1", "w", force_zip64=True) as dst:
                rem = part1_bytes
                while rem > 0:
                    chunk = src.read(min(8 * 1024 * 1024, rem))
                    if not chunk:
                        raise RuntimeError("Unexpected EOF writing part1")
                    d1.update(chunk)
                    dst.write(chunk)
                    rem -= len(chunk)
            part1_member_sha = d1.hexdigest()

        with zipfile.ZipFile(part2_zip, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z2:
            add_common_notices(z2, build_bf16_readme("haidass-bf16.himg (part 2 of 2)", main_sha, split_note))
            d2 = hashlib.sha256()
            with z2.open("haidass-bf16.himg.part2", "w", force_zip64=True) as dst:
                rem = part2_bytes
                while rem > 0:
                    chunk = src.read(min(8 * 1024 * 1024, rem))
                    if not chunk:
                        raise RuntimeError("Unexpected EOF writing part2")
                    d2.update(chunk)
                    dst.write(chunk)
                    rem -= len(chunk)
            part2_member_sha = d2.hexdigest()

    print("Creating haidass-bf16-writing.zip...", flush=True)
    with zipfile.ZipFile(writing_zip, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zw:
        add_common_notices(zw, build_bf16_readme("haidass-bf16-writing.himg", writing_sha))
        zw.write(writing_path, "haidass-bf16-writing.himg")

    for p in (part1_zip, part2_zip, writing_zip):
        if p.stat().st_size >= ASSET_LIMIT:
            raise ValueError(f"{p.name} exceeds 2 GiB GitHub asset limit: {p.stat().st_size}")

    p1_zip_sha = sha256_file(part1_zip)
    p2_zip_sha = sha256_file(part2_zip)
    w_zip_sha = sha256_file(writing_zip)

    manifest = {
        "format": "HIMG0001",
        "quant": "bf16",
        "compatibleEngine": args.engine_release,
        "assets": [
            {
                "model": "haidass-bf16.himg",
                "modelBytes": main_bytes,
                "modelSha256": main_sha,
                "parts": [
                    {
                        "archive": part1_zip.name,
                        "archiveBytes": part1_zip.stat().st_size,
                        "archiveSha256": p1_zip_sha,
                        "member": "haidass-bf16.himg.part1",
                        "memberBytes": part1_bytes,
                        "memberSha256": part1_member_sha,
                    },
                    {
                        "archive": part2_zip.name,
                        "archiveBytes": part2_zip.stat().st_size,
                        "archiveSha256": p2_zip_sha,
                        "member": "haidass-bf16.himg.part2",
                        "memberBytes": part2_bytes,
                        "memberSha256": part2_member_sha,
                    },
                ],
            },
            {
                "archive": writing_zip.name,
                "archiveBytes": writing_zip.stat().st_size,
                "archiveSha256": w_zip_sha,
                "model": "haidass-bf16-writing.himg",
                "modelBytes": writing_bytes,
                "modelSha256": writing_sha,
            },
        ],
    }
    write_json(out_dir / "weights-manifest.json", manifest)

    sums = [
        (p1_zip_sha, part1_zip.name),
        (p2_zip_sha, part2_zip.name),
        (w_zip_sha, writing_zip.name),
    ]
    (out_dir / "SHA256SUMS.txt").write_text(
        "".join(f"{h}  {n}\n" for h, n in sorted(sums, key=lambda x: x[1])),
        encoding="ascii",
    )
    print("Packed BF16 weights successfully into", out_dir, flush=True)


BF16_WEIGHTS_PY = '''"""Install lossless BF16 research weights (single or multi-part ZIPs) from pinned release assets."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

from umeko_provider_sdk import ProviderError


PACKAGE = Path(__file__).resolve().parents[1]
ASSETS = json.loads((PACKAGE / "assets.json").read_text(encoding="utf-8"))
WEIGHTS_URL = f"https://github.com/Haidass/Haidass_Image_rs/releases/download/{ASSETS['weightsRelease']}/"
CHUNK_SIZE = 1024 * 1024


def _stream(source, target, expected, cancelled, digest=None):
    if digest is None:
        digest = hashlib.sha256()
    total = 0
    while chunk := source.read(CHUNK_SIZE):
        cancelled()
        total += len(chunk)
        if total > expected:
            raise ProviderError("权重文件大小与官方清单不符 / Unexpected weight file size")
        digest.update(chunk)
        if target is not None:
            target.write(chunk)
    return total, digest.hexdigest()


def _verify(source, size, expected_sha, cancelled):
    source.seek(0)
    if _stream(source, None, size, cancelled) != (size, expected_sha):
        raise ProviderError("权重校验失败，请使用 Haidass 官方 BF16 ZIP / Weight checksum mismatch")
    source.seek(0)


def _archive_entries(asset):
    if "parts" in asset:
        return asset["parts"]
    return [
        {
            "archive": asset["archive"],
            "archiveBytes": asset["archiveBytes"],
            "archiveSha256": asset["archiveSha256"],
            "member": asset["model"],
            "memberBytes": asset["modelBytes"],
            "memberSha256": asset["modelSha256"],
        }
    ]


class Weights:
    def __init__(self, context, cancelled):
        self.context = context
        self.cancelled = cancelled
        self.directory = context.state_dir / f"{ASSETS['weightsRelease']}-bf16"

    def status(self, zh, en):
        callback = self.context.report_status
        if callback is not None:
            callback(en if self.context.language == "en" else zh)

    def path(self, asset):
        return self.directory / asset["model"]

    def installed(self, asset):
        path = self.path(asset)
        marker = path.with_suffix(".verified.json")
        try:
            stat = path.stat()
            return stat.st_size == asset["modelBytes"] and json.loads(marker.read_text(encoding="utf-8")) == {
                "sha256": asset["modelSha256"],
                "mtime_ns": stat.st_mtime_ns,
            }
        except (OSError, ValueError):
            return False

    def ready(self):
        return all(self.installed(asset) for asset in ASSETS["weights"])

    def archive_dir(self, raw):
        if not raw:
            return self.context.state_dir / "weight-archives"
        folder = Path(raw).expanduser()
        if not folder.is_absolute() or str(folder).startswith(("//", chr(92) * 2)):
            raise ProviderError("请输入本地 ZIP 目录的绝对路径 / Use an absolute local path")
        return folder

    def check_available(self, folder):
        missing = []
        for asset in ASSETS["weights"]:
            if self.installed(asset):
                continue
            for entry in _archive_entries(asset):
                if not (folder / entry["archive"]).is_file():
                    missing.append(entry)
        if not missing:
            return
        en = self.context.language == "en"
        instructions = (
            f"BF16 weights not ready. Download these official ZIPs to {folder} without unpacking. "
            "Verify SHA-256 and retry image_gen; the Provider verifies, joins, and unpacks locally."
            if en else
            f"BF16 无损权重未就绪。请把以下官方 ZIP 下载到 {folder}（不要解压）。"
            "核对 SHA-256 后重试 image_gen，Provider 会在本地自动校验、合并并解包。"
        )
        cleanup = (
            "After the first successful generation, verify the output and remove only this setup's downloaded ZIPs "
            "and temporary extraction directories that are no longer needed. Keep the active engine, installed weights and generated output."
            if en else
            "首次生成成功并确认结果可用后，仅清理本次部署下载且已不再需要的 ZIP 和临时解包目录。保留正在使用的引擎、已解包权重及生成结果。"
        )
        links = "\\n".join(WEIGHTS_URL + e["archive"] + " · SHA-256 " + e["archiveSha256"] for e in missing)
        raise ProviderError(f"MODEL_NOT_READY: {instructions}\\n{links}\\n{cleanup}")

    def install(self, folder):
        self.check_available(folder)
        self.directory.mkdir(parents=True, exist_ok=True)
        for asset in ASSETS["weights"]:
            self.cancelled()
            if self.installed(asset):
                continue
            entries = _archive_entries(asset)
            for entry in entries:
                name = entry["archive"]
                self.status(f"正在校验 {name}", f"Verifying {name}")
                with (folder / name).open("rb") as source:
                    _verify(source, entry["archiveBytes"], entry["archiveSha256"], self.cancelled)
            self.extract(folder, asset, entries)

    def extract(self, folder, asset, entries):
        path = self.path(asset)
        self.status(f"正在解包并合并 {path.name}", f"Unpacking {path.name}")
        with tempfile.TemporaryDirectory(prefix=".weight-", dir=self.directory) as temporary:
            output = Path(temporary) / path.name
            whole_digest = hashlib.sha256()
            written = 0
            with output.open("xb") as target:
                for entry in entries:
                    with zipfile.ZipFile(folder / entry["archive"]) as archive:
                        members = [
                            m for m in archive.infolist()
                            if not m.is_dir() and PurePosixPath(m.filename).name == entry["member"]
                        ]
                        if len(members) != 1 or members[0].file_size != entry["memberBytes"]:
                            raise ProviderError("权重 ZIP 内容与官方清单不符 / Unexpected weight archive contents")
                        part_digest = hashlib.sha256()
                        with archive.open(members[0]) as src:
                            part_total = 0
                            while chunk := src.read(CHUNK_SIZE):
                                self.cancelled()
                                part_total += len(chunk)
                                if part_total > entry["memberBytes"]:
                                    raise ProviderError("权重分片大小超出预期 / Weight part size mismatch")
                                part_digest.update(chunk)
                                whole_digest.update(chunk)
                                target.write(chunk)
                        if (part_total, part_digest.hexdigest()) != (entry["memberBytes"], entry["memberSha256"]):
                            raise ProviderError("解包分片校验失败 / Extracted weight part checksum mismatch")
                        written += part_total
            if (written, whole_digest.hexdigest()) != (asset["modelBytes"], asset["modelSha256"]):
                raise ProviderError("合并后的模型校验失败 / Assembled model checksum mismatch")
            self.cancelled()
            output.replace(path)
            marker = Path(temporary) / "verified.json"
            marker.write_text(
                json.dumps({"sha256": asset["modelSha256"], "mtime_ns": path.stat().st_mtime_ns}),
                encoding="utf-8",
            )
            marker.replace(path.with_suffix(".verified.json"))
'''


BF16_PROVIDER_PY = '''"""Haidass Image BF16 lossless full-precision CPU Provider for Umeko Desktop."""
import hashlib
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import zipfile

from umeko_provider_sdk import Provider, ProviderError

from .weights import ASSETS, PACKAGE, Weights


MODEL = "haidass-image-bf16"
PRESETS = {"fast": "fast", "balanced": "balanced", "quality": "quality",
           "low": "fast", "medium": "balanced", "high": "quality"}
QUOTES = re.compile(
    '"([^"\\n]+)"|\u201c([^\u201d\\n]+)\u201d|\u300c([^\u300d\\n]+)\u300d|'
    "\u300e([^\u300f\\n]+)\u300f|'([^'\\n]+)'|\u2018([^\u2019\\n]+)\u2019"
)
MAX_PNG = 32 * 1024 * 1024


def _writing_prompt(prompt):
    """Match the Rust engine's writing-LoRA routing, including word apostrophes."""
    def word(char):
        return char.isalnum() or char == "_"

    for match in QUOTES.finditer(prompt):
        start, end = match.span()
        text = match[0]
        if text[0] == "'" and (
            (start and word(prompt[start - 1])) or (end < len(prompt) and word(prompt[end]))
        ):
            continue
        if text[1:-1].strip():
            return True
    return False


def _supports_coreml(resolution):
    if "coreml" not in ASSETS or resolution != 512 or _target() != "macos-arm64":
        return False
    major = platform.mac_ver()[0].partition(".")[0]
    return major.isdigit() and int(major) >= 15


def _target():
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin" and machine in {"arm64", "aarch64"}:
        return "macos-arm64"
    if machine not in {"x86_64", "amd64"} or system not in {"Linux", "Windows"}:
        raise ProviderError("支持 macOS Apple Silicon 及 Linux 和 Windows x86-64 / Supports macOS Apple Silicon and Linux and Windows x86-64")
    return f"{system.lower()}-x86_64"


def _resolution(size):
    if size in ("", "auto"):
        return 512
    match = re.fullmatch(r"([0-9]{2,4})x([0-9]{2,4})", size) if isinstance(size, str) else None
    if match:
        width, height = map(int, match.groups())
        if width == height and 128 <= width <= 1024 and width % 16 == 0:
            return width
    raise ProviderError("尺寸须为 128–1024 的正方形且边长为 16 的倍数 / Use a square size from 128 to 1024, divisible by 16")


class HaidassBf16Provider(Provider):
    def __init__(self, context):
        super().__init__(context)
        self.weights = Weights(context, self.check_cancelled)
        self.generation_lock = threading.Lock()
        self._compiled_dit = None

    def check_cancelled(self):
        if self.context.cancelled.is_set() or self.context.request_cancelled.is_set():
            raise ProviderError("操作已取消 / Operation cancelled")

    def prepare_coreml(self, prompt):
        writing = _writing_prompt(prompt)
        weight = self.weights.path(ASSETS["weights"][int(writing)])
        prefix = "dit_writing" if writing else "dit"
        config = ASSETS["coreml"]
        assets = PACKAGE / "coreml"
        cache = self.context.state_dir / config["cache"]
        compiled = cache / prefix
        if (compiled / "manifest.json").is_file():
            return compiled

        helper = assets / "prepare-coreml"
        if hashlib.sha256(helper.read_bytes()).hexdigest() != config["helperSha256"]:
            raise OSError("Core ML helper checksum does not match the Provider")
        cache.mkdir(parents=True, exist_ok=True)
        self.weights.status(
            "正在离线编译 BF16 Core ML 模型（首次使用）",
            "Compiling the BF16 Core ML model locally for first use",
        )
        with tempfile.TemporaryDirectory(prefix=".compile-", dir=cache) as workspace:
            temporary = Path(workspace)
            executable = temporary / helper.name
            shutil.copyfile(helper, executable)
            executable.chmod(0o700)
            output = temporary / "model"
            args = [str(executable), str(assets / "templates"), str(weight), prefix, str(output)]
            if self._run_process(args) or not (output / "manifest.json").is_file():
                raise OSError("Core ML preparation failed")
            if compiled.exists():
                compiled.rename(temporary / "previous")
            output.rename(compiled)
        return compiled

    def engine(self):
        platform_dir = _target()
        asset = ASSETS["engines"][platform_dir]
        source = PACKAGE / "engines" / platform_dir / asset["name"]
        target = self.context.state_dir / asset["name"]
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == asset["sha256"]:
            if os.name != "nt":
                target.chmod(0o700)
            return target
        if hashlib.sha256(source.read_bytes()).hexdigest() != asset["sha256"]:
            raise ProviderError("引擎校验失败，请重新导入 ZIP / Engine checksum mismatch")
        with tempfile.TemporaryDirectory(prefix=".engine-", dir=self.context.state_dir) as temporary:
            staged = Path(temporary) / target.name
            shutil.copyfile(source, staged)
            if os.name != "nt":
                staged.chmod(0o700)
            staged.replace(target)
        return target

    def authenticate(self, credentials):
        _target()
        archive_dir = credentials.get("archive_dir", "").strip()
        self.weights.archive_dir(archive_dir)
        self.context.secrets.set("archive_dir", archive_dir)
        return {"label": "Haidass Image BF16 (Local Full-Precision)"}

    def list_models(self, refresh=False):
        _target()
        return [{"id": MODEL}]

    def generate_image(self, model, prompt, parameters):
        if model != MODEL:
            raise ProviderError("未知的 Haidass Image BF16 模型 / Unknown Haidass Image BF16 model")
        _target()
        self.check_cancelled()
        folder = self.weights.archive_dir(self.context.secrets.get("archive_dir", ""))
        self.weights.check_available(folder)
        if parameters.get("format", "") not in ("", "png"):
            raise ProviderError("Haidass 只输出 PNG / Haidass outputs PNG")
        resolution = _resolution(parameters.get("size", ""))
        quality = parameters.get("quality") or self.context.config.get("preset", "quality")
        preset = PRESETS.get(quality) if isinstance(quality, str) else None
        if not preset:
            raise ProviderError("质量选项为 fast、balanced 或 quality / Use fast, balanced or quality")
        threads = self.context.config.get("threads", 0)
        if type(threads) is not int or not 0 <= threads <= 128:
            raise ProviderError("线程数须为 0 至 128，0 为自动 / Set threads to 0–128, with 0 for auto")
        count = parameters.get("count", 1)
        if type(count) is not int or not 1 <= count <= 10:
            raise ProviderError("图片数量应为 1 至 10 / Image count must be 1–10")
        while not self.generation_lock.acquire(timeout=0.2):
            self.check_cancelled()
        try:
            self.check_cancelled()
            if not self.weights.ready():
                self.weights.install(folder)
            return self.render(prompt, resolution, preset, threads, count)
        except zipfile.BadZipFile:
            raise ProviderError("BF16 权重 ZIP 损坏，请重新下载官方 ZIP / Invalid BF16 archive") from None
        except OSError:
            raise ProviderError("无法运行 Haidass CPU 引擎 / Could not run the Haidass CPU engine") from None
        finally:
            self.generation_lock.release()

    def render(self, prompt, resolution, preset, threads, count):
        backend = self.context.config.get("backend", "auto")
        if backend not in ("auto", "cpu"):
            raise ProviderError("后端选项为 auto 或 cpu / Set backend to auto or cpu")
        if backend == "auto" and _supports_coreml(resolution):
            try:
                self._compiled_dit = self.prepare_coreml(prompt)
            except OSError:
                self.weights.status(
                    "Core ML 准备失败，改用全精度 CPU",
                    "Core ML preparation failed; falling back to full-precision CPU",
                )
        try:
            engine = self.engine()
            main, writing = (self.weights.path(asset) for asset in ASSETS["weights"])
            args = [str(engine), "--model", str(main), "--writing-model", str(writing),
                    "--resolution", str(resolution), "--preset", preset]
            if threads:
                args.extend(["--threads", str(threads)])
            images = []
            with tempfile.TemporaryDirectory(prefix="generate-", dir=self.context.state_dir) as folder:
                for number in range(count):
                    self.check_cancelled()
                    output = Path(folder) / f"image-{number}.png"
                    command = [*args, "--output", str(output), "--seed", str(secrets.randbits(63)), "--", prompt]
                    code = self.run_engine(command)
                    if code or not output.is_file() or not 0 < output.stat().st_size <= MAX_PNG:
                        raise ProviderError(f"Haidass 引擎生成失败（退出码 {code}） / Haidass generation failed (exit {code})")
                    images.append({"data": output.read_bytes(), "mimeType": "image/png"})
            return images
        finally:
            self._compiled_dit = None

    def run_engine(self, command):
        if self._compiled_dit is not None:
            prompt_index = command.index("--")
            options = ["--coreml-dit", str(self._compiled_dit)]
            code = self._run_process(command[:prompt_index] + options + command[prompt_index:])
            if code == 0:
                return code
            self.weights.status(
                "Core ML 运行失败，改用全精度 CPU",
                "Core ML inference failed; falling back to full-precision CPU",
            )
            self._compiled_dit = None
        return self._run_process(command)

    def _run_process(self, command):
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, creationflags=flags) as process:
            try:
                while process.poll() is None:
                    self.check_cancelled()
                    try:
                        process.wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        continue
                self.check_cancelled()
                return process.returncode
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()


def create_provider(context):
    return HaidassBf16Provider(context)
'''


def engine_files(path: Path, wanted: set[str]):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            return {
                PurePosixPath(name).name: archive.read(name)
                for name in archive.namelist()
                if PurePosixPath(name).name in wanted
            }
    with tarfile.open(path) as archive:
        return {
            PurePosixPath(info.name).name: archive.extractfile(info).read()
            for info in archive
            if info.isfile() and PurePosixPath(info.name).name in wanted
        }


def zip_write_bytes(
    archive: zipfile.ZipFile,
    arcname: str,
    data: bytes,
    *,
    executable: bool = False,
    compress_type: int = zipfile.ZIP_DEFLATED,
):
    info = zipfile.ZipInfo(arcname)
    info.create_system = 3  # Unix permissions preserved on macOS/Linux
    info.external_attr = ((0o100755 if executable else 0o100644) << 16)
    info.compress_type = compress_type
    archive.writestr(info, data, compress_type=compress_type)


def pack_all_in_one(args):
    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir: Path = args.weights_dir
    engines_dir: Path = args.engines_dir
    version: str = args.version
    engine_tag = f"engine-v{version}"
    weights_tag = args.weights_release
    has_coreml = bool(args.coreml_templates and args.coreml_helper)
    if bool(args.coreml_templates) != bool(args.coreml_helper):
        raise ValueError("--coreml-templates and --coreml-helper must be supplied together")

    w_manifest = json.loads((weights_dir / "weights-manifest.json").read_text(encoding="utf-8"))

    engine_specs = {
        "macos-arm64": (
            f"haidass-image-rs-v{version}-aarch64-apple-darwin.tar.gz",
            "haidass-infer",
            ("haidass-infer", "haidass-convert", "haidass-bench", "BUILD-INFO.txt"),
        ),
        "linux-x86_64": (
            f"haidass-image-rs-v{version}-x86_64-unknown-linux-gnu.tar.gz",
            "haidass-infer",
            ("haidass-infer", "haidass-convert", "haidass-bench", "BUILD-INFO.txt"),
        ),
        "windows-x86_64": (
            f"haidass-image-rs-v{version}-x86_64-pc-windows-msvc.zip",
            "haidass-infer.exe",
            ("haidass-infer.exe", "haidass-convert.exe", "haidass-bench.exe", "BUILD-INFO.txt"),
        ),
    }

    provider_zip = out_dir / "haidass-image-bf16-umeko-provider-latest.zip"
    engines_meta = {}
    engines_sources = {}
    standalone_engine_files: list[tuple[str, bytes, bool]] = []
    revision = None

    with tempfile.TemporaryDirectory(prefix="bf16-provider-") as work:
        folder = Path(work) / "pkg"
        (folder / "scripts").mkdir(parents=True)
        (folder / "notices").mkdir(parents=True)

        for plat, (arch_name, bin_name, wanted_list) in engine_specs.items():
            arch_path = engines_dir / arch_name
            arch_sha = sha256_file(arch_path)
            files = engine_files(arch_path, set(wanted_list))
            pdir = folder / "engines" / plat
            pdir.mkdir(parents=True)
            bin_path = pdir / bin_name
            bin_path.write_bytes(files[bin_name])
            bin_path.chmod(0o755)
            info = files["BUILD-INFO.txt"]
            (folder / "notices" / f"BUILD-INFO-{plat}.txt").write_bytes(info)
            for fname in wanted_list:
                is_exec = (plat != "windows-x86_64") and fname.startswith("haidass-")
                standalone_engine_files.append((f"engines/{plat}/{fname}", files[fname], is_exec))
            sha = next(
                line.removeprefix("Source revision: ").strip()
                for line in info.decode().splitlines()
                if line.startswith("Source revision: ")
            )
            if revision not in (None, sha):
                raise ValueError(f"Engine archives built from different commits: {revision} vs {sha}")
            revision = sha
            engines_meta[plat] = {
                "name": bin_name,
                "sha256": sha256_file(bin_path),
                "archive": arch_name,
                "archiveSha256": arch_sha,
            }
            engines_sources[plat] = {
                "url": f"{RELEASES}/download/{engine_tag}/{arch_name}",
                "sha256": arch_sha,
            }

        assets = {
            "sourceCommit": revision,
            "engineRelease": engine_tag,
            "weightsRelease": weights_tag,
            "weights": w_manifest["assets"],
            "engines": engines_meta,
        }
        if has_coreml:
            shutil.copytree(args.coreml_templates, folder / "coreml" / "templates")
            helper_dst = folder / "coreml" / "prepare-coreml"
            shutil.copyfile(args.coreml_helper, helper_dst)
            helper_dst.chmod(0o755)
            assets["coreml"] = {
                "cache": "coreml-512-256-bf16-v1",
                "helperSha256": sha256_file(helper_dst),
            }
        write_json(folder / "assets.json", assets)
        write_json(
            folder / "manifest.json",
            {
                "apiVersion": 1,
                "id": "haidass-image-bf16",
                "version": version,
                "name": "Haidass Image BF16 (Full Precision)",
                "description": (
                    "Lossless BF16+FP32 image generation. Auto Core ML on macOS 15+ Apple Silicon at 512x512 "
                    "(or switch backend to cpu for exact FP32-attention parity); native CPU on Windows and Linux."
                    if has_coreml
                    else "Lossless full-precision BF16+FP32 local CPU image generation (exact match to original PyTorch FP32)."
                ),
                "entrypoint": "scripts/provider.py:create_provider",
                "generationCapabilities": ["image"],
                "提示词说明": "此模型仅支持英文提示词",
                "auth": {
                    "fields": [
                        {
                            "key": "archive_dir",
                            "label": "本地权重 ZIP 目录（可选） / Weight ZIP folder",
                            "required": False,
                            "secret": False,
                        }
                    ]
                },
            },
        )
        write_json(
            folder / "config.json",
            {"preset": "quality", "threads": 0, "backend": "auto", "提示词说明": "此模型仅支持英文提示词"},
        )
        write_json(
            folder / "config.schema.json",
            {
                "type": "object",
                "properties": {
                    "preset": {"type": "string", "enum": ["fast", "balanced", "quality"]},
                    "threads": {"type": "integer"},
                    "backend": {"type": "string", "enum": ["auto", "cpu"]},
                    "提示词说明": {
                        "type": "string",
                        "title": "提示词说明",
                        "description": "给模型阅读的当前供应商提示词模板 / Prompt guide for the chat model",
                        "default": "此模型仅支持英文提示词",
                    },
                },
                "additionalProperties": False,
            },
        )
        (folder / "requirements.txt").write_text("", encoding="utf-8")
        (folder / "scripts" / "provider.py").write_text(BF16_PROVIDER_PY, encoding="utf-8")
        (folder / "scripts" / "weights.py").write_text(BF16_WEIGHTS_PY, encoding="utf-8")
        coreml_note = (
            "\n## macOS 15+ Apple Silicon Core ML 加速\n\n"
            "默认配置 `backend: auto`：在 macOS 15+ Apple Silicon 上生成 512×512 图像时，首次请求会自动从 BF16 权重离线编译并缓存 Core ML DiT（普通生图与写字 LoRA 各自缓存）。"
            "如需在 Mac 上强制使用纯 CPU BF16+FP32 逐像素一致模式，可将配置中的 `backend` 改为 `cpu`。\n"
            if has_coreml
            else ""
        )
        (folder / "PROVIDER.md").write_text(
            f"""# Haidass Image BF16 (Full Precision) · Umeko Desktop

在 macOS Apple Silicon（arm64）、Windows 和 Linux x86-64 上使用**原生无损 BF16 权重**（FP32 Norm/VAE + 纯 FP32 注意力，CPU 与原版 PyTorch FP32 逐像素一致）离线生成 PNG，无需 API Key。

1. 打开「设置 → 账号与供应商 → 多模态模型选项 → 图像生成 → 添加供应商」，导入此 ZIP。
2. 点击「登录并刷新模型」，填好本地权重 ZIP 目录（或留空，按提示下载 3 个官方 ZIP 到目标目录，无需解压）。
3. 将 `haidass-image-bf16` 设为图像生成默认模型。质量默认 `quality`（严格 50 步原版效果），也可切到 `balanced`（28 步提速约 3×，保持原版构图和锐利细节）。
4. 建议预留至少 12 GB 磁盘空间用于存放、合并解包权重及（macOS 可选）Core ML 缓存。
{coreml_note}
[官方引擎 ({engine_tag})]({RELEASES}/tag/{engine_tag}) · [官方无损权重 ({weights_tag})]({RELEASES}/tag/{weights_tag})
""",
            encoding="utf-8",
        )
        (folder / "notices" / "WEIGHTS-NOTICE.txt").write_text(WEIGHTS_NOTICE, encoding="utf-8")
        shutil.copyfile(ROOT / "THIRD_PARTY_NOTICES.md", folder / "notices" / "THIRD_PARTY_NOTICES.md")
        shutil.copyfile(ROOT / "docs/model-weights.md", folder / "notices" / "model-weights.md")
        for lic in ("Apache-2.0.txt", "Qwen-Image-2.1-Research.txt", "Qwen3-0.6B-Apache-2.0.txt"):
            shutil.copyfile(ROOT / "licenses" / lic, folder / "notices" / lic)

        files = sorted(p for p in folder.rglob("*") if p.is_file())
        expanded = sum(p.stat().st_size for p in files)
        if expanded > PROVIDER_LIMIT:
            raise ValueError(f"Provider ZIP exceeds Umeko's 20 MiB expanded package limit: {expanded}")
        with zipfile.ZipFile(provider_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in files:
                rel = f.relative_to(folder).as_posix()
                is_exec = rel.startswith("engines/macos-arm64/") or rel.startswith("engines/linux-x86_64/") or rel == "coreml/prepare-coreml"
                zip_write_bytes(z, rel, f.read_bytes(), executable=is_exec, compress_type=zipfile.ZIP_DEFLATED)

    provider_sha = write_sha256_sidecar(provider_zip)
    print(f"Built Provider: {provider_zip.name} ({provider_zip.stat().st_size} bytes, expanded {expanded} bytes, coreml={has_coreml})", flush=True)

    # Collect weight archives & checksums
    weight_archives = [
        weights_dir / "haidass-bf16-part1.zip",
        weights_dir / "haidass-bf16-part2.zip",
        weights_dir / "haidass-bf16-writing.zip",
    ]
    weight_shas = {p.name: sha256_file(p) for p in weight_archives}

    coreml_agents_note = (
        "在 macOS 15 或更新版本的 Apple Silicon Mac 上，512×512 生图默认（`backend: auto`）会自动离线编译并使用 Core ML DiT 加速（可随时切到 `backend: cpu` 使用纯 CPU 逐像素一致模式）。"
        "Windows、Linux、其他分辨率和较早版本的 macOS 自动使用原生全精度 CPU 引擎。\n\n"
        if has_coreml
        else ""
    )
    agents_md = f"""# 安装 Umeko Desktop 离线无损全精度生图（BF16 · 独立版）

本离线包为 **BF16 原版无损全精度独立整合包**（与 Q8 量化包互相独立），开箱包含：
- `provider/{provider_zip.name}`：Haidass Image BF16 Umeko Provider `{version}`（内嵌三平台 `{engine_tag}` 引擎{'与 macOS 15+ Core ML 离线编译支持' if has_coreml else ''}）
- `engines/`：三平台独立命令行推理/转换引擎（Windows x64 / Linux x64 / macOS Apple Silicon，可脱离 Umeko 直接运行）
- `weights/`：原生无损 BF16 全套权重（主权重分片 1/2 + 写字 LoRA 权重）

CPU 推理采用原生 BF16 权重 + FP32 Norm/VAE + 纯 FP32 注意力，与原版 PyTorch FP32 逐像素一致（`PSNR = inf`, `MAE = 0.00`）。

{coreml_agents_note}## 方式一：Umeko Desktop 离线安装

1. 将下载的离线包（单包 `umeko-image-gen-bf16.zip`，或 GitHub Release 拆分三包 `umeko-image-gen-bf16-part1.zip`、`part2.zip`、`part3-writing.zip`）全部解压到**同一个本地目录**，确保目录下包含 `engines/`、`provider/` 和 `weights/`（`weights/` 内保留 3 个官方 ZIP 不要解压）。建议预留至少 12 GB 磁盘空间。
2. 在 Umeko 打开「设置 → 账号与供应商 → 多模态模型选项 → 图像生成 → 添加供应商」，导入 `provider/{provider_zip.name}`。
3. 把「本地权重 ZIP 目录」设为解压后 `weights/` 的绝对路径。点击「登录并刷新模型」，将 `haidass-image-bf16` 选为默认生图模型。
4. 用 `image_gen` 生成一张 512×512 PNG。首次请求会在本地自动校验并合并解包 `haidass-bf16.himg` 和 `haidass-bf16-writing.himg`{'（macOS 15+ 同时缓存 Core ML 模型）' if has_coreml else ''}。
5. 可在模型配置中切换质量预设：`quality`（默认，严格 50 步原版无损）或 `balanced`（28 步，提速约 3×）。

## 方式二：直接使用 `engines/` 独立命令行推理

解压 `weights/haidass-bf16-part1.zip`、`part2.zip` 并拼接为 `haidass-bf16.himg`（详见 `weights-v0.2.0` 说明），然后直接调用对应平台的 `engines/<platform>/haidass-infer` 即可生成图像。
"""

    manifests = {
        f"provider/{provider_zip.name}": provider_sha,
        **{arc: hashlib.sha256(data).hexdigest() for arc, data, _ in standalone_engine_files},
        **{f"weights/{name}": sha for name, sha in weight_shas.items()},
    }
    sha_txt = "".join(f"{sha}  {name}\n" for name, sha in sorted(manifests.items()))
    sources_json = json.dumps(
        {
            "providerVersion": version,
            "quant": "bf16",
            "coremlIncluded": has_coreml,
            "engineCommit": revision,
            "engineRelease": engine_tag,
            "engines": engines_sources,
            "weightsRelease": weights_tag,
            "weights": {
                f"weights/{name}": {
                    "sha256": sha,
                    "url": f"{RELEASES}/download/{weights_tag}/{name}",
                }
                for name, sha in weight_shas.items()
            },
        },
        indent=2,
    ) + "\n"

    # Build GitHub-safe 3-part All-in-One ZIPs (each < 2 GiB, standard ZIP — extract all 3 into same folder!)
    aio_p1 = out_dir / "umeko-image-gen-bf16-part1.zip"
    aio_p2 = out_dir / "umeko-image-gen-bf16-part2.zip"
    aio_p3 = out_dir / "umeko-image-gen-bf16-part3-writing.zip"

    print("Building 3-part GitHub-compatible All-in-One ZIPs...", flush=True)
    with zipfile.ZipFile(aio_p1, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        zip_write_bytes(z, "AGENTS.md", agents_md.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        zip_write_bytes(z, "SHA256SUMS.txt", sha_txt.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        zip_write_bytes(z, "SOURCES.json", sources_json.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        z.write(provider_zip, f"provider/{provider_zip.name}", compress_type=zipfile.ZIP_STORED)
        for arc, data, is_exec in standalone_engine_files:
            zip_write_bytes(z, arc, data, executable=is_exec, compress_type=zipfile.ZIP_DEFLATED)
        z.write(weights_dir / "haidass-bf16-part1.zip", "weights/haidass-bf16-part1.zip", compress_type=zipfile.ZIP_STORED)
    with zipfile.ZipFile(aio_p2, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        z.write(weights_dir / "haidass-bf16-part2.zip", "weights/haidass-bf16-part2.zip", compress_type=zipfile.ZIP_STORED)
    with zipfile.ZipFile(aio_p3, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        z.write(weights_dir / "haidass-bf16-writing.zip", "weights/haidass-bf16-writing.zip", compress_type=zipfile.ZIP_STORED)

    for p in (aio_p1, aio_p2, aio_p3):
        if p.stat().st_size >= ASSET_LIMIT:
            raise ValueError(f"{p.name} exceeds 2 GiB GitHub asset limit: {p.stat().st_size}")
        write_sha256_sidecar(p)
        print(f"  {p.name}: {p.stat().st_size / (1024**3):.2f} GiB", flush=True)

    # Also build optional single-file local All-in-One ZIP if requested
    if args.single_local_zip:
        single = out_dir / "umeko-image-gen-bf16.zip"
        print("Building single-file local All-in-One ZIP...", flush=True)
        with zipfile.ZipFile(single, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            zip_write_bytes(z, "AGENTS.md", agents_md.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
            zip_write_bytes(z, "SHA256SUMS.txt", sha_txt.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
            zip_write_bytes(z, "SOURCES.json", sources_json.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
            z.write(provider_zip, f"provider/{provider_zip.name}", compress_type=zipfile.ZIP_STORED)
            for arc, data, is_exec in standalone_engine_files:
                zip_write_bytes(z, arc, data, executable=is_exec, compress_type=zipfile.ZIP_DEFLATED)
            for wp in weight_archives:
                z.write(wp, f"weights/{wp.name}", compress_type=zipfile.ZIP_STORED)
        write_sha256_sidecar(single)
        print(f"  {single.name}: {single.stat().st_size / (1024**3):.2f} GiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    pw = sub.add_parser("weights", help="Pack BF16 .himg files into <2 GiB release ZIPs + manifest")
    pw.add_argument("--main-himg", type=Path, required=True)
    pw.add_argument("--writing-himg", type=Path, required=True)
    pw.add_argument("--engine-release", default="engine-v0.3.0")
    pw.add_argument("--output", type=Path, required=True)

    pa = sub.add_parser("all-in-one", help="Pack BF16 Umeko Provider + All-in-One bundles")
    pa.add_argument("--weights-dir", type=Path, required=True)
    pa.add_argument("--engines-dir", type=Path, required=True)
    pa.add_argument("--version", default="0.3.0")
    pa.add_argument("--weights-release", default="weights-v0.2.0")
    pa.add_argument("--coreml-templates", type=Path, default=None)
    pa.add_argument("--coreml-helper", type=Path, default=None)
    pa.add_argument("--output", type=Path, required=True)
    pa.add_argument("--single-local-zip", action="store_true")

    parsed = parser.parse_args()
    if parsed.cmd == "weights":
        pack_weights(parsed)
    else:
        pack_all_in_one(parsed)
