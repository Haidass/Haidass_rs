"""Build release assets and release notes for HAIDASS PDF Translate."""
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
        with urllib.request.urlopen(url, timeout=180) as src, temp.open("wb") as dst:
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


def package_version() -> str:
    with (ROOT / "pdf-translate/Cargo.toml").open("rb") as config:
        version = tomllib.load(config)["package"]["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError(f"invalid semver version: {version}")
    return version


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
    """Download and verify DocLayout-YOLO ONNX weights and emit raw .onnx + .sha256 + manifest."""
    dest_onnx = args.out / MODEL_FILE
    if args.upstream:
        if sha256(args.upstream) != MODEL_SHA256:
            raise ValueError(f"SHA-256 mismatch for {args.upstream}")
        shutil.copyfile(args.upstream, dest_onnx)
    else:
        verified_download(MODEL_URL, MODEL_SHA256, dest_onnx)

    (args.out / f"{MODEL_FILE}.sha256").write_bytes(checksum_line(dest_onnx).encode("ascii"))
    manifest = {
        "schema": 1,
        "release": args.tag or f"pdf-translate-v{package_version()}",
        "model": MODEL_ID,
        "format": "doclayout-yolo-onnx-opset19",
        "engine_min_version": "0.1.0",
        "license": "AGPL-3.0",
        "source": MODEL_SOURCE,
        "upstream": {"url": MODEL_URL, "sha256": MODEL_SHA256},
        "files": {
            MODEL_FILE: {
                "bytes": dest_onnx.stat().st_size,
                "sha256": MODEL_SHA256,
            }
        },
    }
    write_json(args.out / "weights-manifest.json", manifest)
    print(dest_onnx)


def package_skill(args: argparse.Namespace) -> None:
    """Package skills/haidass-pdf-translate/ into a portable ZIP with SHA-256."""
    skill_dir = ROOT / "skills/haidass-pdf-translate"
    if not (skill_dir / "SKILL.md").is_file():
        raise FileNotFoundError(f"missing {skill_dir / 'SKILL.md'}")
    archive = args.out / "haidass-pdf-translate-skill.zip"
    with tempfile.TemporaryDirectory() as temp:
        staged = Path(temp) / "haidass-pdf-translate"
        shutil.copytree(skill_dir, staged, ignore=shutil.ignore_patterns("._*", ".DS_Store"))
        zip_tree(archive, staged)
    (args.out / f"{archive.name}.sha256").write_bytes(checksum_line(archive).encode("ascii"))
    print(archive)


def package_engine(args: argparse.Namespace) -> None:
    version = package_version()
    if args.tag and args.tag not in (f"pdf-translate-v{version}", f"pdf-translate-engine-v{version}"):
        raise ValueError(f"release tag {args.tag} does not match Cargo package version {version}")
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


def build_release_notes(args: argparse.Namespace) -> None:
    version = package_version()
    tag = args.tag or f"pdf-translate-v{version}"
    repo = args.repo
    base = f"https://github.com/{repo}/releases/download/{tag}"
    prefix = f"haidass-pdf-translate-v{version}"

    notes = f"""## HAIDASS PDF Translate {version}（纯 Rust 零动态库 PDFMathTranslate 风格版面推理与重排引擎）

100% 纯 Rust 本地 CPU 引擎，用于学术论文 PDF 的**原版式翻译工作流**：内置纯 Rust DocLayout-YOLO 版面检测推理、PDF 栅格化与文本/公式提取（`{{v0}}` 占位符保护）、多栏 XY-Cut 阅读排序，以及 CJK 字体子集化回填重排（输出纯译文 `-mono.pdf` 与逐页双语对照 `-dual.pdf`）。

- **零第三方动态库**：不依赖 Python、ONNX Runtime、PDFium 或 Poppler，解压即用。
- **数据不出网**：引擎本身不发任何网络请求、不接收任何 LLM 凭证，可配合任意公司内网大模型或当前 Agent 完成完全离线翻译。
- **轻量可搬运**：引擎压缩包约 **4–5 MB** + 留档版面模型 **71.8 MB** + Skill **~2 KB**，总计约 **77 MB** 即可拷入断网环境运行。

---

### 一、下载清单（含 SHA-256 校验）

| 平台 / 组件 | 下载文件 | SHA-256 |
| --- | --- | --- |
| Windows x64 | [`{prefix}-x86_64-pc-windows-msvc.zip`]({base}/{prefix}-x86_64-pc-windows-msvc.zip) | [`.sha256`]({base}/{prefix}-x86_64-pc-windows-msvc.zip.sha256) |
| macOS Apple Silicon (arm64) | [`{prefix}-aarch64-apple-darwin.tar.gz`]({base}/{prefix}-aarch64-apple-darwin.tar.gz) | [`.sha256`]({base}/{prefix}-aarch64-apple-darwin.tar.gz.sha256) |
| macOS Intel (x64) | [`{prefix}-x86_64-apple-darwin.tar.gz`]({base}/{prefix}-x86_64-apple-darwin.tar.gz) | [`.sha256`]({base}/{prefix}-x86_64-apple-darwin.tar.gz.sha256) |
| Linux x64 | [`{prefix}-x86_64-unknown-linux-gnu.tar.gz`]({base}/{prefix}-x86_64-unknown-linux-gnu.tar.gz) | [`.sha256`]({base}/{prefix}-x86_64-unknown-linux-gnu.tar.gz.sha256) |
| **DocLayout-YOLO ONNX 权重留档**（全平台通用，71.8 MB） | [`{MODEL_FILE}`]({base}/{MODEL_FILE}) | [`.sha256`]({base}/{MODEL_FILE}.sha256) · [`weights-manifest.json`]({base}/weights-manifest.json) |
| **Agent Skill 包**（零捆绑） | [`haidass-pdf-translate-skill.zip`]({base}/haidass-pdf-translate-skill.zip) | [`.sha256`]({base}/haidass-pdf-translate-skill.zip.sha256) |

> ONNX 权重固定 SHA-256：`{MODEL_SHA256}`（上游来源：[DocLayout-YOLO-DocStructBench]({MODEL_SOURCE})）。

---

### 二、一键复制给 Agent / Umeko / Claude Code / Codex：部署 PDF 论文翻译 Skill 的提示词

将下面整段复制发给你的 AI Agent，它会自动识别你的系统与 CPU 架构，从本 Release 下载对应平台的纯 Rust 引擎与 ONNX 模型、逐一校验 SHA-256、安装 `haidass-pdf-translate` Skill 并验证就绪：

```text
请帮我在本机实际部署 HAIDASS PDF Translate（纯 Rust 原版式论文翻译引擎 + Skill），不要只给我教程。

1. 先检查当前操作系统和 CPU 架构（Windows x64 / macOS arm64 / macOS x64 / Linux x64），并确定本地存放目录（如 ~/.haidass/pdf-translate/）以及当前 Agent 的 skills 目录。
2. 从以下官方 Release 下载对应平台的压缩包、版面模型权重和 Skill 包，并同时下载各自的 .sha256 文件逐一核验通过后再解压：
   - Release 地址：https://github.com/{repo}/releases/tag/{tag}
   - 平台引擎包：
     * Windows x64: {base}/{prefix}-x86_64-pc-windows-msvc.zip
     * macOS Apple Silicon: {base}/{prefix}-aarch64-apple-darwin.tar.gz
     * macOS Intel: {base}/{prefix}-x86_64-apple-darwin.tar.gz
     * Linux x64: {base}/{prefix}-x86_64-unknown-linux-gnu.tar.gz
   - 版面检测模型（全平台通用，SHA-256 = {MODEL_SHA256}）：
     * {base}/{MODEL_FILE}
   - Skill 压缩包：
     * {base}/haidass-pdf-translate-skill.zip
3. 将引擎解压到安装目录（macOS/Linux 保留可执行权限 chmod +x），将 {MODEL_FILE} 放在同目录下，并将 haidass-pdf-translate-skill.zip 解压安装到当前 Agent 的 skills 目录。
4. 运行 `haidass-pdf-translate --help` 确认可执行文件工作正常，并在 Skill 配置/说明中记下本机引擎路径与模型路径，清理临时压缩包。
5. 完成后告诉我安装路径；之后我发给你任何论文 PDF 路径时，请严格按 haidass-pdf-translate Skill 执行：本地 `extract` 提取带 {{vN}} 公式占位符的 JSON → 使用当前内网/本地模型三步学术精翻 → 本地 `render` 生成原版式 `-zh-mono.pdf` 与双语对照 `-zh-dual.pdf`。
```

---

### 三、命令行快速使用（支持完全离线 / 公司内网）

#### 1. 校验并解压

```sh
# macOS / Linux 示例（以 Apple Silicon 为例）
shasum -a 256 -c {prefix}-aarch64-apple-darwin.tar.gz.sha256
shasum -a 256 -c {MODEL_FILE}.sha256
tar -xzf {prefix}-aarch64-apple-darwin.tar.gz
```

```powershell
# Windows PowerShell 示例
Get-FileHash {prefix}-x86_64-pc-windows-msvc.zip -Algorithm SHA256
Get-FileHash {MODEL_FILE} -Algorithm SHA256
Expand-Archive {prefix}-x86_64-pc-windows-msvc.zip -DestinationPath .
```

#### 2. 提取版面与公式保护文本（本地离线推理）

```sh
./haidass-pdf-translate extract \
  --model ./{MODEL_FILE} \
  paper.pdf \
  --output plan.json
# 可选 --pages 1-5 只处理指定页
```

#### 3. 翻译 `plan.json` 中的段落

将 `plan.json` 里的 `blocks` 交给公司内网 OpenAI 兼容模型（vLLM / Ollama / 内网网关）或当前 AI Agent 翻译，**保持 `{{v0}}`、`{{v1}}` 等公式占位符原样不动**，输出 `translations.json`：

```json
{{
  "p1-b0": "注意力机制即是一切",
  "p1-b1": "主流的序列转导模型基于……"
}}
```

#### 4. 回填重排生成原版式中文 PDF 与双语对照 PDF

```sh
./haidass-pdf-translate render paper.pdf \
  --plan plan.json \
  --translations translations.json \
  --output-mono paper-zh-mono.pdf \
  --output-dual paper-zh-dual.pdf
# 可选 --font /path/to/NotoSansSC-Regular.ttf；省略时自动发现系统自带中文字体
```

#### 5. 常驻 JSONL 服务模式（免重复加载模型，便于桌面端/脚本集成）

```sh
./haidass-pdf-translate serve --model ./{MODEL_FILE}
```

更多细节与协议文档见 [`pdf-translate/README.md`](https://github.com/{repo}/blob/{tag}/pdf-translate/README.md) 与 [`skills/haidass-pdf-translate/SKILL.md`](https://github.com/{repo}/blob/{tag}/skills/haidass-pdf-translate/SKILL.md)。
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(notes, encoding="utf-8")
    print(args.out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)

    weights = commands.add_parser("weights")
    weights.set_defaults(run=package_weights)
    weights.add_argument("--upstream", type=Path)
    weights.add_argument("--out", type=Path, required=True)
    weights.add_argument("--tag")

    skill = commands.add_parser("skill")
    skill.set_defaults(run=package_skill)
    skill.add_argument("--out", type=Path, required=True)

    engine = commands.add_parser("engine")
    engine.set_defaults(run=package_engine)
    engine.add_argument("--target", choices=TARGETS, required=True)
    engine.add_argument("--bin-dir", type=Path, required=True)
    engine.add_argument("--revision", default="local")
    engine.add_argument("--out", type=Path, required=True)
    engine.add_argument("--tag")

    notes = commands.add_parser("release-notes")
    notes.set_defaults(run=build_release_notes)
    notes.add_argument("--repo", default="Haidass/Haidass_rs")
    notes.add_argument("--tag")
    notes.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.run != build_release_notes:
        args.out.mkdir(parents=True, exist_ok=True)
    args.run(args)


if __name__ == "__main__":
    main()
