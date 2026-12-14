"""Build one standalone, verified model bundle using the tested Linux binary."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from benchmark import compare
from smoke import smoke

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PART = 1500 * 1024**2


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(source, spec):
    source.mkdir(exist_ok=True)
    for name, expected in spec["files"].items():
        path = source / name
        if path.exists() and sha(path) == expected:
            continue
        base = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}"
        subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-all-errors",
                        "--connect-timeout", "30", "--max-time", "1200",
                        "-o", str(path), f"{base}/{name}?download=true"], check=True)
        if sha(path) != expected:
            raise ValueError(f"Incorrect checksum for {name}")


def build(key, engine):
    if key == "qwen4":
        spec = json.loads((HERE.parent / "umeko/embedding_assets.json").read_text())
        spec["license"] = "Apache-2.0.txt"
    else:
        spec = json.loads((HERE / "models.json").read_text())[key]
    source, dest = Path("checkpoint"), Path("output")
    dest.mkdir(exist_ok=True)
    fetch(source, spec)
    paths = {mode: Path(mode + ".himg") for mode in ("int4", "int8")}
    for mode, path in paths.items():
        subprocess.run([engine, "quantize", "--model-dir", source, "--output", path,
                        "--precision", mode], check=True)
    report = compare(engine, source, paths)
    (dest / f"{key}-evaluation.json").write_text(json.dumps(report, indent=2))
    # Prefer the smallest representation that preserves direction and retrieval.
    def acceptable(m):
        return (m["cosine_mean"] >= .99 and m["cosine_min"] >= .97
                and m["recall1"] >= report["native"]["recall1"] - .0625
                and m["mrr"] >= report["native"]["mrr"] - .04)

    chosen = next((p for p in paths if acceptable(report[p])), None)
    if not chosen:
        print("::warning::Inspect quality regression before publishing this draft")
        chosen = "int8"
    print(f"Selected {chosen} for {key}", flush=True)
    path = paths[chosen]
    smoke(engine, source, chosen, path, report[chosen]["dimensions"])
    base = f"{key}-{chosen}.zip"
    files = {"model.himg": path, "tokenizer.json": source / "tokenizer.json",
             "LICENSE": ROOT / "licenses" / spec["license"]}
    notice = Path("NOTICE")
    notice.write_text(f"Converted to {chosen} with Haidass from {spec['repo']} "
                      f"at {spec['revision']}. See LICENSE.\n")
    files["NOTICE"] = notice
    with ZipFile(base, "w") as z:
        for name, file in files.items():
            z.write(file, name)
    with ZipFile(base) as z:
        if z.testzip() is not None:
            raise ValueError("Invalid ZIP")
    with open(base, "rb") as stream:
        digest = hashlib.sha256()
        i = 0
        parts = []
        while stream.tell() < Path(base).stat().st_size:
            i += 1
            part = dest / (base if Path(base).stat().st_size <= PART else f"{base}.part-{i:03}")
            with part.open("wb") as f:
                for _ in range(PART // 1024**2):
                    chunk = stream.read(1024**2)
                    if not chunk:
                        break
                    f.write(chunk)
                    digest.update(chunk)
            parts.append({"file": part.name, "bytes": part.stat().st_size, "sha256": sha(part)})
    if digest.hexdigest() != sha(Path(base)):
        raise ValueError("Bundle checksum mismatch")
    manifest = {"precision": chosen, "dimensions": report[chosen]["dimensions"],
                "sha256": digest.hexdigest(), "parts": parts,
                "files": {name: sha(file) for name, file in files.items()}}
    (dest / f"{key}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (dest / f"{key}.sha256").open("w") as f:
        for part in parts:
            print(part["sha256"], "", part["file"], file=f)
        if len(parts) > 1:
            print(digest.hexdigest(), "", base, file=f)


if __name__ == "__main__":
    build(sys.argv[1], Path(sys.argv[2]).resolve())
