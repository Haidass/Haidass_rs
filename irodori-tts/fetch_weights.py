"""Install the pinned Japanese MeanFlow example. No implicit model downloads in the provider."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent


def verified(path, spec):
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == spec["sha256"]


def install(root):
    for name, spec in json.loads((ROOT / "weights.json").read_text()).items():
        target = root / "weights" / name
        if verified(target, spec):
            continue
        if target.exists():
            raise ValueError(f"Refusing to overwrite different weights: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(target.suffix + ".part")
        for attempt in range(5):
            if verified(part, spec):
                break
            if part.exists() and part.stat().st_size >= spec["bytes"]:
                part.unlink()
            result = subprocess.run(["curl", "-fLsS", "--proto", "=https", "--connect-timeout", "20",
                                     "--speed-limit", "1024", "--speed-time", "60", "-C", "-",
                                     "-o", str(part), spec["url"]])
            if result.returncode == 33:
                part.unlink(missing_ok=True)
            if result.returncode:
                time.sleep(2 ** attempt)
        if not verified(part, spec):
            raise ValueError(f"Download or checksum failed: {name}")
        part.replace(target)
        print("Verified", name, flush=True)
    dest = root / "irodori.json"
    if not dest.exists():
        shutil.copyfile(ROOT / "irodori.example.json", dest)
    print(dest.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Account state directory, or standalone engine directory")
    install(parser.parse_args().directory)
