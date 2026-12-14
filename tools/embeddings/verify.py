"""Reassemble every downloaded part and check the archive and extracted member hashes."""
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from smoke import smoke


def verify(stream, expected, output=None):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 << 20), b""):
        digest.update(chunk)
        if output:
            output.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("SHA256 mismatch")


def bundle(key, binary):
    spec = json.loads(Path(key + ".json").read_text())
    checksums = dict(line.split()[::-1] for line in Path(key + ".sha256").read_text().splitlines())
    with Path("joined.zip").open("wb") as joined:
        for part in spec["parts"]:
            path = Path(part["file"])
            assert checksums[path.name] == part["sha256"] and path.stat().st_size == part["bytes"]
            with path.open("rb") as stream:
                verify(stream, part["sha256"], joined)
    assert checksums[f"{key}-{spec['precision']}.zip"] == spec["sha256"]
    with Path("joined.zip").open("rb") as stream:
        verify(stream, spec["sha256"])
    with ZipFile("joined.zip") as archive:
        names = {"tokenizer.json", "model.himg", "LICENSE", "NOTICE"}
        assert set(archive.namelist()) == names == set(spec["files"])
        for name in names:
            with archive.open(name) as stream, Path(name).open("wb") as out:
                verify(stream, spec["files"][name], out)
    smoke(binary, Path.cwd(), spec["precision"], Path("model.himg"), spec["dimensions"])
    print(key, spec["precision"], spec["dimensions"], "verified", flush=True)
    for name in ("joined.zip", "model.himg"):
        Path(name).unlink()


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve()
    engines = dict(line.split()[::-1] for line in Path("engines.sha256").read_text().splitlines())
    with binary.open("rb") as obj:
        verify(obj, engines[binary.name])
    binary.chmod(0o700)
    for key in sys.argv[2:]:
        bundle(key, binary)
