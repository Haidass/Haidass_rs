"""End-to-end check of a release worker and the pinned example weights."""
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

engine, config = (Path(v).resolve() for v in sys.argv[1:3])
with tempfile.TemporaryDirectory() as tmp:
    paths = [Path(tmp, f"{i}.wav") for i in range(2)]
    data = "".join(json.dumps({"text": "こんにちは。", "output": str(path)}) + "\n" for path in paths)
    proc = subprocess.run([str(engine), "serve", "--config", str(config)], input=data,
                          text=True, stdout=subprocess.PIPE, check=True, timeout=420)
    print(proc.stdout)
    responses = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(responses) == len(paths)
    for reply, path in zip(responses, paths):
        assert reply["ok"], reply
        with wave.open(str(path)) as wav:
            assert wav.getnchannels() == 1 and wav.getsampwidth() == 2
            assert wav.getframerate() == reply["sample_rate"] and wav.getnframes() == reply["samples"]
            assert wav.getnframes() > wav.getframerate() // 5
            assert len(set(wav.readframes(wav.getnframes()))) > 25
