"""Check a packaged engine against the pinned upstream bilingual test clip."""
import argparse
import json
from pathlib import Path
import queue
import struct
import subprocess
import tarfile
import tempfile
import threading
import wave
import zipfile


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def extract(path, dest):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as bundle:
            bundle.extractall(dest)
    else:
        with tarfile.open(path) as bundle:
            bundle.extractall(dest, filter="data")
    roots = list(dest.iterdir())
    require(len(roots) == 1 and roots[0].is_dir(), f"unexpected layout: {path}")
    return roots[0]


def check_stream(engine, fixture, transcript):
    with wave.open(str(fixture), "rb") as wav:
        require(wav.getnchannels() == 1 and wav.getsampwidth() == 2, "expected PCM16 mono")
        sample_rate = wav.getframerate()
        block_frames = sample_rate // 10
        frames = iter(lambda: wav.readframes(block_frames), b"")

        with subprocess.Popen(
            [*engine, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8",
        ) as process:
            events = queue.Queue()

            def read_lines():
                for line in process.stdout:
                    events.put(line)
                events.put(None)

            reader = threading.Thread(target=read_lines, daemon=True)
            reader.start()

            def send(kind, **fields):
                process.stdin.write(json.dumps({"type": kind, **fields}) + "\n")
                process.stdin.flush()

            def receive(kind):
                line = events.get(timeout=30)
                require(line is not None, f"engine exited before {kind}")
                event = json.loads(line)
                require(event["type"] == kind, f"expected {kind}, got {event}")
                return event

            try:
                require(receive("ready")["protocol"] == 1, "wrong protocol")
                send("start", id="cancel-me")
                receive("started")
                send("audio", id="stale", samples=[0])
                receive("error")
                send("cancel", id="cancel-me")
                receive("cancelled")

                send("start", id="smoke", sample_rate=sample_rate)
                receive("started")
                # Send speech but keep the utterance open until we observe live output.
                for _ in range(30):
                    frame = next(frames)
                    send("audio", id="smoke", samples=struct.unpack(f"<{len(frame) // 2}h", frame))
                partial = receive("partial")
                require(bool(partial["text"]), "no text during streaming")

                for frame in frames:
                    send("audio", id="smoke", samples=struct.unpack(f"<{len(frame) // 2}h", frame))
                send("finish", id="smoke")
                revision = partial["revision"]
                while True:
                    line = events.get(timeout=30)
                    require(line is not None, "engine exited before final")
                    event = json.loads(line)
                    require(event["type"] in ("partial", "final"), f"unexpected event: {event}")
                    require(event["id"] == "smoke" and event["revision"] > revision, "invalid revision")
                    revision = event["revision"]
                    if event["type"] == "final":
                        require(event["text"] == transcript, "final and file transcriptions differ")
                        break

                send("start", id="new")
                receive("started")
                send("finish", id="new")
                require(receive("final")["text"] == "", "transcript leaked into the next utterance")
                process.stdin.close()
                require(process.wait(timeout=10) == 0, "nonzero exit")
            finally:
                if process.poll() is None:
                    process.kill()
                reader.join(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("wav", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        engine_dir = extract(args.engine, root / "引擎 engine")
        model_dir = extract(args.weights, root / "模型 weights")
        executable = engine_dir / ("haidass-asr.exe" if args.engine.suffix == ".zip" else "haidass-asr")
        engine = [str(executable), "--model-dir", str(model_dir)]
        wav = args.wav.resolve()
        result = json.loads(subprocess.check_output(
            [*engine, "transcribe", str(wav), "--json"], encoding="utf-8", timeout=60,
        ))
        require(
            set(result.keys()) == {"text", "audio_seconds", "load_ms", "recognition_ms", "rtf"},
            f"default --json keys changed (breaks backward compat): {sorted(result.keys())}",
        )
        text = result["text"]
        require("昨天" in text and "monday" in text.lower(), f"missing Chinese or English: {text!r}")
        require("星期三" in text, f"the audio tail was cut off: {text!r}")
        require(result["rtf"] > 0, "invalid file timings")

        # Verify opt-in --timestamps and --srt output
        srt_path = root / "out.srt"
        timed = json.loads(subprocess.check_output(
            [*engine, "transcribe", str(wav), "--json", "--timestamps", "--srt", str(srt_path)],
            encoding="utf-8",
            timeout=60,
        ))
        require(timed["text"] == text, "timed text diverged from default text")
        require(len(timed.get("tokens", [])) >= 4, f"expected token timestamps: {timed.get('tokens')}")
        require(len(timed.get("segments", [])) >= 1, f"expected segments: {timed.get('segments')}")
        require(all(t["start"] <= t["end"] for t in timed["tokens"]), "non-monotonic token times")
        srt_text = srt_path.read_text(encoding="utf-8")
        require("-->" in srt_text and "昨天" in srt_text, f"invalid SRT output: {srt_text!r}")

        # Verify opt-in --align-text and --srt-level word
        word_srt = root / "word.srt"
        aligned = json.loads(subprocess.check_output(
            [
                *engine,
                "transcribe",
                str(wav),
                "--json",
                "--align-text",
                text,
                "--srt",
                str(word_srt),
                "--srt-level",
                "word",
                "--time-offset-ms",
                "-40",
            ],
            encoding="utf-8",
            timeout=60,
        ))
        require(aligned.get("aligned_text") == text, "aligned_text mismatch")
        require(len(aligned.get("tokens", [])) >= 4, "aligned tokens missing")
        require("-->" in word_srt.read_text(encoding="utf-8"), "invalid word-level SRT")

        hotwords = root / "热词 hotwords.txt"
        hotwords.write_text("▁昨 ▁天\n", encoding="utf-8")
        biased = subprocess.check_output(
            [*engine, "--hotwords-file", str(hotwords), "transcribe", str(wav)],
            encoding="utf-8",
            timeout=60,
        )
        require("昨天" in biased, f"hotword decoding failed: {biased!r}")
        check_stream(engine, wav, text)
        print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
