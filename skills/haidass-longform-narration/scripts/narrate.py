#!/usr/bin/env python3
"""Style-consistent long-form narration orchestrator for Haidass TTS engines.

Supports both `haidass-qwen3-tts` (recommended, with --instruct) and
GPT-SoVITS `umeko-local` (.refpack/.gsvpack), using Python stdlib only.
"""
from __future__ import annotations

import argparse
import math
import re
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

STYLE_PRESETS = {
    "broadcast": {
        "qwen3": {"temperature": 0.58, "top_k": 20, "top_p": 0.85},
        "gsv": {"temperature": 0.65, "top_k": 8, "top_p": 0.85},
        "instruct": "用沉稳、正式、语速均匀的新闻播音腔朗读，吐字清晰，不要夸张的情绪起伏。",
    },
    "calm": {
        "qwen3": {"temperature": 0.55, "top_k": 18, "top_p": 0.82},
        "gsv": {"temperature": 0.62, "top_k": 7, "top_p": 0.85},
        "instruct": "用平和、舒缓、冷静清晰的讲解语气朗读，保持节奏稳定自然。",
    },
    "warm": {
        "qwen3": {"temperature": 0.65, "top_k": 24, "top_p": 0.88},
        "gsv": {"temperature": 0.68, "top_k": 8, "top_p": 0.88},
        "instruct": "用温和、亲切、自然流畅的播客讲述语气朗读，保持整体语调一致。",
    },
    "story": {
        "qwen3": {"temperature": 0.72, "top_k": 30, "top_p": 0.90},
        "gsv": {"temperature": 0.72, "top_k": 10, "top_p": 0.90},
        "instruct": "用自然有画面感、但节奏克制稳定的有声书旁白语气朗读。",
    },
}


def clean_markdown(text: str) -> str:
    """Strip common Markdown syntax while preserving paragraph breaks."""
    lines = []
    in_code_block = False
    for raw_line in text.splitlines():
        s = raw_line.strip()
        if s.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        if not s:
            lines.append("")
            continue
        # Remove headings, blockquotes, list bullets
        s = re.sub(r"^#{1,6}\s+", "", s)
        s = re.sub(r"^>\s*", "", s)
        s = re.sub(r"^[-*+]\s+", "", s)
        # Replace markdown links [label](url) -> label
        s = re.sub(r"!\[([^\]]*)\]\([^)]*\)", "", s)
        s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
        # Strip emphasis/code backticks
        s = re.sub(r"[`*_~]+", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        if s:
            lines.append(s)
    return "\n".join(lines)


def normalize_punctuation(text: str) -> str:
    """Soften aggressive punctuation that triggers sudden TTS emotion spikes."""
    text = re.sub(r"[！!]+", "。", text)
    text = re.sub(r"[？?]{2,}", "？", text)
    text = re.sub(r"[…\.]{3,}", "，", text)
    text = re.sub(r"—{2,}", "，", text)
    text = re.sub(r"[“”\"「」『』]", "", text)
    return text


def split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into complete sentences keeping terminal punctuation."""
    parts = re.split(r"(?<=[。！？；.!?;])", paragraph)
    out = [p.strip() for p in parts if p.strip()]
    return out


def chunk_text(
    text: str,
    *,
    min_chars: int = 50,
    max_chars: int = 110,
) -> list[tuple[str, bool]]:
    """Group text into (chunk_text, is_paragraph_end) semantic chunks.

    Avoids short <15-char orphan fragments that cause prosody spikes in autoregressive TTS.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[tuple[str, bool]] = []

    for para in paragraphs:
        # Collapse single newlines inside a paragraph
        para_clean = re.sub(r"\s*\n\s*", "", para).strip()
        sentences = split_sentences(para_clean)
        if not sentences:
            continue

        # Break overly long single sentences on commas if needed
        expanded: list[str] = []
        for sent in sentences:
            if len(sent) <= max_chars:
                expanded.append(sent)
            else:
                clauses = [c.strip() for c in re.split(r"(?<=[，,、：:])", sent) if c.strip()]
                buf = ""
                for cl in clauses:
                    if buf and len(buf) + len(cl) > max_chars:
                        expanded.append(buf)
                        buf = cl
                    else:
                        buf += cl
                if buf:
                    expanded.append(buf)

        # Merge short sentences into 50..110 char semantic chunks
        para_chunks: list[str] = []
        cur = ""
        for piece in expanded:
            if not cur:
                cur = piece
            elif len(cur) + len(piece) <= max_chars:
                cur += piece
            elif len(cur) < min_chars:
                cur += piece
            else:
                para_chunks.append(cur)
                cur = piece
        if cur:
            # Avoid leaving a tiny trailing orphan (<20 chars) if previous chunk can absorb it
            if para_chunks and len(cur) < 20 and len(para_chunks[-1]) + len(cur) <= max_chars + 25:
                para_chunks[-1] += cur
            else:
                para_chunks.append(cur)

        for idx, ch in enumerate(para_chunks):
            chunks.append((ch, idx == len(para_chunks) - 1))

    return chunks


def read_wav_mono_f32(path: Path) -> tuple[list[float], int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        n = w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit: {path}")
    vals = struct.unpack(f"<{n * ch}h", raw)
    if ch == 1:
        samples = [v / 32768.0 for v in vals]
    else:
        samples = [sum(vals[i : i + ch]) / (ch * 32768.0) for i in range(0, len(vals), ch)]
    return samples, sr


def write_wav_mono_pcm16(path: Path, samples: list[float], sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = [max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))


def trim_silence(samples: list[float], sr: int, thresh: float = 0.008, pad_ms: int = 35) -> list[float]:
    if not samples:
        return samples
    pad = int(sr * pad_ms / 1000)
    start = 0
    for i, s in enumerate(samples):
        if abs(s) > thresh:
            start = max(0, i - pad)
            break
    end = len(samples)
    for i in range(len(samples) - 1, -1, -1):
        if abs(samples[i]) > thresh:
            end = min(len(samples), i + pad)
            break
    return samples[start:end] if end > start else samples


def normalize_rms_and_fade(
    samples: list[float],
    sr: int,
    target_dbfs: float = -18.0,
    fade_ms: int = 15,
) -> list[float]:
    if not samples:
        return samples
    rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    if rms > 1e-6:
        target_rms = 10.0 ** (target_dbfs / 20.0)
        gain = min(target_rms / rms, 6.0)
        samples = [math.tanh(s * gain * 1.05) / math.tanh(1.05) for s in samples]
    fade_n = min(int(sr * fade_ms / 1000), len(samples) // 2)
    for i in range(fade_n):
        w = i / max(fade_n, 1)
        samples[i] *= w
        samples[-(i + 1)] *= w
    return samples


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    ms = ms_total % 1000
    s_total = ms_total // 1000
    s = s_total % 60
    m = (s_total // 60) % 60
    h = s_total // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def synth_chunk(
    args: argparse.Namespace,
    text: str,
    out_wav: Path,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    instruct: str,
    seed: int,
) -> None:
    if args.engine == "qwen3":
        cmd = [
            str(args.bin),
            "synth",
            "--talker", str(args.talker),
            "--tokenizer", str(args.tokenizer),
            "--language", args.language,
            "--text", text,
            "--temperature", str(temperature),
            "--top-k", str(top_k),
            "--top-p", str(top_p),
            "--repetition-penalty", str(args.repetition_penalty),
            "--seed", str(seed),
            "--max-tokens", str(args.max_tokens),
            "--output", str(out_wav),
        ]
        if args.threads > 0:
            cmd.extend(["--threads", str(args.threads)])
        if instruct:
            cmd.extend(["--instruct", instruct])
        if args.voice:
            cmd.extend(["--voice", str(args.voice)])
        else:
            cmd.extend(["--speaker", args.speaker])
    else:
        cmd = [
            str(args.bin),
            "--data-dir", str(args.data_dir),
            "synth",
            "--voice", args.voice or "narrator_female",
            "--lang", args.language if args.language != "auto" else "zh",
            "--text", text,
            "--speed", str(args.speed),
            "--temperature", str(temperature),
            "--top-k", str(top_k),
            "--top-p", str(top_p),
            "--seed", str(seed),
            "--max-sec", str(args.max_sec),
            "--output", str(out_wav),
        ]

    subprocess.run(cmd, check=True)


def main() -> int:
    p = argparse.ArgumentParser(description="Style-consistent long-form narration for Haidass TTS.")
    p.add_argument("--engine", choices=["qwen3", "gsv"], required=True)
    p.add_argument("--bin", type=Path, required=True, help="Path to haidass-qwen3-tts or umeko-local executable")
    p.add_argument("--input", type=Path, required=True, help="Input UTF-8 text or Markdown file")
    p.add_argument("--output", type=Path, required=True, help="Output stitched WAV file")
    p.add_argument("--srt", type=Path, default=None, help="Optional synchronized .srt subtitle output path")

    # Engine-specific paths
    p.add_argument("--talker", type=Path, default=None, help="[qwen3] Talker GGUF path")
    p.add_argument("--tokenizer", type=Path, default=None, help="[qwen3] 12Hz Tokenizer GGUF path")
    p.add_argument("--speaker", default="vivian", help="[qwen3] Built-in speaker name")
    p.add_argument("--voice", default="", help="[qwen3] Optional .qvoice path OR [gsv] voice slug (e.g. narrator_female)")
    p.add_argument("--data-dir", type=Path, default=None, help="[gsv] umeko-local runtime data-dir")

    # Style & stability controls
    p.add_argument("--style", choices=list(STYLE_PRESETS), default="broadcast")
    p.add_argument("--instruct", default=None, help="[qwen3] Override style instruction text")
    p.add_argument("--language", default="auto", help="Language code (auto/chinese/english/zh/en)")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--speed", type=float, default=1.0, help="[gsv] Speed factor")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-sec", type=float, default=35.0)

    # Chunking & audio mastering
    p.add_argument("--min-chars", type=int, default=50)
    p.add_argument("--max-chars", type=int, default=110)
    p.add_argument("--normalize-punc", action="store_true", help="Soften ! / ... / quotes to avoid sudden emotion spikes")
    p.add_argument("--target-dbfs", type=float, default=-18.0, help="Per-chunk RMS loudness target in dBFS")
    p.add_argument("--pause-ms", type=int, default=300, help="Silence between chunks within a paragraph (ms)")
    p.add_argument("--para-pause-ms", type=int, default=550, help="Silence between paragraphs (ms)")
    p.add_argument("--max-retries", type=int, default=2, help="Retry count if abnormal drag/EOS-miss is detected")
    args = p.parse_args()

    if args.engine == "qwen3" and (not args.talker or not args.tokenizer):
        p.error("--engine qwen3 requires --talker and --tokenizer")
    if args.engine == "gsv" and not args.data_dir:
        p.error("--engine gsv requires --data-dir")

    preset = STYLE_PRESETS[args.style]
    eng_defaults = preset[args.engine]
    temperature = args.temperature if args.temperature is not None else eng_defaults["temperature"]
    top_k = args.top_k if args.top_k is not None else eng_defaults["top_k"]
    top_p = args.top_p if args.top_p is not None else eng_defaults["top_p"]
    instruct = args.instruct if args.instruct is not None else preset["instruct"]

    if args.engine == "gsv" and (temperature <= 0.4 or top_k <= 3):
        print(
            f"[warn] GPT-SoVITS with temperature={temperature}, top_k={top_k} may trigger EOS-miss dragging; "
            "recommended >= 0.55 and top_k >= 6.",
            file=sys.stderr,
        )

    raw_text = args.input.read_text(encoding="utf-8")
    cleaned = clean_markdown(raw_text)
    if args.normalize_punc:
        cleaned = normalize_punctuation(cleaned)
    chunks = chunk_text(cleaned, min_chars=args.min_chars, max_chars=args.max_chars)
    if not chunks:
        raise SystemExit("Input text is empty after cleaning.")

    print(
        f"Narrating {len(chunks)} chunk(s) | engine={args.engine} | style={args.style} | "
        f"temp={temperature} top_k={top_k} top_p={top_p} seed={args.seed}",
        flush=True,
    )

    stitched: list[float] = []
    srt_cues: list[tuple[int, float, float, str]] = []
    sample_rate: int | None = None
    retries_used = 0

    with tempfile.TemporaryDirectory(prefix="haidass_narrate_") as td:
        tmp = Path(td)
        for idx, (chunk_str, is_para_end) in enumerate(chunks, start=1):
            wav_path = tmp / f"chunk_{idx:04d}.wav"
            # Expected max reasonable duration (~0.45s/char + 2.5s buffer) to catch EOS-miss dragging
            expected_max_sec = max(6.0, len(chunk_str) * 0.48 + 2.5)
            chosen_samples: list[float] = []
            chosen_sr = 24000

            for attempt in range(args.max_retries + 1):
                attempt_seed = args.seed if attempt == 0 else args.seed + idx * 100 + attempt
                synth_chunk(
                    args,
                    chunk_str,
                    wav_path,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    instruct=instruct,
                    seed=attempt_seed,
                )
                samples, sr = read_wav_mono_f32(wav_path)
                samples = trim_silence(samples, sr)
                dur = len(samples) / sr
                chosen_samples, chosen_sr = samples, sr
                if dur <= expected_max_sec or attempt == args.max_retries:
                    break
                retries_used += 1
                print(
                    f"  [retry] chunk {idx}/{len(chunks)} abnormal duration {dur:.2f}s (> {expected_max_sec:.1f}s), "
                    f"retrying with seed={attempt_seed + 1}",
                    flush=True,
                )

            if sample_rate is None:
                sample_rate = chosen_sr
            elif sample_rate != chosen_sr:
                raise RuntimeError(f"Sample rate mismatch: {sample_rate} vs {chosen_sr}")

            norm_samples = normalize_rms_and_fade(chosen_samples, sample_rate, target_dbfs=args.target_dbfs)
            t_start = len(stitched) / sample_rate
            stitched.extend(norm_samples)
            t_end = len(stitched) / sample_rate
            srt_cues.append((idx, t_start, t_end, chunk_str))
            print(f"  [{idx}/{len(chunks)}] {t_end - t_start:.2f}s | {chunk_str[:42]}", flush=True)

            if idx < len(chunks):
                pause_ms = args.para_pause_ms if is_para_end else args.pause_ms
                stitched.extend([0.0] * int(sample_rate * pause_ms / 1000))

    assert sample_rate is not None
    write_wav_mono_pcm16(args.output, stitched, sample_rate)
    total_sec = len(stitched) / sample_rate
    print(f"Saved WAV: {args.output} ({total_sec:.2f}s, {sample_rate} Hz, retries={retries_used})")

    if args.srt:
        args.srt.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"{i}\n{format_srt_time(s)} --> {format_srt_time(e)}\n{txt}\n"
            for i, s, e, txt in srt_cues
        ]
        args.srt.write_text("\n".join(lines), encoding="utf-8")
        print(f"Saved SRT: {args.srt} ({len(srt_cues)} cues)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
