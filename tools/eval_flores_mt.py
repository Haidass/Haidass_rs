#!/usr/bin/env python3
"""Evaluate haidass-mt (BF16 / INT8 Q8K128 / INT4 Q4K128) on FLORES-200 devtest (BLEU & chrF++)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import tarfile
import tempfile
import urllib.request


FLORES_TARBALL_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_LANGS = ("eng_Latn", "zho_Hans")


def load_flores_split(cache_dir: Path, lang: str) -> list[str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{lang}.devtest"
    if not path.is_file():
        tar_path = cache_dir / "flores200_dataset.tar.gz"
        if not tar_path.is_file():
            print(f"Downloading FLORES-200 dataset from {FLORES_TARBALL_URL}...")
            urllib.request.urlretrieve(FLORES_TARBALL_URL, tar_path)
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                if member.name.endswith(f"devtest/{lang}.devtest"):
                    f = tf.extractfile(member)
                    assert f is not None
                    path.write_bytes(f.read())
                    break
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return lines


def compute_metrics(hyps: list[str], refs: list[str], target_lang: str) -> dict[str, float]:
    try:
        import sacrebleu

        tok = "zh" if target_lang.startswith("zho") or "中" in target_lang else "13a"
        bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize=tok).score
        chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
        return {"bleu": round(bleu, 2), "chrf++": round(chrf, 2)}
    except ImportError:
        # Pure-Python fallback: corpus chrF (char 1-6 gram F2) + unigram/4-gram BLEU
        chrf = _simple_chrf(hyps, refs)
        return {"chrf": round(chrf, 2)}


def _simple_chrf(hyps: list[str], refs: list[str], max_n: int = 6, beta: float = 2.0) -> float:
    from collections import Counter

    prec_sum = 0.0
    rec_sum = 0.0
    for n in range(1, max_n + 1):
        match = hyp_tot = ref_tot = 0
        for h, r in zip(hyps, refs):
            hs = h.replace(" ", "")
            rs = r.replace(" ", "")
            hc = Counter(hs[i : i + n] for i in range(max(0, len(hs) - n + 1)))
            rc = Counter(rs[i : i + n] for i in range(max(0, len(rs) - n + 1)))
            match += sum((hc & rc).values())
            hyp_tot += sum(hc.values())
            ref_tot += sum(rc.values())
        prec_sum += match / hyp_tot if hyp_tot else 0.0
        rec_sum += match / ref_tot if ref_tot else 0.0
    p = prec_sum / max_n
    r = rec_sum / max_n
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1 + b2) * p * r / (b2 * p + r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--precision", choices=("bf16", "int8", "int4"), required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--src-lang", default="eng_Latn", choices=FLORES_LANGS)
    parser.add_argument("--tgt-lang", default="zho_Hans", choices=FLORES_LANGS)
    parser.add_argument("--limit", type=int, default=64, help="Number of devtest sentences (max 1012)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--cache-dir", type=Path, default=Path(".flores200_cache"))
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    srcs = load_flores_split(args.cache_dir, args.src_lang)[: args.limit]
    refs = load_flores_split(args.cache_dir, args.tgt_lang)[: args.limit]
    target_name = "中文" if args.tgt_lang == "zho_Hans" else "English"

    with tempfile.TemporaryDirectory(prefix="flores-eval-") as td:
        in_path = Path(td) / "in.json"
        out_path = Path(td) / "out.json"
        in_path.write_text(json.dumps(srcs, ensure_ascii=False), encoding="utf-8")

        cmd = [
            str(args.engine),
            "batch",
            "--model-dir",
            str(args.model_dir),
            "--precision",
            args.precision,
            "--target-lang",
            target_name,
            "--batch-size",
            str(args.batch_size),
            "--max-tokens",
            str(args.max_tokens),
            "--greedy",
            "--input",
            str(in_path),
            "--output",
            str(out_path),
        ]
        if args.weights:
            cmd.extend(("--weights", str(args.weights)))
        if args.threads:
            cmd.extend(("--threads", str(args.threads)))

        subprocess.run(cmd, check=True)
        report = json.loads(out_path.read_text(encoding="utf-8"))

    hyps = [item["translation"] for item in report["items"]]
    metrics = compute_metrics(hyps, refs, target_name)
    summary = {
        "precision": args.precision,
        "direction": f"{args.src_lang}->{args.tgt_lang}",
        "samples": len(hyps),
        "batch_size": args.batch_size,
        "metrics": metrics,
        "tokens_per_sec": round(report["tokens_per_sec"], 2),
        "items_per_sec": round(report["items_per_sec"], 3),
        "elapsed_s": round(report["elapsed_ms"] / 1000.0, 2),
        "sample_outputs": [
            {"src": s, "ref": r, "hyp": h} for s, r, h in zip(srcs[:3], refs[:3], hyps[:3])
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
