"""Paired retrieval regression, no external APIs or inference libraries."""
import argparse
import json
import math
import statistics
import subprocess
import time
from pathlib import Path

# Short, confusable memories in Chinese and English. One positive per query.
PAIRS = [
    ("开发机连哪个端口", "开发环境的服务监听 8100 端口"),
    ("生产服务器端口", "线上服务仍在使用 8101"),
    ("如何启动前端", "本地网页运行 npm run dev"),
    ("前端打包命令", "发布前运行 npm run build"),
    ("小王搬到哪里去了", "王工上月搬家到苏州"),
    ("小李现在住哪", "李工从苏州搬去了杭州"),
    ("王工喝什么", "小王喜欢不加糖的咖啡"),
    ("小李忌口", "李工吃不了花生"),
    ("英文文档放哪了", "English manuals live under docs/en"),
    ("测试数据库用什么", "We use SQLite in tests"),
    ("生产数据库", "PostgreSQL backs the live site"),
    ("什么时候开周会", "团队每周二上午同步进度"),
    ("Where is the release key", "The signing key stays in macOS Keychain"),
    ("如何撤销提交", "用 git revert 保留历史记录"),
    ("删除分支", "git branch -d removes a merged branch"),
    ("API 请求超时", "The HTTP client gives up after 30 seconds"),
]
NEGATIVES = [
    "旧开发环境的服务已经关停", "下周更换线上数据库密码", "旧的打包命令已失效",
    "杭州办公室每周订咖啡", "git log shows recent commits", "CI signs the release",
    "新的中文文档在 docs/zh", "重试间隔三十秒",
]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def compare(engine, source, packed):
    queries, positives = map(list, zip(*PAIRS))
    docs = positives + NEGATIVES
    result, reference = {}, []
    for mode in ["native", "int8", "int4"]:
        cmd = [str(engine), "embed", "--model-dir", str(source), "--precision", mode]
        size = sum(p.stat().st_size for p in source.glob("*.safetensors"))
        if mode != "native":
            cmd += ["--weights", str(packed[mode])]
            size = packed[mode].stat().st_size
        start = time.monotonic()

        def encode(items, kind):
            reply = json.loads(subprocess.check_output(
                cmd, input=json.dumps(dict(input=items, input_type=kind)).encode()))
            assert len(reply["data"]) == len(items)
            return [row["embedding"] for row in reply["data"]]

        q = encode(queries, "query")
        d = encode(docs, "document")
        vectors = q + d
        assert all(abs(dot(v, v) - 1) < 1e-4 for v in vectors)
        if not reference:
            reference = vectors
        similarity = [dot(a, b) for a, b in zip(reference, vectors, strict=True)]
        ranks = [sorted(range(len(d)), key=lambda j: -dot(x, d[j])).index(i) + 1
                 for i, x in enumerate(q)]
        result[mode] = dict(bytes=size, seconds=round(time.monotonic() - start, 3),
                            queries=len(q), documents=len(d), dimensions=len(q[0]),
                            cosine_mean=statistics.mean(similarity), cosine_min=min(similarity),
                            recall1=ranks.count(1)/len(q), recall3=sum(r <= 3 for r in ranks)/len(q),
                            mrr=statistics.mean(1/r for r in ranks))
        print(mode, result[mode], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("engine", "source", "int8", "int4", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.engine, args.source, vars(args)), indent=2))
