"""Exercise a resident server twice, including auth, reply dimensions and shutdown."""
import json
import math
from pathlib import Path
import secrets
import subprocess
import sys
import urllib.error
import urllib.request


def smoke(engine, model_dir, precision, weights, dimensions):
    secret = secrets.token_urlsafe()
    with subprocess.Popen([engine, "serve", "--model-dir", model_dir, "--precision", precision,
                           "--weights", weights, "--truncate"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        try:
            print(secret, file=proc.stdin, flush=True)
            hello = json.loads(proc.stdout.readline())
            assert hello["dimensions"] == dimensions
            assert hello["base_url"].startswith("http://127.0.0.1:")
            url = hello["base_url"] + "/embeddings"
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            payload = json.dumps({"input": ["hello", "你好"], "model": hello["model"]}).encode()
            try:
                opener.open(url, payload, timeout=30)
                raise ValueError("Unauthenticated request accepted")
            except urllib.error.HTTPError as error:
                assert error.code == 401
            for _ in range(2):
                request = urllib.request.Request(url, payload, {"Authorization": "Bearer " + secret})
                with opener.open(request, timeout=60) as stream:
                    response = json.load(stream)
                assert response["model"] == hello["model"] and len(response["data"]) == 2
                for i, item in enumerate(response["data"]):
                    assert item["index"] == i and len(item["embedding"]) == dimensions
                    assert abs(math.hypot(*item["embedding"]) - 1) < 1e-5
            proc.stdin.close()
            assert proc.wait(timeout=5) == 0
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    smoke(Path(sys.argv[1]).resolve(), *sys.argv[2:5], int(sys.argv[5]))
