"""Umeko Speech Provider. No network, executable overrides or per-request file paths."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import suppress
from pathlib import Path

from umeko_provider_sdk import Provider, ProviderError

MODEL = "irodori-tts-v5"


def bundled_engine():
    system = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}.get(platform.system())
    arch = platform.machine().lower()
    arch = {"amd64": "x86_64", "aarch64": "arm64"}.get(arch, arch)
    name = "haidass-irodori-tts" + (".exe" if os.name == "nt" else "")
    return Path(__file__).resolve().parents[1] / "engines" / f"{system}-{arch}" / name


def exchange(process, payload):
    process.stdin.write((json.dumps(payload, ensure_ascii=False) + "\n").encode())
    process.stdin.flush()
    data = process.stdout.readline(65536)
    if not data:
        raise EOFError
    response = json.loads(data)
    if response.get("ok") is not True:
        raise ProviderError(str(response.get("error", "Irodori 语音合成失败"))[:500])


class Irodori(Provider):
    def __init__(self, context):
        super().__init__(context)
        self.config_path = context.state_dir / "irodori.json"
        self.lock = threading.Lock()
        self.process = self.timer = self.identity = None

    def authenticate(self, credentials):
        return {"account": "Local Irodori-TTS v5"}

    def list_models(self, refresh=False):
        return [{"id": MODEL, "name": "Irodori-TTS v5", "capabilities": ["speech"]}]

    def _stop(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        proc, self.process = self.process, None
        self.identity = None
        if proc:
            with suppress(OSError):
                proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()

    def _expire(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self._stop()

    def close(self):
        super().close()
        with self.lock:
            self._stop()

    def _check(self, cancelled, deadline):
        if cancelled.is_set() or self.context.cancelled.is_set():
            raise ProviderError("Irodori 语音合成已取消")
        if time.monotonic() >= deadline:
            raise ProviderError("Irodori 语音合成超时")

    def _settings(self):
        try:
            raw = self.config_path.read_bytes()
            cfg = json.loads(raw)
            if not isinstance(cfg, dict):
                raise ValueError("expected object")
            idle = cfg.get("idle_seconds", 180)
            if type(idle) is not int or not 10 <= idle <= 3600:
                raise ValueError("idle_seconds must be 10..3600")
            for name in ("checkpoint", "codec", "tokenizer"):
                if not isinstance(cfg.get(name), str) or not cfg[name]:
                    raise ValueError("missing " + name)
            return raw, idle
        except (ValueError, OSError) as error:
            self._stop()
            raise ProviderError(f"请由智能体配置 Irodori 权重和参数（{self.config_path}）。{error}") from error

    def generate_speech(self, model, text, parameters):
        if model != MODEL or not text.strip() or len(text) > 4096:
            raise ProviderError("Irodori 需要有效模型和 1–4096 字的文本")
        params = parameters or {}
        cancelled = self.context.request_cancelled
        deadline = time.monotonic() + 300
        while not self.lock.acquire(timeout=0.05):
            self._check(cancelled, deadline)
        try:
            self._check(cancelled, deadline)
            identity, idle = self._settings()
            if self.timer:
                self.timer.cancel()
                self.timer = None
            if self.identity != identity or not self.process or self.process.poll() is not None:
                self._stop()
                engine = bundled_engine()
                if os.name != "nt" and engine.is_file() and not os.access(engine, os.X_OK):
                    engine.chmod(0o755)
                self.process = subprocess.Popen(
                    [str(engine), "serve", "--config", str(self.config_path.resolve())],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.identity = identity
            with tempfile.TemporaryDirectory(prefix="irodori-") as tmp:
                output = Path(tmp) / "speech.wav"
                payload = {"text": text, "output": str(output), "voice": params.get("voice"),
                           "speed": params.get("speed"), "language": params.get("language") or None,
                           "instructions": params.get("instructions") or params.get("instruct")}
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(exchange, self.process, payload)
                    try:
                        while not future.done():
                            self._check(cancelled, deadline)
                            wait([future], timeout=0.05)
                        future.result()
                        self._check(cancelled, deadline)
                    except BaseException:
                        # Interrupt blocked pipe IO before waiting for the thread.
                        self._stop()
                        raise
                data = output.read_bytes()
                if len(data) <= 44 or not data.startswith(b"RIFF"):
                    raise ProviderError("Irodori 未返回有效的 WAV 音频")
            self.timer = threading.Timer(idle, self._expire)
            self.timer.daemon = True
            self.timer.start()
            return [{"data": data, "mimeType": "audio/wav"}]
        except (EOFError, OSError, ValueError) as error:
            self._stop()
            raise ProviderError(f"Irodori 进程异常，请检查 {self.config_path} 和后端支持。{error}") from error
        finally:
            self.lock.release()


def create_provider(context):
    return Irodori(context)
