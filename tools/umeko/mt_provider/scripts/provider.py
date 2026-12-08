"""Local Hy-MT3-1.8B LLM Provider for Umeko Desktop (Route 1: Chat / Streaming LLM).

Rust (`haidass-mt`) owns all tokenization, KV-cache, and quantized CPU / Apple Silicon inference.
When invoked before weights are downloaded, returns a structured `MODEL_NOT_READY` prompt with
pinned Release download URLs and exact local target paths so Umeko / the Agent can fetch them.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading
import time

from umeko_provider_sdk import Provider, ProviderError

PACKAGE = Path(__file__).resolve().parents[1]
RELEASE_TAG = "engine-v0.5.0"
RELEASE_BASE = f"https://github.com/Haidass/Haidass_rs/releases/download/{RELEASE_TAG}"

INT4_MODEL = "hy-mt3-1.8b-int4"
INT8_MODEL = "hy-mt3-1.8b-int8"
BF16_MODEL = "hy-mt3-1.8b-bf16"
INFERENCE_TIMEOUT = 300.0
MAX_REQUEST_BYTES = 4 * 1024 * 1024
_INFERENCE_SLOT = threading.Lock()


class HyMtProvider(Provider):
    def _config_params(self):
        cfg = self.context.config or {}
        threads = int(cfg.get("threads", 0))
        if not 0 <= threads <= 128:
            raise ProviderError("threads 必须在 0 到 128 之间")
        return {
            "threads": threads,
            "temperature": float(cfg.get("temperature", 0.7)),
            "top_p": float(cfg.get("top_p", 0.8)),
            "top_k": int(cfg.get("top_k", 20)),
            "repetition_penalty": float(cfg.get("repetition_penalty", 1.05)),
            "max_tokens": int(cfg.get("max_tokens", 1024)),
        }

    def _default_model_dir(self) -> Path:
        state_dir = getattr(self.context, "state_dir", None)
        if state_dir:
            return Path(state_dir) / "hy-mt3-1.8b"
        return Path.home() / ".haidass" / "hy-mt3-1.8b"

    def _resolve_paths(self, credentials):
        raw_dir = (credentials.get("model_directory") or "").strip()
        model_dir = Path(raw_dir).expanduser() if raw_dir else self._default_model_dir()

        os_name = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}.get(platform.system())
        machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(
            platform.machine().lower(), platform.machine().lower()
        )
        executable = "haidass-mt.exe" if os_name == "windows" else "haidass-mt"
        bundle = PACKAGE / "engines" / f"{os_name}-{machine}" / executable
        custom = (credentials.get("engine_path") or "").strip()
        engine = Path(custom).expanduser() if custom else bundle
        if not engine.is_file():
            raise ProviderError("找不到当前平台的 haidass-mt，请填写自定义引擎路径")

        int4_custom = (credentials.get("int4_file") or "").strip()
        int4_file = Path(int4_custom).expanduser() if int4_custom else model_dir / "hy-mt3-1.8b-int4.himg"

        int8_custom = (credentials.get("int8_file") or "").strip()
        int8_file = Path(int8_custom).expanduser() if int8_custom else model_dir / "hy-mt3-1.8b-int8.himg"

        return model_dir, engine, int4_file, int8_file, not custom

    def _maybe_assemble_int8_parts(self, int8_file: Path) -> None:
        """If part-001 + part-002 were downloaded into model_dir, merge them atomically into int8_file."""
        if int8_file.is_file():
            return
        p1 = int8_file.with_name(int8_file.name + ".part-001")
        p2 = int8_file.with_name(int8_file.name + ".part-002")
        if p1.is_file() and p2.is_file():
            tmp = int8_file.with_name(int8_file.name + ".assembling.tmp")
            try:
                with tmp.open("wb") as dst:
                    for part in (p1, p2):
                        with part.open("rb") as src:
                            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                tmp.replace(int8_file)
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)

    def _missing_weights_error(self, model: str, model_dir: Path, weight_file: Path | None) -> ProviderError:
        tok_path = model_dir / "tokenizer.json"
        lines = [
            f"MODEL_NOT_READY: 本地缺少 {model} 所需的权重或分词器文件，请从官方 Release ({RELEASE_TAG}) 下载并核验 SHA-256 后重试。",
            f"目标模型目录: {model_dir}",
            "",
            "需要补齐的文件：",
        ]
        if not tok_path.is_file():
            lines.append(
                f"1. 分词器 tokenizer.json (9.1 MiB):\n"
                f"   - 下载地址: {RELEASE_BASE}/hy-mt3-1.8b-tokenizer.json\n"
                f"   - SHA-256:  {RELEASE_BASE}/hy-mt3-1.8b-tokenizer.json.sha256\n"
                f"   - 保存路径: {tok_path}"
            )
        if model == INT4_MODEL and weight_file is not None and not weight_file.is_file():
            lines.append(
                f"2. INT4 (Q4K128) 量化权重 (1.28 GiB，推荐速度优先):\n"
                f"   - 下载地址: {RELEASE_BASE}/hy-mt3-1.8b-int4.himg\n"
                f"   - SHA-256:  {RELEASE_BASE}/hy-mt3-1.8b-int4.himg.sha256\n"
                f"   - 保存路径: {weight_file}"
            )
        elif model == INT8_MODEL and weight_file is not None and not weight_file.is_file():
            lines.append(
                f"2. INT8 (Q8K128) 量化权重 (2.00 GiB，近无损，分两片下载后放同目录，Provider 会自动合并):\n"
                f"   - 分片 1:   {RELEASE_BASE}/hy-mt3-1.8b-int8.himg.part-001 -> 保存为 {weight_file}.part-001\n"
                f"   - 分片 2:   {RELEASE_BASE}/hy-mt3-1.8b-int8.himg.part-002 -> 保存为 {weight_file}.part-002\n"
                f"   - 校验文件: {RELEASE_BASE}/hy-mt3-1.8b-int8.himg.parts.sha256 与 {RELEASE_BASE}/hy-mt3-1.8b-int8.himg.sha256\n"
                f"   - 合并后路径: {weight_file}"
            )
        elif model == BF16_MODEL:
            lines.append(
                f"2. BF16 官方权重 (3.33 GiB):\n"
                f"   - 下载 https://huggingface.co/tencent/Hy-MT3-1.8B 中的 config.json 与 model.safetensors 到 {model_dir}"
            )
        lines.append("")
        lines.append("下载校验完成后直接重新调用即可，无需重新导入 Provider。")
        return ProviderError("\n".join(lines))

    def authenticate(self, credentials):
        self._resolve_paths(credentials)
        self._config_params()
        self.context.secrets.set("local_mt_files", credentials)
        return {"label": "本地 Hy-MT3 1.8B"}

    def list_models(self, refresh=False):
        credentials = self.context.secrets.get("local_mt_files", {})
        if credentials is None:
            return []
        model_dir, _, _, _, _ = self._resolve_paths(credentials)
        models = [INT4_MODEL, INT8_MODEL]
        if (model_dir / "config.json").is_file() and (
            (model_dir / "model.safetensors").is_file()
            or (model_dir / "model.safetensors.index.json").is_file()
        ):
            models.append(BF16_MODEL)
        return [
            {
                "id": model_id,
                "contextWindow": 8192,
                "providerContextWindow": 8192,
                "vision": False,
            }
            for model_id in models
        ]

    def events(self, model, messages, tools, max_tokens, parameters):
        credentials = self.context.secrets.get("local_mt_files", {}) or {}
        model_dir, engine, int4_file, int8_file, bundled = self._resolve_paths(credentials)
        defaults = self._config_params()

        if model == INT4_MODEL:
            precision, weights_file = "int4", int4_file
        elif model == INT8_MODEL:
            self._maybe_assemble_int8_parts(int8_file)
            precision, weights_file = "int8", int8_file
        elif model == BF16_MODEL:
            precision, weights_file = "bf16", None
        else:
            raise ProviderError(f"未知的 Hy-MT3 模型: {model}")

        tok_file = model_dir / "tokenizer.json"
        if not tok_file.is_file():
            raise self._missing_weights_error(model, model_dir, weights_file)
        if weights_file is not None and not weights_file.is_file():
            raise self._missing_weights_error(model, model_dir, weights_file)
        if precision == "bf16" and not (
            (model_dir / "config.json").is_file()
            and (
                (model_dir / "model.safetensors").is_file()
                or (model_dir / "model.safetensors.index.json").is_file()
            )
        ):
            raise self._missing_weights_error(model, model_dir, None)

        if bundled and os.name != "nt" and not os.access(engine, os.X_OK):
            try:
                engine.chmod(0o700)
            except OSError as err:
                raise ProviderError("无法启用 ZIP 内的 haidass-mt Rust 引擎") from err

        normalized_messages = []
        for msg in messages or []:
            role = str(msg.get("role") or "user")
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            normalized_messages.append({"role": role, "content": str(content)})

        params = parameters or {}
        req_payload = {
            "messages": normalized_messages,
            "max_tokens": int(max_tokens or defaults["max_tokens"]),
            "temperature": float(params.get("temperature", defaults["temperature"])),
            "top_p": float(params.get("top_p", defaults["top_p"])),
            "top_k": int(params.get("top_k", defaults["top_k"])),
            "repetition_penalty": float(params.get("repetition_penalty", defaults["repetition_penalty"])),
        }
        if "seed" in params and params["seed"] is not None:
            req_payload["seed"] = int(params["seed"])

        payload_bytes = json.dumps(req_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(payload_bytes) > MAX_REQUEST_BYTES:
            raise ProviderError("请求内容不得超过 4 MiB")

        cmd = [
            str(engine.resolve()),
            "chat",
            "--model-dir",
            str(model_dir.resolve()),
            "--precision",
            precision,
            "--stream",
        ]
        if weights_file is not None:
            cmd.extend(("--weights", str(weights_file.resolve())))
        if defaults["threads"]:
            cmd.extend(("--threads", str(defaults["threads"])))

        deadline = time.monotonic() + INFERENCE_TIMEOUT
        while not _INFERENCE_SLOT.acquire(timeout=0.2):
            if time.monotonic() >= deadline:
                raise ProviderError("本地推理队列繁忙，等待超时")

        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(payload_bytes)
            proc.stdin.close()

            usage = None
            for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                ev = json.loads(line)
                ev_type = ev.get("type")
                if ev_type == "delta":
                    delta = ev.get("content", "")
                    if delta:
                        yield {
                            "model": model,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        }
                elif ev_type == "done":
                    usage = ev.get("usage")

            stderr_text = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace").strip()
            rc = proc.wait(timeout=30)
            if rc != 0:
                raise ProviderError(f"haidass-mt 退出码 {rc}: {stderr_text or '未知错误'}")

            final_event = {
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            if usage:
                final_event["usage"] = usage
            yield final_event
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            _INFERENCE_SLOT.release()


def create_provider(context):
    return HyMtProvider(context)
