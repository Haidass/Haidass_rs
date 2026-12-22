"""Local Qwen3-TTS-GGUF Speech Provider for Umeko Desktop."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import suppress
import json
import os
import threading
import time
from pathlib import Path
import platform
import subprocess
import tempfile
from typing import Any

from umeko_provider_sdk import Provider, ProviderContext, ProviderError

RELEASE_WEIGHTS_BASE = (
    "https://github.com/Haidass/Haidass_rs/releases/download/Qwen3-TTS-GGUF-weights"
)
HF_SERVEURPERSO_BASE = (
    "https://huggingface.co/Serveurperso/Qwen3-TTS-GGUF/resolve/main"
)
HF_MIRROR_SERVEURPERSO_BASE = (
    "https://hf-mirror.com/Serveurperso/Qwen3-TTS-GGUF/resolve/main"
)
HF_BANGDREAM_REPO = "https://huggingface.co/starrydark/BanG_Dream_Qwen3_TTS"
HF_MIRROR_BANGDREAM_REPO = "https://hf-mirror.com/starrydark/BanG_Dream_Qwen3_TTS"

MODEL_CUSTOMVOICE = "qwen3-tts-0.6b-customvoice"
MODEL_BASE = "qwen3-tts-0.6b-base"
MODEL_BANGDREAM = "qwen3-tts-1.7b-bangdream"

OFFICIAL_SPEAKERS = {
    "vivian",
    "serena",
    "uncle_fu",
    "dylan",
    "eric",
    "ryan",
    "aiden",
    "ono_anna",
    "sohee",
}

BANGDREAM_PREFIXES = (
    "mygo_",
    "avemujica_",
    "popipa_",
    "afterglow_",
    "pasupare_",
    "roselia_",
    "hhw_",
    "morfonica_",
    "ras_",
    "mugendai_",
)

WEIGHT_CATALOG = [
    {
        "role": "tokenizer",
        "required": True,
        "file": "qwen-tokenizer-12hz-Q8_0.gguf",
        "size": "~278 MiB",
        "desc": "【必选】共享 12Hz 声学编解码器（轻量 Q8_0，推荐优先下载）",
        "primary": f"{RELEASE_WEIGHTS_BASE}/qwen-tokenizer-12hz-Q8_0.gguf",
        "hf": f"{HF_SERVEURPERSO_BASE}/qwen-tokenizer-12hz-Q8_0.gguf",
        "hf_mirror": f"{HF_MIRROR_SERVEURPERSO_BASE}/qwen-tokenizer-12hz-Q8_0.gguf",
    },
    {
        "role": "tokenizer_bf16",
        "required": False,
        "file": "qwen-tokenizer-12hz-BF16.gguf",
        "size": "~342 MiB",
        "desc": "【可选高精度】共享 12Hz 声学编解码器（BF16 原精度，与 Q8_0 二选一）",
        "primary": f"{RELEASE_WEIGHTS_BASE}/qwen-tokenizer-12hz-BF16.gguf",
        "hf": f"{HF_SERVEURPERSO_BASE}/qwen-tokenizer-12hz-BF16.gguf",
        "hf_mirror": f"{HF_MIRROR_SERVEURPERSO_BASE}/qwen-tokenizer-12hz-BF16.gguf",
    },
    {
        "role": "customvoice_q4",
        "required": False,
        "file": "qwen-talker-0.6b-customvoice-Q4_K_M.gguf",
        "size": "~577 MiB",
        "desc": "【推荐默认】0.6B CustomVoice（内置 9 个官方中英日韩音色：vivian/serena/uncle_fu/dylan/eric/ryan/aiden/ono_anna/sohee）",
        "primary": f"{RELEASE_WEIGHTS_BASE}/qwen-talker-0.6b-customvoice-Q4_K_M.gguf",
        "hf": f"{HF_SERVEURPERSO_BASE}/qwen-talker-0.6b-customvoice-Q4_K_M.gguf",
        "hf_mirror": f"{HF_MIRROR_SERVEURPERSO_BASE}/qwen-talker-0.6b-customvoice-Q4_K_M.gguf",
    },
    {
        "role": "customvoice_q8",
        "required": False,
        "file": "qwen-talker-0.6b-customvoice-Q8_0.gguf",
        "size": "~924 MiB",
        "desc": "【可选高音质】0.6B CustomVoice Q8_0（9 个官方音色更高保真）",
        "primary": f"{RELEASE_WEIGHTS_BASE}/qwen-talker-0.6b-customvoice-Q8_0.gguf",
        "hf": f"{HF_SERVEURPERSO_BASE}/qwen-talker-0.6b-customvoice-Q8_0.gguf",
        "hf_mirror": f"{HF_MIRROR_SERVEURPERSO_BASE}/qwen-talker-0.6b-customvoice-Q8_0.gguf",
    },
    {
        "role": "base_q4",
        "required": False,
        "file": "qwen-talker-0.6b-base-Q4_K_M.gguf",
        "size": "~600 MiB",
        "desc": "【声音克隆可选】0.6B Base（内置 ECAPA-TDNN 声纹编码器，支持 3~15 秒参考音频离线克隆 .qvoice）",
        "primary": f"{RELEASE_WEIGHTS_BASE}/qwen-talker-0.6b-base-Q4_K_M.gguf",
        "hf": f"{HF_SERVEURPERSO_BASE}/qwen-talker-0.6b-base-Q4_K_M.gguf",
        "hf_mirror": f"{HF_MIRROR_SERVEURPERSO_BASE}/qwen-talker-0.6b-base-Q4_K_M.gguf",
    },
    {
        "role": "bangdream_q4",
        "required": False,
        "file": "qwen-talker-1.7b-bangdream-Q4_K_M.gguf",
        "size": "~1.13 GiB",
        "desc": "【角色音色包可选】1.7B BanG Dream!（内置 49 角色音色，含 mygo_tomori 高松灯 / mygo_anon 千早爱音等）",
        "primary": f"{RELEASE_WEIGHTS_BASE}/qwen-talker-1.7b-bangdream-Q4_K_M.gguf",
        "hf": f"{HF_BANGDREAM_REPO} (GGUF 已转换托管于主地址)",
        "hf_mirror": f"{HF_MIRROR_BANGDREAM_REPO} (HF 镜像源仓)",
    },
]

SYNTH_TIMEOUT_SEC = 600.0
IDLE_SECONDS = 120
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _file_id(path):
    # Umeko creates fresh hard links in a temporary directory for every
    # utterance. Names and ctime change, but these identify the actual asset.
    stat = path.stat()
    return stat.st_dev, stat.st_ino or str(path.resolve()), stat.st_size, stat.st_mtime_ns


class _SpeechSession:
    """One serial, expiring engine per provider. Never cache a reply or WAV."""

    def __init__(self, context):
        self.context = context
        self.lock = threading.Lock()
        self.process = None
        self.key = None
        self.timer = None
        self.probed = None
        self.can_serve = False

    def _supports_serve(self, engine, identity):
        if self.probed != identity:
            try:
                help_text = subprocess.run(
                    [str(engine), "synth", "--help"], cwd=engine.parent, stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW,
                    timeout=3, check=True,
                ).stdout
            except (OSError, subprocess.SubprocessError):
                return False
            self.can_serve = b"--serve" in help_text.split()
            self.probed = identity
        return self.can_serve

    def _cancel_timer(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def _stop(self):
        self._cancel_timer()
        proc, self.process = self.process, None
        self.key = None
        if proc is not None:
            with proc:
                with suppress(OSError):
                    proc.stdin.close()
                try:
                    proc.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def close(self):
        with self.lock:
            self._stop()

    def _expire(self):
        with self.lock:
            # An expired timer can be waiting behind a newer request.
            if self.timer is threading.current_thread():
                self._stop()

    def _check(self, cancelled, deadline):
        if cancelled.is_set() or self.context.cancelled.is_set():
            raise ProviderError("语音合成已取消")
        if time.monotonic() >= deadline:
            raise ProviderError("haidass-qwen3-tts 语音合成超时")

    @staticmethod
    def _exchange(proc, text, output):
        payload = json.dumps({"text": text, "output": str(output)}, ensure_ascii=False)
        proc.stdin.write((payload + "\n").encode("utf-8"))
        proc.stdin.flush()
        line = proc.stdout.readline(65536)
        if not line:
            raise EOFError
        try:
            result = json.loads(line)
        except ValueError as exc:
            raise ProviderError("语音引擎响应无效") from exc
        if not isinstance(result, dict) or result.get("ok") is not True:
            error = result.get("error") if isinstance(result, dict) else None
            raise ProviderError(str(error or "语音合成失败")[:400])

    def _wait(self, proc, operation, cancelled, deadline):
        # Reads and writes can block on either platform. Kill the child before
        # joining the I/O worker on cancellation so a stalled pipe cannot hang.
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(operation)
            try:
                while not future.done():
                    self._check(cancelled, deadline)
                    wait([future], timeout=0.05)
                self._check(cancelled, deadline)
                return future.result()
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                raise

    def synth(self, engine, files, options, text, output, *, reusable):
        cancelled = self.context.request_cancelled
        deadline = time.monotonic() + SYNTH_TIMEOUT_SEC
        while not self.lock.acquire(timeout=0.05):
            self._check(cancelled, deadline)
        try:
            self._check(cancelled, deadline)
            self._cancel_timer()
            binary = _file_id(engine)
            cmd = [str(engine), "synth"]
            for flag, path in files:
                cmd.extend([flag, str(path)])
            cmd.extend(options)
            if not reusable or not self._supports_serve(engine, binary):
                self._stop()
                cmd.extend(["--text", text, "--output", str(output)])
                with subprocess.Popen(
                    cmd, cwd=engine.parent, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE, creationflags=NO_WINDOW,
                ) as proc:
                    _, stderr = self._wait(proc, proc.communicate, cancelled, deadline)
                    if proc.returncode or not output.is_file():
                        detail = stderr.decode("utf-8", errors="replace").strip()[-400:]
                        raise ProviderError(f"haidass-qwen3-tts 合成失败（exit={proc.returncode}）：{detail}")
                return

            key = (binary, tuple((flag, _file_id(path)) for flag, path in files), tuple(options))
            if self.process is not None and (self.key != key or self.process.poll() is not None):
                self._stop()
            # A previously healthy engine might exit between poll and write.
            # Retry this local request once, never replay a reported model error.
            for _ in range(2):
                self._check(cancelled, deadline)
                reused = self.process is not None
                if not reused:
                    self.process = subprocess.Popen(
                        [*cmd, "--serve"], cwd=engine.parent, stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW,
                    )
                    self.key = key
                proc = self.process
                try:
                    self._wait(proc, lambda: self._exchange(proc, text, output), cancelled, deadline)
                    break
                except (EOFError, BrokenPipeError):
                    self._stop()
                    if not reused:
                        raise ProviderError("语音引擎提前退出") from None
                    output.unlink(missing_ok=True)
            if not output.is_file():
                raise ProviderError("语音引擎未生成 WAV 文件")
            self.timer = threading.Timer(IDLE_SECONDS, self._expire)
            self.timer.daemon = True
            self.timer.start()
        except BaseException:
            self._stop()
            raise
        finally:
            self.lock.release()


def platform_key() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if machine in ("amd64", "x86_64"):
        arch = "x86_64"
    elif machine in ("arm64", "aarch64"):
        arch = "arm64"
    else:
        arch = machine
    if sys_name == "darwin":
        return f"macos-{arch}"
    if sys_name == "windows":
        return f"windows-{arch}"
    return f"linux-{arch}"


class Qwen3TtsProvider(Provider):
    supports_managed_gguf_paths = True

    def __init__(self, context: ProviderContext):
        super().__init__(context)
        self._pkg_root = Path(__file__).resolve().parent.parent
        self._session = _SpeechSession(context)

    def close(self):
        super().close()
        self._session.close()

    def _model_dir(self) -> Path:
        raw = str(self.context.secrets.get("model_directory") or "").strip()
        if raw:
            return Path(raw).expanduser()
        return self.context.state_dir / "models"

    def _voices_dir(self) -> Path:
        raw = str(self.context.secrets.get("voices_directory") or "").strip()
        if raw:
            return Path(raw).expanduser()
        return self.context.state_dir / "voices"

    def _engine_path(self) -> Path:
        raw = str(self.context.secrets.get("engine_path") or "").strip()
        if raw:
            p = Path(raw).expanduser()
            if p.is_file():
                return p
            raise ProviderError(f"自定义的 haidass-qwen3-tts 引擎路径不存在：{p}")
        plat = platform_key()
        exe = "haidass-qwen3-tts.exe" if plat.startswith("windows-") else "haidass-qwen3-tts"
        bundled = self._pkg_root / "engines" / plat / exe
        if bundled.is_file() and not bundled.is_symlink():
            if os.name != "nt" and not os.access(bundled, os.X_OK):
                bundled.chmod(0o755)
            return bundled
        raise ProviderError(
            f"未找到当前平台（{plat}）的 haidass-qwen3-tts 引擎：{bundled}。"
            "请下载对应平台的 Provider 包，或在配置中填写 engine_path。"
        )

    def _find_first(self, directory: Path, candidates: list[str]) -> Path | None:
        for name in candidates:
            p = directory / name
            if p.is_file() and p.stat().st_size > 1024:
                return p
        return None

    def _find_tokenizer(self, model_dir: Path) -> Path | None:
        return self._find_first(
            model_dir,
            [
                "qwen-tokenizer-12hz-Q8_0.gguf",
                "qwen-tokenizer-12hz-BF16.gguf",
                "qwen-tokenizer-12hz-F32.gguf",
            ],
        )

    def _find_talker(self, model_dir: Path, kind: str) -> Path | None:
        if kind == "bangdream":
            return self._find_first(
                model_dir,
                [
                    "qwen-talker-1.7b-bangdream-Q4_K_M.gguf",
                    "qwen-talker-1.7b-bangdream-Q8_0.gguf",
                ],
            )
        if kind == "base":
            return self._find_first(
                model_dir,
                [
                    "qwen-talker-0.6b-base-Q4_K_M.gguf",
                    "qwen-talker-0.6b-base-Q8_0.gguf",
                    "qwen-talker-1.7b-base-Q4_K_M.gguf",
                ],
            )
        return self._find_first(
            model_dir,
            [
                "qwen-talker-0.6b-customvoice-Q4_K_M.gguf",
                "qwen-talker-0.6b-customvoice-Q8_0.gguf",
                "qwen-talker-1.7b-customvoice-Q4_K_M.gguf",
            ],
        )

    def _missing_weights_message(
        self, model_dir: Path, voices_dir: Path, missing_desc: list[str]
    ) -> str:
        lines = [
            "MODEL_NOT_READY: Haidass Qwen3-TTS 本地权重尚未就绪，请先下载所需 GGUF 权重后再重新调用语音合成。",
            "",
            f"缺失项：{'; '.join(missing_desc)}",
            f"权重保存目录（model_directory）：{model_dir}",
            f"克隆音色包目录（voices_directory）：{voices_dir}",
            "",
            "可选与必选权重列表（下载后直接放入上述 model_directory 即可，无需解压）：",
        ]
        for item in WEIGHT_CATALOG:
            lines.append(f"- {item['file']} ({item['size']}) — {item['desc']}")
            lines.append(f"  - 主地址（Haidass Release）：{item['primary']}")
            lines.append(f"  - 备地址（Hugging Face）：{item['hf']}")
            lines.append(f"  - 镜像备地址（HF Mirror）：{item['hf_mirror']}")
        lines.extend(
            [
                "",
                "推荐最小组合：",
                "  1) 通用中英混读（9 官方音色）：下载 qwen-tokenizer-12hz-Q8_0.gguf + qwen-talker-0.6b-customvoice-Q4_K_M.gguf",
                "  2) BanG Dream! 角色（含 mygo_tomori / mygo_anon）：额外下载 qwen-talker-1.7b-bangdream-Q4_K_M.gguf",
                "  3) 离线声音克隆（.qvoice）：额外下载 qwen-talker-0.6b-base-Q4_K_M.gguf，使用 `haidass-qwen3-tts clone` 生成 .qvoice 放入 voices 目录",
            ]
        )
        return "\n".join(lines)

    def authenticate(self, credentials: dict[str, str]) -> dict:
        self._session.close()
        for key in ("model_directory", "voices_directory", "engine_path"):
            val = str(credentials.get(key) or "").strip()
            if val:
                self.context.secrets.set(key, val)
            else:
                self.context.secrets.delete(key)
        model_dir = self._model_dir()
        tok_ok = self._find_tokenizer(model_dir) is not None
        cv_ok = self._find_talker(model_dir, "customvoice") is not None
        status = "就绪" if (tok_ok and cv_ok) else "待下载权重（首次调用将给出下载地址）"
        return {"account": f"Local Qwen3-TTS ({status})"}

    def card_status(self) -> str:
        model_dir = self._model_dir()
        tok = self._find_tokenizer(model_dir)
        cv = self._find_talker(model_dir, "customvoice")
        base = self._find_talker(model_dir, "base")
        bd = self._find_talker(model_dir, "bangdream")
        ready = []
        if cv:
            ready.append("CustomVoice")
        if base:
            ready.append("Base克隆")
        if bd:
            ready.append("BanG Dream!")
        if tok and ready:
            return f"已就绪：{' / '.join(ready)}（{model_dir}）"
        return f"待下载权重（{model_dir}）"

    def list_models(self, refresh: bool = False) -> list[dict]:
        return [
            {
                "id": MODEL_CUSTOMVOICE,
                "name": "Qwen3-TTS 0.6B CustomVoice (9 官方音色 · 中英混读推荐)",
                "capabilities": ["speech"],
            },
            {
                "id": MODEL_BANGDREAM,
                "name": "Qwen3-TTS 1.7B BanG Dream! (49 角色含 mygo_tomori / mygo_anon)",
                "capabilities": ["speech"],
            },
            {
                "id": MODEL_BASE,
                "name": "Qwen3-TTS 0.6B Base (离线零样本声音克隆 .qvoice)",
                "capabilities": ["speech"],
            },
        ]

    def generate_speech(self, model: str, text: str, parameters: dict[str, Any]) -> list[dict]:
        clean_text = (text or "").strip()
        if not clean_text:
            raise ProviderError("语音合成文本不能为空")

        params = parameters if isinstance(parameters, dict) else {}
        cfg = self.context.config if isinstance(self.context.config, dict) else {}
        model_dir = self._model_dir()
        voices_dir = self._voices_dir()
        engine = self._engine_path()

        voice_raw = str(params.get("voice") or cfg.get("default_voice") or "vivian").strip()
        voice_lc = voice_raw.lower()
        language = str(params.get("language") or cfg.get("default_language") or "auto").strip()
        instruct = str(params.get("instruct") or params.get("instructions") or "").strip()
        ref_wav = str(params.get("ref_wav") or "").strip()
        ref_text = str(params.get("ref_text") or "").strip()

        # Check if voice resolves to a .qvoice pack
        qvoice_path: Path | None = None
        if voice_raw.endswith(".qvoice") and Path(voice_raw).expanduser().is_file():
            qvoice_path = Path(voice_raw).expanduser()
        elif (voices_dir / f"{voice_raw}.qvoice").is_file():
            qvoice_path = voices_dir / f"{voice_raw}.qvoice"

        # Determine which talker family is needed
        if ref_wav or qvoice_path is not None or model == MODEL_BASE:
            talker_kind = "base"
        elif model == MODEL_BANGDREAM or voice_lc.startswith(BANGDREAM_PREFIXES):
            talker_kind = "bangdream"
        else:
            talker_kind = "customvoice"

        # A resident process keeps its GGUF files mapped. On Windows use
        # stable paths supplied by Umeko instead of per-call temporary links.
        managed = self.context.secrets.get("qwen3_gguf_paths")
        if managed:
            tokenizer_gguf = Path(managed["tokenizer"])
            talker_gguf = Path(managed["talker"])
        else:
            tokenizer_gguf = self._find_tokenizer(model_dir)
            talker_gguf = self._find_talker(model_dir, talker_kind)

        missing = []
        if tokenizer_gguf is None:
            missing.append("12Hz 声学编解码器 qwen-tokenizer-12hz-Q8_0.gguf（或 BF16）")
        if talker_gguf is None:
            if talker_kind == "bangdream":
                missing.append("BanG Dream! 角色权重 qwen-talker-1.7b-bangdream-Q4_K_M.gguf")
            elif talker_kind == "base":
                missing.append("声音克隆基础权重 qwen-talker-0.6b-base-Q4_K_M.gguf")
            else:
                missing.append("官方 9 音色权重 qwen-talker-0.6b-customvoice-Q4_K_M.gguf")

        if missing:
            raise ProviderError(self._missing_weights_message(model_dir, voices_dir, missing))

        assert tokenizer_gguf is not None and talker_gguf is not None

        backend = str(params.get("backend") or cfg.get("backend") or "auto").strip().lower()
        if backend not in {"auto", "cpu", "mlx"}:
            raise ProviderError("推理后端必须是 auto、cpu 或 mlx")
        threads = int(params.get("threads") or cfg.get("threads") or 0)
        temperature = float(params.get("temperature", cfg.get("temperature", 0.9)))
        top_k = int(params.get("top_k", cfg.get("top_k", 50)))
        top_p = float(params.get("top_p", cfg.get("top_p", 1.0)))
        rep_pen = float(params.get("repetition_penalty", cfg.get("repetition_penalty", 1.05)))
        max_tokens = int(params.get("max_tokens", cfg.get("max_tokens", 2048)))
        seed = int(params.get("seed", 42))

        with tempfile.TemporaryDirectory(prefix="haidass_qwen3_tts_") as tmpdir:
            out_wav = Path(tmpdir) / "speech.wav"
            files = [("--talker", talker_gguf), ("--tokenizer", tokenizer_gguf)]
            options = [
                "--language",
                language,
                "--temperature",
                str(temperature),
                "--top-k",
                str(top_k),
                "--top-p",
                str(top_p),
                "--repetition-penalty",
                str(rep_pen),
                "--max-tokens",
                str(max_tokens),
                "--seed",
                str(seed),
            ]
            # Leave the default off the command line for pre-MLX engines.
            if backend != "auto":
                options.extend(["--backend", backend])
            if threads > 0:
                options.extend(["--threads", str(threads)])
            if instruct:
                options.extend(["--instruct", instruct])
            if qvoice_path is not None:
                files.append(("--voice", qvoice_path))
            elif ref_wav:
                options.extend(["--ref-wav", ref_wav])
                if ref_text:
                    options.extend(["--ref-text", ref_text])
            else:
                speaker_arg = voice_lc
                if talker_kind == "customvoice" and speaker_arg not in OFFICIAL_SPEAKERS:
                    speaker_arg = "vivian"
                options.extend(["--speaker", speaker_arg])

            try:
                temporary = os.name == "nt" and ".tts-runtime" in talker_gguf.parts
                self._session.synth(engine, files, options, clean_text, out_wav,
                                    reusable=not ref_wav and not temporary)
            except OSError as exc:
                raise ProviderError(f"无法运行 haidass-qwen3-tts 引擎：{exc}") from exc

            wav_bytes = out_wav.read_bytes()
            return [{"data": wav_bytes, "mimeType": "audio/wav"}]


def create_provider(context: ProviderContext) -> Provider:
    return Qwen3TtsProvider(context)
