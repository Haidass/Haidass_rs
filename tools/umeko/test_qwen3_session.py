"""Exercise the Provider with a small CLI stand-in, without GGUF weights or a GPU."""
import concurrent.futures
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from umeko_provider_sdk import ProviderContext, ProviderError, request_scope

source = Path(__file__).with_name("qwen3_tts_provider") / "scripts/provider.py"
spec = importlib.util.spec_from_file_location("qwen3_provider", source)
provider = importlib.util.module_from_spec(spec)
spec.loader.exec_module(provider)

FAKE = r"""
import json, sys, time
from pathlib import Path

def option(flag):
    return sys.argv[sys.argv.index(flag)+1]

if "--help" in sys.argv:
    print("--serve" if not Path("legacy").exists() else "--speaker")
elif "--serve" in sys.argv:
    assert "--text" not in sys.argv
    for raw in sys.stdin:
        r = json.loads(raw)
        if r["text"] == "fail":
            print('{"ok":false,"error":"bad voice"}', flush=True)
            continue
        if r["text"] == "stall":
            Path("waiting").touch()
            time.sleep(10)
        Path(r["output"]).write_text(r["text"], encoding="utf-8")
        print('{"ok":true}', flush=True)
else:
    Path(option("--output")).write_text(option("--text"), encoding="utf-8")
"""


@unittest.skipIf(os.name == "nt", "the fake CLI uses a POSIX shebang")
class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        binary = self.root / "fake"
        binary.write_text(f"#!{sys.executable}\n" + FAKE)
        binary.chmod(0o700)
        self.secrets = {"engine_path": str(binary), "model_directory": str(self.root),
                        "voices_directory": str(self.root)}
        self.client = provider.create_provider(ProviderContext({}, self.root, self.secrets))
        self.addCleanup(self.client.close)
        self.session = self.client._session
        self.files = ("qwen-talker-0.6b-base-Q4_K_M.gguf", "qwen-tokenizer-12hz-Q8_0.gguf", "demo.qvoice")
        for name in self.files:
            (self.root / name).write_bytes(bytes(2048))

    def generate(self, text, **kwargs):
        items = self.client.generate_speech(provider.MODEL_BASE, text, {"voice": "demo", **kwargs})
        return items[0]["data"].decode()

    def test_fresh_links_change_of_weights_and_parameters(self):
        with tempfile.TemporaryDirectory() as view:
            for name in self.files:
                os.link(self.root / name, Path(view) / name)
            self.secrets.update(model_directory=view, voices_directory=view)
            self.assertEqual(self.generate("第一句"), "第一句")
            proc = self.session.process
        self.secrets.update(model_directory=str(self.root), voices_directory=str(self.root))
        self.assertEqual(self.generate("第二句\n换行"), "第二句\n换行")
        self.assertIs(self.session.process, proc)
        voice = self.root / "demo.qvoice"
        voice.write_bytes(b"updated")
        self.generate("更新音色")
        self.assertIsNotNone(proc.poll())
        proc = self.session.process
        self.generate("设置", seed=7)
        self.assertIsNotNone(proc.poll())
        proc = self.session.process
        self.client.close()
        self.assertIsNotNone(proc.poll())

    def test_idle_renewal_and_recovery(self):
        with patch.object(provider, "IDLE_SECONDS", 0.5):
            self.generate("one")
            proc = self.session.process
            original = self.session.timer
            self.generate("two")
            self.assertTrue(original.finished.is_set())
            self.assertIsNot(self.session.timer, original)
            self.assertIs(self.session.process, proc)
            self.assertIsNone(proc.poll())
            proc.wait(timeout=2)
        self.generate("three")
        self.assertIsNot(self.session.process, proc)
        self.session.process.kill()
        self.session.process.wait(timeout=2)
        self.assertEqual(self.generate("four"), "four")

    def test_backend_switch_restarts_only_when_required(self):
        self.generate("auto")
        proc = self.session.process
        self.assertNotIn("--backend", proc.args)
        self.generate("mlx", backend="mlx")
        self.assertIsNotNone(proc.poll())
        proc = self.session.process
        self.assertEqual(proc.args[proc.args.index("--backend") + 1], "mlx")
        self.generate("mlx again", backend="mlx")
        self.assertIs(proc, self.session.process)
        self.generate("cpu", backend="cpu")
        self.assertIsNotNone(proc.poll())
        with self.assertRaises(ProviderError):
            self.generate("invalid", backend="unknown")

    def test_managed_paths_outlive_temporary_view(self):
        self.secrets.update(model_directory=str(self.root/"transient"), qwen3_gguf_paths={
            k: str(self.root/name) for k, name in zip(("talker", "tokenizer"), self.files)})
        self.assertEqual(self.generate("one"), "one")
        proc = self.session.process
        self.secrets["model_directory"] = str(self.root/"next")
        self.assertEqual(self.generate("two"), "two")
        self.assertIs(proc, self.session.process)

    def test_legacy_binary(self):
        (self.root / "legacy").touch()
        self.assertEqual(self.generate("one-shot"), "one-shot")
        self.assertIsNone(self.session.process)

    def test_request_cancel_and_concurrent_callers(self):
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            cancel = threading.Event()
            def run():
                with request_scope(cancel):
                    self.generate("stall")
            stalled = pool.submit(run)
            limit = time.monotonic() + 3
            while not (self.root / "waiting").exists() and time.monotonic() < limit:
                time.sleep(0.01)
            self.assertTrue((self.root / "waiting").exists())
            proc = self.session.process
            cancel.set()
            with self.assertRaisesRegex(ProviderError, "取消"):
                stalled.result(timeout=2)
            self.assertIsNotNone(proc.poll())
            texts = [str(n) for n in range(12)]
            self.assertEqual(list(pool.map(self.generate, texts)), texts)

    def test_reported_error_and_timeout(self):
        with self.assertRaisesRegex(ProviderError, "bad voice"):
            self.generate("fail")
        self.assertIsNone(self.session.process)
        with patch.object(provider, "SYNTH_TIMEOUT_SEC", 0.3):
            with self.assertRaisesRegex(ProviderError, "超时"):
                self.generate("stall")
        self.assertIsNone(self.session.process)


if __name__ == "__main__":
    unittest.main()
