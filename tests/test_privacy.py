"""Privacy mode must not make any network call outside this machine."""

import json
import socket
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from conftest import make_segments, needs_ffmpeg

from subpipe import pipeline
from subpipe.config import Settings
from subpipe.privacy import NetworkBlocked, is_local_url, network_guard
from subpipe.translate import TranslationError, make_translator


def test_guard_blocks_external_dns_and_sockets():
    with network_guard():
        with pytest.raises(NetworkBlocked):
            socket.getaddrinfo("api.anthropic.com", 443)
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(NetworkBlocked):
                s.connect(("93.184.216.34", 443))
        finally:
            s.close()
        with pytest.raises(NetworkBlocked):
            socket.create_connection(("8.8.8.8", 53))


def test_guard_sets_hf_offline_and_restores(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    import os

    with network_guard():
        assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert "HF_HUB_OFFLINE" not in os.environ


def test_local_mode_refuses_cloud_providers_and_remote_ollama(tmp_path):
    with pytest.raises(TranslationError):
        make_translator(Settings(local=True, cache_dir=tmp_path), "anthropic")
    with pytest.raises(TranslationError):
        make_translator(
            Settings(local=True, ollama_host="http://10.0.0.5:11434", cache_dir=tmp_path), "ollama"
        )
    assert is_local_url("http://localhost:11434") and is_local_url("127.0.0.1:11434")


class _FakeOllama(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = json.loads(body["messages"][-1]["content"])
        lines = [
            {"id": x["id"], "text": f"سطر {x['id']}", "uncertain": False, "note": None}
            for x in user["translate"]
        ]
        payload = json.dumps(
            {
                "model": body["model"],
                "created_at": "2026-01-01T00:00:00Z",
                "done": True,
                "message": {"role": "assistant", "content": json.dumps({"lines": lines})},
                "prompt_eval_count": 10,
                "eval_count": 5,
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_ollama():
    server = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@needs_ffmpeg
def test_local_pipeline_runs_with_network_blocked(tone_video, tmp_path, monkeypatch, fake_ollama):
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    seen = {}

    def fake_transcribe(wav, **kw):
        seen.update(kw)
        # Any attempt to reach the internet from inside the run must fail.
        with pytest.raises(OSError, match="privacy mode blocked"):
            urllib.request.urlopen("https://huggingface.co", timeout=2)
        return make_segments(3)

    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
    settings = Settings(local=True, align=False, ollama_host=fake_ollama, cache_dir=tmp_path / "c")
    result = pipeline.run(tone_video, tmp_path / "out", settings, "anthropic")
    assert seen["local_files_only"] is True
    log = json.loads(result.log_path.read_text(encoding="utf-8"))
    assert log["provider"] == "ollama" and log["local_mode"] is True
    assert len(result.subtitles) == 3
