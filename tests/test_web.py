import time

import pytest
from conftest import FakeTranslator, make_segments, needs_ffmpeg

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from subpipe import pipeline  # noqa: E402
from subpipe.config import has_key, load_provider_keys  # noqa: E402
from subpipe.web.app import create_app  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("SUBPIPE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)  # no stray .env
    with TestClient(create_app(tmp_path / "jobs")) as c:
        yield c


def _wait(client, job_id, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["status"] in ("done", "error"):
            return data
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_page_and_assets_are_served(client):
    page = client.get("/")
    assert page.status_code == 200
    assert 'dir="rtl"' in page.text
    font = "/static/fonts/plex-arabic-arabic-400.woff2"
    for asset in ("/static/app.css", "/static/app.js", font):
        assert client.get(asset).status_code == 200
    assert client.get(font).headers["content-type"] == "font/woff2"


def test_config_reports_keys_without_values(client, monkeypatch):
    monkeypatch.setattr("subpipe.web.app.ollama_running", lambda host: True)
    data = client.get("/api/config").json()
    ready = {p["id"]: p["ready"] for p in data["providers"]}
    assert ready == {"anthropic": True, "openai": False, "ollama": True}
    assert "test-key" not in str(data)
    assert "small" in data["whisper_models"]
    assert data["rules"]["max_chars_per_line"] == 42


def test_rejects_unsupported_file(client):
    r = client.post("/api/jobs", files={"video": ("notes.txt", b"hi", "text/plain")})
    assert r.status_code == 400
    assert "غير مدعوم" in r.json()["detail"]


def test_rejects_provider_without_key(client):
    r = client.post(
        "/api/jobs",
        files={"video": ("clip.mp4", b"x", "video/mp4")},
        data={"provider": "openai"},
    )
    assert r.status_code == 400
    assert "مفتاح" in r.json()["detail"]


def test_unknown_job_and_file(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/nope/files/output.ar.srt").status_code == 404


@needs_ffmpeg
def test_job_runs_and_serves_results(client, tone_video, monkeypatch):
    stages = []
    real_run = pipeline.run

    def spy_run(*args, on_stage, **kw):
        def record(stage):
            stages.append(stage)
            on_stage(stage)

        return real_run(*args, on_stage=record, **kw)

    monkeypatch.setattr(pipeline, "run", spy_run)
    monkeypatch.setattr(pipeline, "transcribe", lambda wav, **kw: make_segments(2))
    monkeypatch.setattr(pipeline, "make_translator", lambda s, p: FakeTranslator(price=(4.0, 20.0)))

    with tone_video.open("rb") as f:
        r = client.post(
            "/api/jobs",
            files={"video": ("my clip.mp4", f, "video/mp4")},
            data={"provider": "anthropic", "align": "false"},
        )
    assert r.status_code == 200, r.text
    data = _wait(client, r.json()["id"])
    assert data["status"] == "done", data["error"]
    assert stages == ["audio", "transcribe", "translate", "subtitles"]
    assert data["summary"]["subtitles"] == 2
    assert data["summary"]["cost_usd"] is not None
    assert data["rows"][0]["translation"].startswith("سطر")
    assert "‏" not in data["rows"][0]["translation"]
    assert "output.ar.srt" in data["files"]

    job = data["id"]
    srt = client.get(f"/api/jobs/{job}/files/output.ar.srt")
    assert srt.status_code == 200
    assert "my%20clip.output.ar.srt" in srt.headers["content-disposition"]
    assert client.get(f"/api/jobs/{job}/files/input.mp4").status_code == 404
    assert client.get(f"/api/jobs/{job}/files/..%2Finput.mp4").status_code == 404

    media = client.get(f"/api/jobs/{job}/media", headers={"Range": "bytes=0-99"})
    assert media.status_code == 206 and media.headers["content-type"] == "video/mp4"
    vtt = client.get(f"/api/jobs/{job}/subtitles.vtt")
    assert vtt.status_code == 200 and vtt.text.startswith("WEBVTT")
    assert "-->" in vtt.text and "," not in vtt.text.split("-->")[0].splitlines()[-1]

    pv = client.post(f"/api/jobs/{job}/preview", json={"start": 0, "duration": 1})
    assert pv.status_code == 200, pv.text
    video = client.get(pv.json()["url"])
    assert video.status_code == 200 and video.headers["content-type"] == "video/mp4"

    late = client.post(f"/api/jobs/{job}/preview", json={"start": 999, "duration": 5})
    assert late.status_code == 400


def test_failed_job_reports_the_error(client, tmp_path):
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"not a video")
    with bad.open("rb") as f:
        r = client.post("/api/jobs", files={"video": ("broken.mp4", f, "video/mp4")})
    data = _wait(client, r.json()["id"])
    assert data["status"] == "error"
    assert data["error"]


def test_load_provider_keys_fills_only_missing(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=from-file\nOPENAI_API_KEY=file-openai\nOTHER=x\n")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    monkeypatch.delenv("OTHER", raising=False)
    load_provider_keys(env)
    import os

    assert os.environ["ANTHROPIC_API_KEY"] == "from-file"
    assert os.environ["OPENAI_API_KEY"] == "from-env"
    assert "OTHER" not in os.environ
    assert has_key("anthropic") and has_key("ollama")


def test_ollama_not_ready_when_nothing_listens():
    from subpipe.web.app import ollama_running

    assert ollama_running("http://127.0.0.1:9", timeout=0.2) is False


def test_meta_reports_version(client):
    from subpipe import __version__

    assert client.get("/api/meta").json() == {"version": __version__}


def test_srt_to_vtt():
    from subpipe.web.app import srt_to_vtt

    out = srt_to_vtt("\ufeff1\r\n00:00:01,500 --> 00:00:02,000\r\nمرحبًا, أهلًا\r\n")
    assert out == "WEBVTT\n\n1\n00:00:01.500 --> 00:00:02.000\nمرحبًا, أهلًا\n"


@needs_ffmpeg
def test_editing_a_line_rewrites_the_srt(client, tone_video, monkeypatch):
    monkeypatch.setattr(pipeline, "transcribe", lambda wav, **kw: make_segments(5))
    monkeypatch.setattr(pipeline, "make_translator", lambda s, p: FakeTranslator())
    with tone_video.open("rb") as f:
        r = client.post(
            "/api/jobs",
            files={"video": ("clip.mp4", f, "video/mp4")},
            data={"align": "false"},
        )
    data = _wait(client, r.json()["id"])
    assert data["status"] == "done", data["error"]
    job = data["id"]
    uncertain = next(row for row in data["rows"] if "llm_uncertain" in row["flags"])

    ok = client.patch(f"/api/jobs/{job}/subtitles/{uncertain['index']}", json={"reviewed": True})
    assert ok.status_code == 200
    assert "llm_uncertain" not in ok.json()["row"]["flags"]
    assert ok.json()["row"]["reviewed"] is True

    first = data["rows"][0]["index"]
    long_text = "كلمة " * 30
    res = client.patch(f"/api/jobs/{job}/subtitles/{first}", json={"text": long_text})
    assert res.status_code == 200
    row = res.json()["row"]
    assert row["edited"] is True and "line_too_long" in row["flags"]
    assert res.json()["edited"] == 1

    res = client.patch(f"/api/jobs/{job}/subtitles/{first}", json={"text": "سطر, قصير"})
    assert "line_too_long" not in res.json()["row"]["flags"]
    srt = client.get(f"/api/jobs/{job}/files/output.ar.srt").text
    assert "‏سطر، قصير" in srt
    assert "سطر، قصير" in client.get(f"/api/jobs/{job}/subtitles.vtt").text

    blank = client.patch(f"/api/jobs/{job}/subtitles/{first}", json={"text": "  \n "})
    assert blank.status_code == 400
    assert client.patch(f"/api/jobs/{job}/subtitles/999", json={"text": "x"}).status_code == 404
