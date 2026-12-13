import json
from datetime import timedelta
from pathlib import Path

import pytest
import srt
from conftest import FakeTranslator, make_segments, needs_ffmpeg

from subpipe import pipeline
from subpipe.audio import probe_duration
from subpipe.preview import burn_preview, shifted_srt


def _cues():
    return [
        srt.Subtitle(1, timedelta(seconds=1), timedelta(seconds=3), "‏أ"),
        srt.Subtitle(2, timedelta(seconds=9), timedelta(seconds=12), "‏ب"),
        srt.Subtitle(3, timedelta(seconds=20), timedelta(seconds=22), "‏ج"),
    ]


def test_shifted_srt_cuts_and_moves_the_window():
    out = list(srt.parse(shifted_srt(_cues(), start=10, duration=8)))
    assert [c.content for c in out] == ["‏ب"]
    assert out[0].start == timedelta(0) and out[0].end == timedelta(seconds=2)


def test_shifted_srt_without_duration_keeps_the_rest():
    out = list(srt.parse(shifted_srt(_cues(), start=0, duration=None)))
    assert len(out) == 3 and out[2].start == timedelta(seconds=20)


@needs_ffmpeg
def test_burn_preview_renders_arabic(tone_video, tmp_path):
    subs = tmp_path / "out.ar.srt"
    subs.write_text(
        srt.compose([srt.Subtitle(1, timedelta(0), timedelta(seconds=1.5), "‏مرحباً بكم")]),
        encoding="utf-8",
    )
    out = burn_preview(tone_video, subs, tmp_path / "dir with space" / "p.mp4", duration=1.0)
    assert out.exists()
    assert probe_duration(out) == pytest.approx(1.0, abs=0.15)


@needs_ffmpeg
def test_burn_preview_rejects_start_past_end(tone_video, tmp_path):
    subs = tmp_path / "s.srt"
    subs.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="past the end"):
        burn_preview(tone_video, subs, tmp_path / "p.mp4", start=30)


@needs_ffmpeg
def test_ui_job_runs_pipeline_and_preview(tone_video, tmp_path, monkeypatch):
    from subpipe import ui

    monkeypatch.setattr(pipeline, "transcribe", lambda wav, **kw: make_segments(1))
    monkeypatch.setattr(pipeline, "make_translator", lambda s, p: FakeTranslator(price=(4.0, 20.0)))
    monkeypatch.setenv("SUBPIPE_CACHE_DIR", str(tmp_path / "cache"))
    summary, rows, files, preview = ui.run_job(
        str(tone_video), "anthropic", "", "small", None, False, False, True, 10, tmp_path / "w"
    )
    assert "1 subtitles" in summary
    assert rows[0][5] == "سطر 1"
    assert any(f.endswith("output.ar.srt") for f in files)
    assert Path(preview).exists()
    assert json.loads(Path([f for f in files if f.endswith(".json")][0]).read_text())


def test_ui_job_needs_a_file():
    from subpipe import ui

    with pytest.raises(ValueError, match="Upload"):
        ui.run_job(None, "anthropic", "", "small", None, False, False, False, 10)


def test_ui_builds():
    pytest.importorskip("gradio")
    from subpipe.ui import build_app

    assert build_app() is not None


def test_ui_launches_on_localhost():
    pytest.importorskip("gradio")
    import socket
    import urllib.request

    from subpipe.ui import launch

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = launch(port=port, prevent_thread_lock=True, quiet=True)
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/", timeout=10) as r:
            assert r.status == 200
    finally:
        app.close()
