import json

from conftest import FakeTranslator, make_segments, needs_ffmpeg

from subpipe import pipeline
from subpipe.config import Settings
from subpipe.srt_io import read_srt


@needs_ffmpeg
def test_pipeline_end_to_end_with_fakes(tone_video, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "transcribe", lambda wav, **kw: make_segments(4))
    monkeypatch.setattr(
        pipeline, "make_translator", lambda s, p: FakeTranslator(batch_size=20, price=(4.0, 20.0))
    )
    out = tmp_path / "out"
    result = pipeline.run(tone_video, out, Settings(cache_dir=tmp_path / "c"), "anthropic")
    subs = read_srt(result.srt_path)
    assert [s.content for s in subs] == ["سطر 1", "سطر 2", "سطر 3", "سطر 4"]
    assert (out / "source.en.srt").exists()
    log = json.loads(result.log_path.read_text(encoding="utf-8"))
    assert log["segments"] == 4
    assert log["media_duration_s"] > 1.9
    assert log["cost_usd"] is not None
    assert log["real_time_factor"] is not None
