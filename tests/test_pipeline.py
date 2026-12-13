import json
import sys
import types

from conftest import FakeTranslator, make_segments, needs_ffmpeg

from subpipe import pipeline
from subpipe.align import align_segments
from subpipe.config import Settings
from subpipe.models import Flag, Segment, Word
from subpipe.srt_io import read_srt


@needs_ffmpeg
def test_pipeline_end_to_end_with_fakes(tone_video, tmp_path, monkeypatch):
    def fake_transcribe(wav, **kw):
        segs = make_segments(4)
        segs[1].avg_logprob = -1.5  # low confidence
        return segs

    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
    monkeypatch.setattr(
        pipeline, "make_translator", lambda s, p: FakeTranslator(batch_size=20, price=(4.0, 20.0))
    )
    out = tmp_path / "out"
    settings = Settings(cache_dir=tmp_path / "c", align=False)
    result = pipeline.run(tone_video, out, settings, "anthropic")
    subs = read_srt(result.srt_path)
    assert [s.content.lstrip("‏") for s in subs] == ["سطر 1", "سطر 2", "سطر 3", "سطر 4"]
    assert (out / "source.en.srt").exists()
    assert result.report_md.exists() and result.report_csv.exists()
    low = [s for s in result.subtitles if Flag.LOW_ASR_CONFIDENCE in s.flags]
    assert [s.segment_id for s in low] == [2]
    log = json.loads(result.log_path.read_text(encoding="utf-8"))
    assert log["subtitles"] == 4
    assert log["media_duration_s"] > 1.9
    assert log["cost_usd"] is not None and log["real_time_factor"] is not None
    assert log["flag_counts"]["low_asr_confidence"] == 1


def test_alignment_falls_back_per_segment(tmp_path, monkeypatch):
    fake = types.ModuleType("whisperx")
    fake.load_align_model = lambda **kw: ("model", {"language": "en"})
    fake.load_audio = lambda path: [0.0]

    def align(transcript, *args, **kwargs):
        seg = transcript[0]
        if "bad" in seg["text"]:
            raise RuntimeError("cannot align")
        return {
            "segments": [
                {
                    "words": [
                        {
                            "word": w,
                            "start": seg["start"] + i * 0.1,
                            "end": seg["start"] + i * 0.1 + 0.05,
                        }
                        for i, w in enumerate(seg["text"].split())
                    ]
                }
            ]
        }

    fake.align = align
    monkeypatch.setitem(sys.modules, "whisperx", fake)
    segs = [
        Segment(
            id=1,
            start=1.0,
            end=2.0,
            text="good words",
            words=[
                Word(text="good", start=1, end=1.2, probability=0.3),
                Word(text="words", start=1.3, end=1.5, probability=0.9),
            ],
        ),
        Segment(id=2, start=3.0, end=4.0, text="bad words"),
    ]
    out = align_segments(segs, tmp_path / "a.wav", language="en")
    assert out[0].alignment_fallback is False
    assert [w.start for w in out[0].words] == [1.0, 1.1]
    assert out[0].words[0].probability == 0.3  # carried over from ASR
    assert out[1].alignment_fallback is True and out[1].start == 3.0
