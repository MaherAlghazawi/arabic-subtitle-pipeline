from datetime import timedelta

import pytest
import srt
from conftest import needs_ffmpeg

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
def test_burn_preview_window_without_cues(tone_video, tmp_path):
    subs = tmp_path / "late.srt"
    subs.write_text(
        srt.compose([srt.Subtitle(1, timedelta(seconds=30), timedelta(seconds=31), "‏لاحقًا")]),
        encoding="utf-8",
    )
    out = burn_preview(tone_video, subs, tmp_path / "p.mp4", duration=1.0)
    assert out.exists()
