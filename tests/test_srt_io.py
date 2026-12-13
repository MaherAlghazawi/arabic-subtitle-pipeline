from subpipe.arabic import RLM
from subpipe.models import Subtitle
from subpipe.pipeline import segments_from_srt
from subpipe.srt_io import read_srt, write_subtitles


def test_srt_round_trip_keeps_arabic_lines_and_timing(tmp_path):
    subs = [
        Subtitle(
            index=1,
            start=0.5,
            end=2.25,
            lines=[RLM + "مرحباً، كيف حالك؟"],
            source_text="Hello, how are you?",
            segment_id=1,
        ),
        Subtitle(
            index=2, start=3.0, end=4.0, lines=["سطر أول", "سطر ثانٍ"], source_text="x", segment_id=2
        ),
    ]
    path = write_subtitles(subs, tmp_path / "out.ar.srt")
    parsed = read_srt(path)
    assert parsed[0].content == RLM + "مرحباً، كيف حالك؟"
    assert parsed[1].content == "سطر أول\nسطر ثانٍ"
    assert parsed[0].start.total_seconds() == 0.5
    assert parsed[0].end.total_seconds() == 2.25
    assert [s.index for s in parsed] == [1, 2]


def test_segments_from_srt_joins_lines(tmp_path):
    p = tmp_path / "in.srt"
    p.write_text("1\n00:00:01,000 --> 00:00:02,500\nHello\nthere\n\n", encoding="utf-8")
    segs = segments_from_srt(p)
    assert segs[0].text == "Hello there"
    assert segs[0].start == 1.0 and segs[0].end == 2.5
