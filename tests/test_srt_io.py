from subpipe.models import Segment, TranslatedSegment
from subpipe.pipeline import segments_from_srt
from subpipe.srt_io import read_srt, write_srt


def test_srt_round_trip_keeps_arabic_and_timing(tmp_path):
    items = [
        TranslatedSegment(
            segment=Segment(id=1, start=0.5, end=2.25, text="Hello"), translation="مرحباً، كيف حالك؟"
        ),
        TranslatedSegment(
            segment=Segment(id=2, start=3.0, end=4.0, text="Fine"), translation="بخير"
        ),
    ]
    path = write_srt(items, tmp_path / "out.ar.srt")
    subs = read_srt(path)
    assert [s.content for s in subs] == ["مرحباً، كيف حالك؟", "بخير"]
    assert subs[0].start.total_seconds() == 0.5
    assert subs[0].end.total_seconds() == 2.25
    assert [s.index for s in subs] == [1, 2]


def test_segments_from_srt_joins_lines(tmp_path):
    p = tmp_path / "in.srt"
    p.write_text("1\n00:00:01,000 --> 00:00:02,500\nHello\nthere\n\n", encoding="utf-8")
    segs = segments_from_srt(p)
    assert segs[0].text == "Hello there"
    assert segs[0].start == 1.0 and segs[0].end == 2.5
