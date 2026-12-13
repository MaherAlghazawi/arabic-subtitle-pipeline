import pytest

from subpipe.arabic import RLM, visible_length
from subpipe.models import Flag, Segment, Subtitle, TranslatedSegment, Word
from subpipe.segment import (
    SegmentationRules,
    break_lines,
    build_subtitles,
    check_rules,
    resegment,
    split_text,
)

R = SegmentationRules()


def words_from(text: str, start: float = 0.0, step: float = 0.3) -> list[Word]:
    out, t = [], start
    for w in text.split():
        out.append(Word(text=w, start=t, end=t + step - 0.05, probability=0.9))
        t += step
    return out


def test_short_text_stays_on_one_line():
    assert break_lines("قصير جداً", R) == ["قصير جداً"]


def test_line_break_prefers_punctuation_and_fits():
    lines = break_lines("مجموعة البيانات ليست سوى جدول ضخم، مثل هذا. كل صف فيه مثال", R)
    assert len(lines) == 2
    assert all(visible_length(x) <= 42 for x in lines)
    assert lines[0].endswith(("،", "."))


def test_line_break_avoids_ending_on_preposition():
    text = "the quick brown fox jumps over the lazy dog and runs into the forest"
    lines = break_lines(text, R)
    assert lines[0].split()[-1] not in {"the", "and", "into", "over"}


def test_diacritics_do_not_count_toward_line_length():
    text = "عَلَّمَ " * 6  # 6 words, 3 visible letters each
    assert visible_length(text.strip()) == 23
    assert break_lines(text, R) == [text.strip()]


def test_split_text_for_long_translation():
    text = (
        "مجموعة البيانات ليست سوى جدول ضخم، مثل هذا. كل صف فيه مثال واحد يُسمّى "
        "عيّنة، وكل عمود سِمة، أي خاصية قابلة للقياس في ذلك المثال."
    )
    chunks = split_text(text, R, 6.0)
    assert len(chunks) == 2
    assert chunks[0].endswith("هذا.")
    assert " ".join(chunks) == " ".join(text.split())


def test_resegment_ends_units_at_sentence_boundaries():
    s1 = Segment(
        id=1, start=0, end=3, text="", words=words_from("Every row is one example, called", 0.0)
    )
    s2 = Segment(
        id=2,
        start=1.8,
        end=4,
        text="",
        words=words_from("a sample. And every column is a feature.", 1.8),
    )
    out = resegment([s1, s2], R)
    assert out[0].text == "Every row is one example, called a sample."
    assert out[1].text == "And every column is a feature."
    assert [s.id for s in out] == [1, 2]


def test_resegment_respects_max_duration():
    seg = Segment(id=1, start=0, end=20, text="", words=words_from(" ".join(["word"] * 40), 0, 0.5))
    out = resegment([seg], R)
    assert all(s.end - s.start <= R.max_duration + 1e-6 for s in out)
    assert sum(len(s.words) for s in out) == 40


def test_resegment_passes_through_segments_without_words():
    seg = Segment(id=1, start=0, end=2, text="hello")
    assert resegment([seg], R) == [seg]


def _ts(text, start, end, id=1):
    return TranslatedSegment(
        segment=Segment(id=id, start=start, end=end, text="src"), translation=text
    )


def test_build_subtitles_rlm_punctuation_and_min_duration():
    subs = build_subtitles([_ts("نعم, بالتأكيد", 1.0, 1.4), _ts("حسناً", 5.0, 6.5, 2)], R)
    assert subs[0].lines == [RLM + "نعم، بالتأكيد"]
    assert subs[0].duration >= 1.0  # extended to the minimum duration
    assert Flag.TOO_SHORT not in subs[0].flags


def test_build_subtitles_keeps_min_gap():
    subs = build_subtitles([_ts("أ ب ت ث", 0.0, 2.0), _ts("ج ح خ", 2.0, 4.0, 2)], R)
    assert subs[1].start - subs[0].end >= R.min_gap - 1e-9


def test_long_translation_split_into_two_subtitles_with_estimated_timing():
    text = (
        "مجموعة البيانات ليست سوى جدول ضخم، مثل هذا. كل صف فيه مثال واحد يُسمّى "
        "عيّنة، وكل عمود سِمة، أي خاصية قابلة للقياس في ذلك المثال."
    )
    subs = build_subtitles([_ts(text, 10.0, 18.0)], R)
    assert len(subs) == 2
    assert subs[0].start == 10.0 and subs[-1].end == 18.0
    assert all(Flag.TIMING_ESTIMATED in s.flags for s in subs)
    assert [s.index for s in subs] == [1, 2]


@pytest.mark.parametrize(
    ("lines", "start", "end", "expected"),
    [
        (["x" * 43], 0, 5, Flag.LINE_TOO_LONG),
        (["a", "b", "c"], 0, 5, Flag.TOO_MANY_LINES),
        (["x" * 40], 0, 1.5, Flag.READING_SPEED),
        (["x"], 0, 0.5, Flag.TOO_SHORT),
        (["x"], 0, 8, Flag.TOO_LONG),
    ],
)
def test_check_rules(lines, start, end, expected):
    sub = Subtitle(index=1, start=start, end=end, lines=lines, source_text="", segment_id=1)
    assert expected in check_rules(sub, None, R)


def test_check_rules_gap():
    a = Subtitle(index=1, start=0, end=2, lines=["x"], source_text="", segment_id=1)
    b = Subtitle(index=2, start=2.01, end=4, lines=["y"], source_text="", segment_id=2)
    assert Flag.GAP_TOO_SMALL in check_rules(a, b, R)


def test_line_break_before_attached_preposition_not_inside_phrase():
    lines = break_lines("والتعلّم العميق هو تعلّم آلي بشبكات عصبية عملاقة،", R)
    assert lines == ["والتعلّم العميق هو تعلّم آلي", "بشبكات عصبية عملاقة،"]


def test_resegment_keeps_short_clause_with_its_sentence_end():
    text = (
        "and it's a huge part of the real job, because garbage in, garbage out. "
        "But computers don't understand houses."
    )
    seg = Segment(id=1, start=0, end=10, text="", words=words_from(text, 0, 0.25))
    out = resegment([seg], R)
    assert any(s.text.endswith("garbage in, garbage out.") for s in out)
    assert not any(s.text.startswith("garbage out.") for s in out)
