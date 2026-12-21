import pytest

from subpipe.arabic import RLM, visible_length
from subpipe.models import Flag, Segment, Subtitle, TranslatedSegment, Word
from subpipe.segment import (
    LONG_PAUSE,
    SegmentationRules,
    break_lines,
    build_subtitles,
    check_rules,
    inside_expression,
    mark_clip_edges,
    mark_partial,
    protected_comma,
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


# ---------------------------------------------------------------- phrase-aware splitting


@pytest.mark.parametrize(
    ("text", "comma_after", "expected"),
    [
        ("because garbage in, garbage out.", "in,", True),
        ("no pain, no gain.", "pain,", True),
        ("easy come, easy go", "come,", True),
        ("out of sight, out of mind.", "sight,", True),
        ("the size, the number of rooms, and the distance", "size,", False),
        ("Learning, or training, just means", "Learning,", False),
    ],
)
def test_protected_comma(text, comma_after, expected):
    tokens = text.split()
    assert protected_comma(tokens, tokens.index(comma_after)) is expected


def _with_pause(text: str, after: str, pause: float, step: float = 0.3) -> list[Word]:
    words, t = [], 0.0
    for w in text.split():
        words.append(Word(text=w, start=t, end=t + step - 0.05, probability=0.9))
        t += step + (pause if w == after else 0.0)
    return words


def test_speaker_pause_inside_idiom_does_not_split_it():
    text = (
        "Fixing all of this is called data cleaning, and it's a huge part of the real job, "
        "because garbage in, garbage out. But computers don't understand houses."
    )
    words = _with_pause(text, "in,", 0.8, step=0.4)
    out = resegment([Segment(id=1, start=0, end=words[-1].end, text=text, words=words)], R)
    assert any(s.text.endswith("garbage in, garbage out.") for s in out)
    assert not any(s.text.startswith("garbage out.") for s in out)


def test_long_pause_still_ends_a_unit():
    text = "So the answer is, after a long silence, forty two."
    words = _with_pause(text, "is,", LONG_PAUSE + 0.5)
    out = resegment([Segment(id=1, start=0, end=words[-1].end, text=text, words=words)], R)
    assert [s.text for s in out] == ["So the answer is,", "after a long silence, forty two."]


def test_forced_cut_avoids_a_unit_too_short_to_read():
    text = (
        "For every house, take the difference between the predicted and the real price "
        "and square it. So negative errors don't cancel out positive ones."
    )
    seg = Segment(id=1, start=0, end=10, text="", words=words_from(text, 0, 0.2))
    out = resegment([seg], R)
    assert all(s.end - s.start >= R.min_duration for s in out)
    assert out[0].text == "For every house, take the difference between the predicted"
    assert out[1].text == "and the real price and square it."


def test_srt_cues_without_words_are_regrouped_at_sentences():
    segs = [
        Segment(id=1, start=0.0, end=4.0, text="the stuff behind ChatGPT. Like nesting dolls."),
        Segment(id=2, start=4.2, end=8.0, text="Deep learning, inside machine learning, inside"),
        Segment(id=3, start=8.1, end=10.0, text="AI. It all starts with data."),
    ]
    out = resegment(segs, R)
    texts = [s.text for s in out]
    assert "Deep learning, inside machine learning, inside AI." in texts
    assert all(not s.words for s in out)  # estimated word times are not passed on
    whole = next(s for s in out if s.text.startswith("Deep"))
    assert whole.timing_estimated  # it ends inside cue 3
    first = out[0]
    assert first.start == 0.0 and first.timing_estimated  # ends inside cue 1


def test_srt_cue_kept_whole_has_exact_times():
    segs = [
        Segment(id=1, start=0.0, end=2.0, text="Hello there."),
        Segment(id=2, start=3.0, end=5.0, text="How are you today?"),
    ]
    out = resegment(segs, R)
    assert [(s.start, s.end, s.timing_estimated) for s in out] == [
        (0.0, 2.0, False),
        (3.0, 5.0, False),
    ]


def test_unpunctuated_srt_keeps_its_cues():
    segs = [Segment(id=i, start=i * 2.0, end=i * 2.0 + 1.5, text=f"line {i}") for i in (1, 2)]
    assert resegment(segs, R) == segs


def test_clip_edges_marked_when_clip_starts_and_ends_mid_sentence():
    segs = [
        Segment(id=1, start=0, end=2, text="that learns from data instead."),
        Segment(id=2, start=2, end=4, text="And deep learning is"),
    ]
    mark_clip_edges(segs)
    assert segs[0].starts_mid_sentence and not segs[0].ends_mid_sentence
    assert segs[1].ends_mid_sentence and not segs[1].starts_mid_sentence


def test_clip_edges_not_marked_for_whole_sentences():
    segs = [Segment(id=1, start=0, end=2, text="And real data is messy.")]
    mark_clip_edges(segs)
    assert not segs[0].starts_mid_sentence and not segs[0].ends_mid_sentence


def test_partial_sentence_gets_ellipsis_and_flag():
    seg = Segment(id=1, start=0, end=2, text="that learns from data instead.")
    seg.starts_mid_sentence = True
    subs = build_subtitles(
        [TranslatedSegment(segment=seg, translation="يتعلّم من البيانات بدلًا من ذلك.")], R
    )
    assert subs[0].lines[0].replace(RLM, "").startswith("…يتعلّم")
    assert Flag.PARTIAL_SENTENCE in subs[0].flags
    # a translator that already wrote the ellipsis does not get a second one
    assert mark_partial("…يتعلّم", seg) == "…يتعلّم"


def test_partial_sentence_at_clip_end_replaces_trailing_comma():
    seg = Segment(id=1, start=0, end=2, text="and the distance to the nearest")
    seg.ends_mid_sentence = True
    assert mark_partial("والمسافة إلى أقرب،", seg) == "والمسافة إلى أقرب…"


def test_line_break_not_inside_parallel_expression():
    # The only breaks that fit both lines fall inside the expression or after it.
    lines = break_lines("data quality matters, because garbage in, garbage out, always.", R)
    assert lines[1].startswith("because")


def test_inside_expression():
    tokens = ["because", "garbage", "in,", "garbage", "out."]
    assert [inside_expression(tokens, i) for i in range(1, 5)] == [False, True, True, True]
