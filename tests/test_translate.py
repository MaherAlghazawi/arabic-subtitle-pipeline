import json

import pytest
from conftest import FakeTranslator, make_segments

from subpipe.translate.base import MappingMismatch, TranslationError, validate_mapping
from subpipe.translate.cache import TranslationCache
from subpipe.translate.schema import TranslatedLine, TranslationBatch


def test_one_to_one_mapping_preserved_across_batches():
    segs = make_segments(45)
    tr = FakeTranslator(batch_size=20, context_size=3)
    out = tr.translate(segs)
    assert [o.segment.id for o in out] == [s.id for s in segs]
    assert all(o.translation == f"سطر {o.segment.id}" for o in out)
    assert tr.stats.requests == 3


def test_context_window_sent_but_not_translated():
    segs = make_segments(25)
    tr = FakeTranslator(batch_size=10, context_size=2)
    tr.translate(segs)
    second = json.loads(tr.calls[1])
    assert [x["id"] for x in second["context_before"]] == [9, 10]
    assert [x["id"] for x in second["translate"]] == list(range(11, 21))
    assert [x["id"] for x in second["context_after"]] == [21, 22]
    first = json.loads(tr.calls[0])
    assert first["context_before"] == []


@pytest.mark.parametrize("bad", ["drop", "swap", "invalid"])
def test_retry_on_bad_response(bad):
    tr = FakeTranslator(script=[bad, "ok"], batch_size=10)
    out = tr.translate(make_segments(5))
    assert len(out) == 5
    assert tr.stats.retries == 1


def test_gives_up_after_max_retries():
    tr = FakeTranslator(script=["drop"] * 5, batch_size=10, max_retries=3)
    with pytest.raises(TranslationError):
        tr.translate(make_segments(5))


def test_validate_mapping_rejects_empty_text():
    segs = make_segments(2)
    result = TranslationBatch(
        lines=[
            TranslatedLine(id=1, text="أ", uncertain=False),
            TranslatedLine(id=2, text=" ", uncertain=False),
        ]
    )
    with pytest.raises(MappingMismatch):
        validate_mapping(segs, result)


def test_uncertain_flags_are_kept():
    out = FakeTranslator(batch_size=20).translate(make_segments(10))
    assert [o.segment.id for o in out if o.uncertain] == [5, 10]


def test_cache_avoids_second_request(tmp_path):
    cache = TranslationCache(tmp_path)
    segs = make_segments(8)
    first = FakeTranslator(cache=cache, batch_size=20)
    first.translate(segs)
    second = FakeTranslator(cache=cache, batch_size=20)
    out = second.translate(segs)
    assert second.stats.requests == 0 and second.stats.cache_hits == 1
    assert len(out) == 8


def test_cost_from_token_usage():
    tr = FakeTranslator(batch_size=10, price=(4.0, 20.0))
    tr.translate(make_segments(20))  # 2 requests x (100 in, 50 out)
    assert tr.stats.usage.input_tokens == 200
    assert tr.stats.cost_usd == pytest.approx((200 * 4 + 100 * 20) / 1e6)


def test_unknown_price_gives_no_cost():
    tr = FakeTranslator(batch_size=10)
    tr.translate(make_segments(3))
    assert tr.stats.cost_usd is None


def test_prompt_gives_each_line_a_character_budget():
    import json

    from subpipe.models import Segment
    from subpipe.translate.prompt import char_budget, system_prompt, user_prompt

    short = Segment(id=1, start=0.0, end=1.0, text="Hi there, how are you doing today?")
    long = Segment(id=2, start=1.0, end=9.0, text="A long line")
    assert char_budget(short, 17.0, 84) == 17
    assert char_budget(long, 17.0, 84) == 84
    assert char_budget(Segment(id=3, start=0, end=0.1, text="x"), 17.0, 84) == 8
    on = user_prompt([short, long], [], [], max_cps=17.0, max_chars=84, char_budget_on=True)
    assert [i["max_chars"] for i in json.loads(on)["translate"]] == [17, 84]
    off = json.loads(user_prompt([short, long], [], []))["translate"]
    assert all("max_chars" not in i for i in off)
    assert "max_chars" in system_prompt("English", "Arabic", char_budget=True)
    assert "max_chars" not in system_prompt("English", "Arabic")
    assert "written in Modern Standard Arabic" in system_prompt("English", "Modern Standard Arabic")


def test_prompt_marks_lines_cut_by_the_clip_edge():
    import json

    from subpipe.models import Segment
    from subpipe.translate.prompt import system_prompt, user_prompt

    first = Segment(id=1, start=0, end=2, text="that learns from data instead.")
    first.starts_mid_sentence = True
    last = Segment(id=2, start=2, end=4, text="And the distance to")
    last.ends_mid_sentence = True
    items = json.loads(user_prompt([first, last], [], []))["translate"]
    assert items[0] == {"id": 1, "text": first.text, "starts_mid_sentence": True}
    assert items[1] == {"id": 2, "text": last.text, "ends_mid_sentence": True}
    assert "starts_mid_sentence" in system_prompt("English", "Arabic")
