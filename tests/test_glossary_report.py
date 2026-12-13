import csv

from conftest import FakeTranslator, make_segments

from subpipe.glossary import Glossary, GlossaryEntry
from subpipe.models import Flag, Subtitle
from subpipe.report import ranked, risk, write_csv, write_markdown


def test_glossary_load_and_match(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("source,target,note\nlabel,الوسم,ML term\nThom,توم,\n", encoding="utf-8")
    g = Glossary.load(p)
    assert [e.source for e in g.matching(["The label is the price"])] == ["label"]
    assert g.matching(["labeled data"]) == []  # whole words only


def test_glossary_miss_detection():
    g = Glossary(entries=[GlossaryEntry(source="label", target="الوسم")])
    assert g.misses("the label", "يُسمّى التصنيف") != []
    assert g.misses("the label", "يُسمّى الوَسم") == []  # diacritics ignored
    assert g.misses("the price", "السعر") == []


def test_glossary_terms_sent_with_batch():
    import json

    g = Glossary(entries=[GlossaryEntry(source="line 3", target="س3")])
    tr = FakeTranslator(batch_size=10, glossary=g)
    tr.translate(make_segments(5))
    payload = json.loads(tr.calls[0])
    assert payload["glossary"] == [{"source": "line 3", "target": "س3"}]


def _sub(i, flags):
    return Subtitle(
        index=i,
        start=i,
        end=i + 1,
        lines=["نص"],
        source_text=f"src {i}",
        segment_id=i,
        flags=flags,
        notes=["n"] if flags else [],
    )


def test_report_ranks_riskiest_first(tmp_path):
    subs = [
        _sub(1, []),
        _sub(2, [Flag.READING_SPEED]),
        _sub(3, [Flag.LOW_ASR_CONFIDENCE, Flag.LLM_UNCERTAIN]),
    ]
    assert [s.index for s in ranked(subs)] == [3, 2, 1]
    assert risk(subs[2]) > risk(subs[1]) > risk(subs[0]) == 0
    csv_path = write_csv(subs, tmp_path / "r.csv")
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))
    assert rows[0]["index"] == "3" and rows[0]["translation"] == "نص"
    md = write_markdown(subs, tmp_path / "r.md").read_text(encoding="utf-8")
    assert "2 with at least one flag" in md
    assert md.index("src 3") < md.index("src 2")
