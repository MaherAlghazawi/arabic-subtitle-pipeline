import json
from datetime import timedelta

import pytest
import srt
from typer.testing import CliRunner

from subpipe.arabic import RLM
from subpipe.cli import app
from subpipe.evaluate import (
    Cue,
    evaluate,
    load_cues,
    markdown_table,
    normalize_english,
    time_aligned_pairs,
)
from subpipe.segment import SegmentationRules


def write_srt(path, cues):
    items = [
        srt.Subtitle(i, timedelta(seconds=s), timedelta(seconds=e), text)
        for i, (s, e, text) in enumerate(cues, start=1)
    ]
    path.write_text(srt.compose(items), encoding="utf-8")
    return path


AR_REF = [
    (0.0, 2.0, "مرحباً بكم في الدرس."),
    (2.5, 5.0, "اليوم نتعلم عن البيانات."),
]


def test_identical_files_score_perfectly(tmp_path):
    ref = write_srt(tmp_path / "ref.srt", AR_REF)
    hyp = write_srt(tmp_path / "hyp.srt", [(s, e, RLM + t) for s, e, t in AR_REF])
    r = evaluate(hyp, ref_ar=ref)
    assert r["arabic_wer"] == 0
    assert r["bleu"] == 100
    assert r["chrf"] == 100
    assert r["rule_compliance_pct"] == 100.0


def test_arabic_normalization_ignores_diacritics_and_letter_forms(tmp_path):
    ref = write_srt(tmp_path / "ref.srt", [(0, 2, "إلى المدرسة")])
    hyp = write_srt(tmp_path / "hyp.srt", [(0, 2, "الى المدرسه")])
    assert evaluate(hyp, ref_ar=ref)["arabic_wer"] == 0


def test_time_alignment_handles_different_segmentation():
    ref = [Cue(0, 4, "a b c d")]
    hyp = [Cue(0, 2, "a b"), Cue(2, 4, "c d"), Cue(10, 11, "late")]
    pairs = time_aligned_pairs(hyp, [*ref, Cue(9, 12, "x")])
    assert pairs == [("a b c d", "a b c d"), ("late", "x")]


def test_reference_cue_without_hypothesis_is_paired_with_empty_text():
    pairs = time_aligned_pairs([Cue(0, 1, "a")], [Cue(0, 1, "a"), Cue(5, 6, "b")])
    assert pairs[1] == ("", "b")


def test_offset_cuts_the_clip_out_of_a_full_film_reference(tmp_path):
    ref = write_srt(
        tmp_path / "ref.srt",
        [(10, 12, "before"), (59, 61, "edge"), (65, 67, "inside"), (125, 127, "after")],
    )
    cues = load_cues(ref, offset=60, until=60)
    assert [c.text for c in cues] == ["edge", "inside"]
    assert cues[0].start == 0.0 and cues[1].start == 5.0


def test_tags_are_removed_from_reference_text(tmp_path):
    ref = write_srt(tmp_path / "ref.srt", [(0, 2, "<i>Hello</i>\n{\\an8}there")])
    assert load_cues(ref)[0].text == "Hello there"


def test_english_normalization():
    assert normalize_english("Hello, World! It's “fine”…") == "hello world it s fine"


def test_asr_wer_counts_word_errors(tmp_path):
    ref = write_srt(tmp_path / "ref.en.srt", [(0, 2, "the quick brown fox")])
    src = write_srt(tmp_path / "source.en.srt", [(0, 2, "The quick brown box.")])
    hyp = write_srt(tmp_path / "hyp.srt", [(0, 2, "س")])
    r = evaluate(hyp, hyp_src=src, ref_src=ref)
    assert r["asr_wer"] == 0.25
    assert "bleu" not in r  # no Arabic reference given: no translation metric


def test_rule_compliance_uses_rules_from_run_log(tmp_path):
    # 20 characters in 1 second: breaks 17 cps, passes 25 cps
    hyp = write_srt(tmp_path / "hyp.srt", [(0, 1, "أ" * 20), (2, 4, "بخير")])
    log = tmp_path / "run_log.json"
    log.write_text(json.dumps({"rules": SegmentationRules(max_cps=25).model_dump()}))
    assert evaluate(hyp)["rule_compliance_pct"] == 50.0
    assert evaluate(hyp)["rule_violations"] == {"reading_speed": 1}
    assert evaluate(hyp, run_log=log)["rule_compliance_pct"] == 100.0


def test_cost_per_minute_and_rtf_come_from_run_log(tmp_path):
    hyp = write_srt(tmp_path / "hyp.srt", AR_REF)
    log = tmp_path / "run_log.json"
    log.write_text(
        json.dumps(
            {
                "provider": "anthropic",
                "model": "m",
                "media_duration_s": 120.0,
                "real_time_factor": 0.6,
                "cost_usd": 0.05,
            }
        )
    )
    r = evaluate(hyp, run_log=log)
    assert r["cost_per_media_minute_usd"] == 0.025
    assert r["real_time_factor"] == 0.6
    assert r["clip_until_s"] == 120.0


def test_empty_reference_window_is_an_error(tmp_path):
    ref = write_srt(tmp_path / "ref.srt", AR_REF)
    hyp = write_srt(tmp_path / "hyp.srt", AR_REF)
    with pytest.raises(ValueError, match="offset"):
        evaluate(hyp, ref_ar=ref, offset=500)


def test_markdown_table_marks_missing_values():
    table = markdown_table([{"label": "run1", "bleu": 12.5}])
    assert table.splitlines()[2].startswith("| run1 | n/a |")
    assert "| 12.5 |" in table


def test_cli_evaluate_and_results_table(tmp_path):
    run_dir = tmp_path / "out"
    run_dir.mkdir()
    hyp = write_srt(run_dir / "output.ar.srt", AR_REF)
    write_srt(run_dir / "source.en.srt", [(0, 2, "hello")])
    ref_en = write_srt(tmp_path / "ref.en.srt", [(0, 2, "hello")])
    ref_ar = write_srt(tmp_path / "ref.ar.srt", AR_REF)
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["evaluate", str(hyp), "--ref", str(ref_ar), "--ref-source", str(ref_en)],
    )
    assert res.exit_code == 0, res.output
    saved = json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))
    assert saved["asr_wer"] == 0 and saved["bleu"] == 100
    res = runner.invoke(app, ["results-table", str(run_dir / "eval.json")])
    assert res.exit_code == 0
    assert res.output.startswith("| Run |")


def test_rule_flags_survive_the_round_trip_through_srt(tmp_path):
    """The evaluator re-checks rules on the written file. Timing must be whole
    milliseconds so that it agrees with what the pipeline flagged."""
    from subpipe.models import RULE_FLAGS, Segment, TranslatedSegment
    from subpipe.segment import build_subtitles
    from subpipe.srt_io import write_subtitles

    texts = [
        "تمثّل مقدار الأحمر والأخضر والأزرق فيه.",
        "والنصوص؟ سنصل إليها لاحقًا.",
        "ثم احسب متوسطها جميعًا.",
    ]
    items = [
        TranslatedSegment(
            segment=Segment(
                id=i, start=0.3217 + 2.0001 * i, end=0.3217 + 2.0001 * i + 1.1, text="x"
            ),
            translation=t,
        )
        for i, t in enumerate(texts)
    ]
    rules = SegmentationRules()
    subs = build_subtitles(items, rules)
    flagged = sum(1 for s in subs if any(f in RULE_FLAGS for f in s.flags))
    path = write_subtitles(subs, tmp_path / "out.ar.srt")
    from subpipe.evaluate import rule_compliance

    result = rule_compliance(path, rules)
    assert result["subtitles"] - round(result["rule_compliance_pct"] * len(subs) / 100) == flagged
    assert all(round(s.end, 3) == s.end and round(s.start, 3) == s.start for s in subs)
