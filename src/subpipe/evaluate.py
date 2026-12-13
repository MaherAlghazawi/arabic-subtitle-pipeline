"""Evaluation against reference subtitles.

Every number this module produces comes from comparing files on disk: a
hypothesis (the pipeline's output) and a reference (human subtitles). Nothing
is estimated.

Metrics
- ASR word error rate: the pipeline's English transcript against the reference
  English subtitles, at document level, after lower-casing and removing
  punctuation.
- Arabic word error rate: the Arabic draft against the reference Arabic
  subtitles, at document level, after Arabic normalization (diacritics, alef
  forms, ya/alef maqsura, ta marbuta, punctuation). This is a crude translation
  metric: a correct paraphrase counts as errors. Read it next to chrF.
- BLEU and chrF (sacrebleu): computed over time-aligned pairs. Each hypothesis
  subtitle is assigned to the reference subtitle it overlaps most in time, so the
  two files do not need the same segmentation. Both sides are normalized first.
- Rule compliance: share of hypothesis subtitles that break none of the
  segmentation rules (lines, characters per line, reading speed, duration, gap).
- Real-time factor and cost per media minute: read from the run's run_log.json.
"""

from __future__ import annotations

import json
import re
import string
from dataclasses import dataclass
from pathlib import Path

from subpipe.arabic import normalize_arabic
from subpipe.models import Subtitle
from subpipe.segment import SegmentationRules, check_rules
from subpipe.srt_io import read_srt

_TAGS = re.compile(r"<[^>]+>|\{\\[^}]*\}")
_EN_PUNCT = re.compile(f"[{re.escape(string.punctuation)}‘’“”–—…]")


@dataclass
class Cue:
    start: float
    end: float
    text: str

    @property
    def mid(self) -> float:
        return (self.start + self.end) / 2


def load_cues(path: Path, offset: float = 0.0, until: float | None = None) -> list[Cue]:
    """Read an .srt file into cues with tags removed and lines joined.

    ``offset`` shifts every cue back by that many seconds (for a reference that
    covers the whole film while the hypothesis covers a clip starting at
    ``offset``). Cues that end before the clip or start after ``until`` (in clip
    time) are dropped.
    """
    cues = []
    for item in read_srt(path):
        start = item.start.total_seconds() - offset
        end = item.end.total_seconds() - offset
        if end <= 0 or (until is not None and start >= until):
            continue
        text = " ".join(_TAGS.sub("", item.content).split())
        if text:
            cues.append(Cue(max(start, 0.0), end, text))
    return cues


def normalize_english(text: str) -> str:
    text = _EN_PUNCT.sub(" ", text.lower())
    return " ".join(text.split())


def document_text(cues: list[Cue]) -> str:
    return " ".join(c.text for c in cues)


def time_aligned_pairs(hyp: list[Cue], ref: list[Cue]) -> list[tuple[str, str]]:
    """Pair texts by time overlap so differently segmented files can be compared.

    Each hypothesis cue goes to the reference cue it overlaps most; without any
    overlap it goes to the reference cue with the nearest midpoint. Reference
    cues that receive nothing are paired with an empty hypothesis, so missing
    speech is penalized.
    """
    if not ref:
        return []
    buckets: list[list[str]] = [[] for _ in ref]
    for h in hyp:
        overlaps = [min(h.end, r.end) - max(h.start, r.start) for r in ref]
        best = max(range(len(ref)), key=lambda i: overlaps[i])
        if overlaps[best] <= 0:
            best = min(range(len(ref)), key=lambda i: abs(ref[i].mid - h.mid))
        buckets[best].append(h.text)
    return [(" ".join(b), r.text) for b, r in zip(buckets, ref, strict=True)]


def word_error_rate(hyp: str, ref: str) -> float:
    import jiwer

    if not ref.strip():
        raise ValueError("Reference text is empty: check the reference file and --offset.")
    return float(jiwer.wer(ref, hyp))


def translation_scores(pairs: list[tuple[str, str]]) -> dict:
    import sacrebleu

    hyps = [normalize_arabic(h) for h, _ in pairs]
    refs = [normalize_arabic(r) for _, r in pairs]
    bleu = sacrebleu.metrics.BLEU()
    chrf = sacrebleu.metrics.CHRF()
    b = bleu.corpus_score(hyps, [refs])
    c = chrf.corpus_score(hyps, [refs])
    return {
        "bleu": round(b.score, 2),
        "chrf": round(c.score, 2),
        "bleu_signature": str(bleu.get_signature()),
        "chrf_signature": str(chrf.get_signature()),
        "aligned_pairs": len(pairs),
    }


def rule_compliance(path: Path, rules: SegmentationRules) -> dict:
    items = read_srt(path)
    subs = [
        Subtitle(
            index=i,
            start=s.start.total_seconds(),
            end=s.end.total_seconds(),
            lines=s.content.split("\n"),
            source_text="",
            segment_id=i,
        )
        for i, s in enumerate(items, start=1)
    ]
    broken: dict[str, int] = {}
    failing = 0
    for i, sub in enumerate(subs):
        flags = check_rules(sub, subs[i + 1] if i + 1 < len(subs) else None, rules)
        if flags:
            failing += 1
        for f in flags:
            broken[str(f)] = broken.get(str(f), 0) + 1
    total = len(subs)
    return {
        "subtitles": total,
        "rule_compliance_pct": round(100 * (total - failing) / total, 1) if total else None,
        "rule_violations": broken,
    }


def run_figures(run_log_path: Path) -> dict:
    log = json.loads(run_log_path.read_text(encoding="utf-8"))
    duration = log.get("media_duration_s")
    cost = log.get("cost_usd")
    per_min = round(cost / (duration / 60), 4) if cost is not None and duration else None
    return {
        "provider": log.get("provider"),
        "model": log.get("model"),
        "whisper_model": log.get("whisper_model"),
        "alignment": log.get("alignment"),
        "media_duration_s": duration,
        "real_time_factor": log.get("real_time_factor"),
        "cost_usd": cost,
        "cost_per_media_minute_usd": per_min,
    }


def evaluate(
    hyp_ar: Path,
    ref_ar: Path | None = None,
    hyp_src: Path | None = None,
    ref_src: Path | None = None,
    run_log: Path | None = None,
    offset: float = 0.0,
    until: float | None = None,
    rules: SegmentationRules | None = None,
    label: str | None = None,
) -> dict:
    """Compute every metric the inputs allow. Missing inputs give missing metrics,
    never guessed ones."""
    result: dict = {"label": label or hyp_ar.parent.name, "hypothesis": str(hyp_ar)}
    if run_log is not None:
        result.update(run_figures(run_log))
    if until is None and result.get("media_duration_s"):
        until = float(result["media_duration_s"])
    result["clip_offset_s"] = offset
    result["clip_until_s"] = until

    if hyp_src is not None and ref_src is not None:
        h = normalize_english(document_text(load_cues(hyp_src)))
        r = normalize_english(document_text(load_cues(ref_src, offset, until)))
        result["asr_wer"] = round(word_error_rate(h, r), 4)
        result["asr_ref_words"] = len(r.split())

    if ref_ar is not None:
        hyp = load_cues(hyp_ar)
        ref = load_cues(ref_ar, offset, until)
        h = normalize_arabic(document_text(hyp))
        r = normalize_arabic(document_text(ref))
        result["arabic_wer"] = round(word_error_rate(h, r), 4)
        result["arabic_ref_words"] = len(r.split())
        result.update(translation_scores(time_aligned_pairs(hyp, ref)))

    if rules is None and run_log is not None:
        logged = json.loads(run_log.read_text(encoding="utf-8")).get("rules")
        rules = SegmentationRules(**logged) if logged else None
    result.update(rule_compliance(hyp_ar, rules or SegmentationRules()))
    return result


COLUMNS = [
    ("label", "Run"),
    ("model", "Translation model"),
    ("alignment", "Alignment"),
    ("media_duration_s", "Media (s)"),
    ("asr_wer", "ASR WER"),
    ("arabic_wer", "Arabic WER"),
    ("bleu", "BLEU"),
    ("chrf", "chrF"),
    ("rule_compliance_pct", "Rule compliance %"),
    ("real_time_factor", "Real-time factor"),
    ("cost_per_media_minute_usd", "Cost / media min (USD)"),
]


def _cell(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def markdown_table(results: list[dict]) -> str:
    head = "| " + " | ".join(t for _, t in COLUMNS) + " |"
    sep = "|" + "|".join("---" for _ in COLUMNS) + "|"
    rows = ["| " + " | ".join(_cell(r.get(k)) for k, _ in COLUMNS) + " |" for r in results]
    return "\n".join([head, sep, *rows])
