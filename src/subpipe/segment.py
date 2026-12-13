"""Subtitle segmentation rules: source re-segmentation, line breaking, splitting
and timing. All limits are configurable; defaults are common professional values,
not a single official standard."""

from __future__ import annotations

import math
import re

from pydantic import BaseModel

from subpipe.arabic import add_rlm, arabic_punctuation, visible_length
from subpipe.models import Flag, Segment, Subtitle, TranslatedSegment, Word

TIME_RESOLUTION = 0.001  # .srt timestamps have millisecond precision


class SegmentationRules(BaseModel):
    max_lines: int = 2
    max_chars_per_line: int = 42
    max_cps: float = 17.0
    min_duration: float = 1.0
    max_duration: float = 7.0
    min_gap: float = 0.083  # two frames at 24 fps
    insert_rlm: bool = True

    @property
    def max_chars(self) -> int:
        return self.max_lines * self.max_chars_per_line


SENTENCE_END = re.compile(r"[.!?؟…]['\")\]]*$")
CLAUSE_END = re.compile(r"[,;:،؛—–-]['\")\]]*$")

# Words a line should not end with: the phrase continues on the next line.
WEAK_ENDINGS = {
    # English
    "a",
    "an",
    "the",
    "of",
    "to",
    "in",
    "on",
    "at",
    "for",
    "with",
    "and",
    "or",
    "but",
    "from",
    "by",
    "as",
    "that",
    "this",
    "my",
    "your",
    "his",
    "her",
    "our",
    "their",
    "its",
    "is",
    "are",
    "was",
    "were",
    "be",
    "not",
    "if",
    "so",
    "than",
    "into",
    "over",
    "about",
    "after",
    "before",
    "under",
    "through",
    "like",
    "very",
    # Arabic
    "في",
    "من",
    "إلى",
    "الى",
    "على",
    "عن",
    "مع",
    "و",
    "أو",
    "ثم",
    "أن",
    "إن",
    "لا",
    "لم",
    "لن",
    "قد",
    "هذا",
    "هذه",
    "ذلك",
    "تلك",
    "التي",
    "الذي",
    "الذين",
    "كل",
    "بين",
    "حتى",
    "لكن",
    "بل",
    "عند",
    "منذ",
    "إذا",
    "لأن",
    "كي",
    "ما",
    "هو",
    "هي",
}


# ---------------------------------------------------------------- re-segmentation


def resegment(segments: list[Segment], rules: SegmentationRules) -> list[Segment]:
    """Regroup word-timed ASR output into subtitle-sized source units that end at
    sentence or clause boundaries, so a translation never has to finish a
    sentence that started in the previous subtitle.

    Segments without word timings are passed through unchanged.
    """
    words: list[tuple[Word, Segment]] = []
    passthrough: list[Segment] = []
    for seg in segments:
        if seg.words:
            words.extend((w, seg) for w in seg.words)
        else:
            passthrough.append(seg)
    if not words:
        return segments

    groups: list[list[tuple[Word, Segment]]] = []
    current: list[tuple[Word, Segment]] = []

    def text_of(items: list[tuple[Word, Segment]]) -> str:
        return " ".join(w.text.strip() for w, _ in items)

    for i, item in enumerate(words):
        current.append(item)
        word, _ = item
        nxt = words[i + 1][0] if i + 1 < len(words) else None
        duration = word.end - current[0][0].start
        length = len(text_of(current))
        pause = (nxt.start - word.end) if nxt else 0.0
        token = word.text.strip()

        if nxt is None:
            break
        long_enough = duration >= rules.min_duration
        natural_end = (SENTENCE_END.search(token) or pause >= 0.7) and long_enough
        clause_end = (
            CLAUSE_END.search(token)
            and (length >= rules.max_chars * 0.6 or duration >= rules.max_duration * 0.6)
            and not _rest_of_sentence_fits(words, i, current, rules)
        )
        if natural_end or clause_end:
            cut = True
        else:
            next_len = length + 1 + len(nxt.text.strip())
            next_duration = nxt.end - current[0][0].start
            cut = next_len > rules.max_chars or next_duration > rules.max_duration
            if cut:
                current = _backtrack_to_clause(current, groups)
                continue
        if cut:
            groups.append(current)
            current = []
    if current:
        groups.append(current)

    out: list[Segment] = []
    for group in groups:
        sources = {id(s): s for _, s in group}.values()
        logprobs = [s.avg_logprob for s in sources if s.avg_logprob is not None]
        nospeech = [s.no_speech_prob for s in sources if s.no_speech_prob is not None]
        out.append(
            Segment(
                id=0,
                start=group[0][0].start,
                end=group[-1][0].end,
                text=text_of(group),
                avg_logprob=min(logprobs) if logprobs else None,
                no_speech_prob=max(nospeech) if nospeech else None,
                words=[w for w, _ in group],
                alignment_fallback=any(s.alignment_fallback for s in sources),
            )
        )
    merged = sorted(out + passthrough, key=lambda s: s.start)
    for i, seg in enumerate(merged, start=1):
        seg.id = i
    return merged


def _rest_of_sentence_fits(words, i, current, rules: SegmentationRules) -> bool:
    """True when the words up to the next sentence end still fit in this unit, so a
    short clause such as "garbage in, garbage out." is not split at its comma."""
    start = current[0][0].start
    length = len(" ".join(w.text.strip() for w, _ in current))
    for word, _ in words[i + 1 :]:
        length += 1 + len(word.text.strip())
        if length > rules.max_chars or word.end - start > rules.max_duration:
            return False
        if SENTENCE_END.search(word.text.strip()):
            return True
    return False


def _backtrack_to_clause(current, groups):
    """Close the group at the last clause boundary or weak-word-safe point; return
    the words that start the next group."""
    for k in range(len(current) - 1, 0, -1):
        token = current[k - 1][0].text.strip()
        if CLAUSE_END.search(token) or SENTENCE_END.search(token):
            groups.append(current[:k])
            return current[k:]
    for k in range(len(current) - 1, 0, -1):
        token = current[k - 1][0].text.strip().lower()
        if token not in WEAK_ENDINGS:
            groups.append(current[:k])
            return current[k:]
    groups.append(current)
    return []


# ---------------------------------------------------------------- line breaking


def _break_score(left: str, right: str, rules: SegmentationRules) -> float:
    ll, rl = visible_length(left), visible_length(right)
    if ll > rules.max_chars_per_line or rl > rules.max_chars_per_line:
        return float("-inf")
    score = 0.0
    last = left.split()[-1]
    if SENTENCE_END.search(last):
        score += 30
    elif CLAUSE_END.search(last):
        score += 20
    elif last.lower() in WEAK_ENDINGS:
        score -= 25
    first = right.split()[0]
    if first.lower() in WEAK_ENDINGS or _starts_with_particle(first):
        score += 8  # break before a preposition or conjunction, not inside a phrase
    score -= abs(ll - rl) * 0.5  # prefer balanced lines
    if rl >= ll:
        score += 2  # slight preference for a bottom-heavy pyramid
    return score


_PARTICLE_PREFIX = re.compile(r"^[وفبلك]\w{3,}$")


def _starts_with_particle(word: str) -> bool:
    """Arabic word carrying an attached preposition/conjunction (بـ، لـ، وـ، فـ، كـ):
    a natural place to start a new line."""
    return bool(_PARTICLE_PREFIX.match(word))


def break_lines(text: str, rules: SegmentationRules) -> list[str]:
    """Split ``text`` into at most two lines at the most natural break point.

    Returns a single line if it fits; otherwise the best two-line split. If no
    split fits, returns the least-bad split (callers flag the violation).
    """
    text = " ".join(text.split())
    if visible_length(text) <= rules.max_chars_per_line or rules.max_lines < 2:
        return [text]
    words = text.split(" ")
    best: tuple[float, list[str]] | None = None
    fallback: tuple[int, list[str]] | None = None
    for i in range(1, len(words)):
        left, right = " ".join(words[:i]), " ".join(words[i:])
        score = _break_score(left, right, rules)
        if score != float("-inf") and (best is None or score > best[0]):
            best = (score, [left, right])
        worst = max(visible_length(left), visible_length(right))
        if fallback is None or worst < fallback[0]:
            fallback = (worst, [left, right])
    if best is not None:
        return best[1]
    assert fallback is not None
    return fallback[1]


def fits(text: str, rules: SegmentationRules) -> bool:
    lines = break_lines(text, rules)
    return len(lines) <= rules.max_lines and all(
        visible_length(line) <= rules.max_chars_per_line for line in lines
    )


def split_text(text: str, rules: SegmentationRules, duration: float) -> list[str]:
    """Split a translation that is too long for one subtitle (by size or
    duration) into consecutive chunks, preferring sentence then clause boundaries."""
    text = " ".join(text.split())
    if not text:
        return [text]
    # Split only for size or duration. Splitting cannot fix reading speed (the same
    # characters share the same time), so speed violations are flagged instead.
    if fits(text, rules) and duration <= rules.max_duration:
        return [text]
    words = text.split(" ")
    if len(words) < 2:
        return [text]
    best_i, best_score = None, float("-inf")
    total = visible_length(text)
    for i in range(1, len(words)):
        left = " ".join(words[:i])
        last = words[i - 1]
        score = -abs(visible_length(left) - total / 2) * 0.3
        if SENTENCE_END.search(last):
            score += 40
        elif CLAUSE_END.search(last):
            score += 25
        elif last.lower() in WEAK_ENDINGS:
            score -= 30
        if score > best_score:
            best_i, best_score = i, score
    left, right = " ".join(words[:best_i]), " ".join(words[best_i:])
    share = visible_length(left) / total
    return split_text(left, rules, duration * share) + split_text(
        right, rules, duration * (1 - share)
    )


# ---------------------------------------------------------------- subtitles


def build_subtitles(
    items: list[TranslatedSegment], rules: SegmentationRules, *, arabic_target: bool = True
) -> list[Subtitle]:
    subs: list[Subtitle] = []
    for item in items:
        seg = item.segment
        text = arabic_punctuation(item.translation) if arabic_target else item.translation
        duration = max(seg.end - seg.start, 0.0)
        chunks = split_text(text, rules, duration)
        total = sum(visible_length(c) for c in chunks) or 1
        t = seg.start
        for k, chunk in enumerate(chunks):
            share = visible_length(chunk) / total
            end = seg.end if k == len(chunks) - 1 else t + duration * share
            flags: list[Flag] = []
            if len(chunks) > 1:
                flags.append(Flag.TIMING_ESTIMATED)
            subs.append(
                Subtitle(
                    index=0,
                    start=t,
                    end=end,
                    lines=break_lines(chunk, rules),
                    source_text=seg.text,
                    segment_id=seg.id,
                    flags=flags,
                )
            )
            t = end
    _fix_timing(subs, rules)
    for i, sub in enumerate(subs, start=1):
        sub.index = i
        sub.flags.extend(check_rules(sub, subs[i] if i < len(subs) else None, rules))
        if rules.insert_rlm and arabic_target:
            sub.lines = [add_rlm(line) for line in sub.lines]
    return subs


def _fix_timing(subs: list[Subtitle], rules: SegmentationRules) -> None:
    """Extend short subtitles toward the minimum duration and the reading speed
    they need, without overlapping the next one, then enforce the minimum gap."""
    # .srt stores whole milliseconds: work in them so the written file obeys
    # the same rules that were checked here.
    for sub in subs:
        sub.start = _ms(sub.start)
        sub.end = _ms(sub.end)
    for i, sub in enumerate(subs):
        limit = subs[i + 1].start - rules.min_gap if i + 1 < len(subs) else float("inf")
        chars = sum(visible_length(line) for line in sub.lines)
        wanted = max(rules.min_duration, chars / rules.max_cps)
        wanted = min(wanted, rules.max_duration)
        if sub.duration < wanted:
            sub.end = _ms(max(sub.end, min(_ms_ceil(sub.start + wanted), _ms(limit))))
        if i + 1 < len(subs):
            nxt = subs[i + 1]
            if nxt.start - sub.end < rules.min_gap - 1e-9:
                sub.end = _ms(max(sub.start + 0.01, nxt.start - rules.min_gap))


def _ms(t: float) -> float:
    return t if t == float("inf") else round(t, 3)


def _ms_ceil(t: float) -> float:
    return math.ceil(round(t * 1000, 6)) / 1000


def check_rules(sub: Subtitle, nxt: Subtitle | None, rules: SegmentationRules) -> list[Flag]:
    flags: list[Flag] = []
    if len(sub.lines) > rules.max_lines:
        flags.append(Flag.TOO_MANY_LINES)
    if any(visible_length(line) > rules.max_chars_per_line for line in sub.lines):
        flags.append(Flag.LINE_TOO_LONG)
    chars = sum(visible_length(line) for line in sub.lines)
    # one millisecond of slack: .srt times cannot be more precise than that
    if sub.duration > 0 and chars / (sub.duration + TIME_RESOLUTION) > rules.max_cps + 1e-9:
        flags.append(Flag.READING_SPEED)
    if sub.duration < rules.min_duration - TIME_RESOLUTION / 2:
        flags.append(Flag.TOO_SHORT)
    if sub.duration > rules.max_duration + 1e-9:
        flags.append(Flag.TOO_LONG)
    if nxt is not None and nxt.start - sub.end < rules.min_gap - TIME_RESOLUTION / 2:
        flags.append(Flag.GAP_TOO_SMALL)
    return flags
