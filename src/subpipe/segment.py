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


# ---------------------------------------------------------------- phrase boundaries

# Words a new subtitle unit can start with when a sentence has to be divided:
# the clause they open reads on its own.
CLAUSE_OPENERS = {
    "and",
    "but",
    "or",
    "so",
    "because",
    "which",
    "who",
    "where",
    "when",
    "while",
    "until",
    "unless",
    "although",
    "though",
    "since",
    "whereas",
    "then",
}

LONG_PAUSE = 1.5  # seconds of silence that end a unit even inside a sentence
PAUSE = 0.7  # a shorter pause ends a unit only where the sentence cannot be kept whole

_WORD_CHARS = re.compile(r"[^\w$%]+")


def _bare(token: str) -> str:
    return _WORD_CHARS.sub("", token).lower()


def _ends_sentence(token: str) -> bool:
    return bool(SENTENCE_END.search(token))


def _parallel_size(tokens: list[str], k: int) -> int:
    """Words in each half when the punctuation after ``tokens[k]`` sits inside a short
    parallel expression that reads as one unit ("garbage in, garbage out", "no pain,
    no gain", "easy come, easy go", "out of sight, out of mind"); 0 otherwise.

    The test is structural, so it needs no idiom list: the halves are one to three
    words each, both start with the same word, and the second half closes the clause.
    """
    if not 0 <= k < len(tokens) - 1 or not CLAUSE_END.search(tokens[k]):
        return 0
    for n in (1, 2, 3):
        left = tokens[k - n + 1 : k + 1] if k - n + 1 >= 0 else []
        right = tokens[k + 1 : k + 1 + n]
        if len(left) < n or len(right) < n:
            continue
        if not _bare(left[0]) or _bare(left[0]) != _bare(right[0]):
            continue
        # the right half must close the clause, not run on as a list
        closes = SENTENCE_END.search(right[-1]) or CLAUSE_END.search(right[-1])
        if closes or k + 1 + n >= len(tokens):
            return n
    return 0


def protected_comma(tokens: list[str], k: int) -> bool:
    """True when the punctuation after ``tokens[k]`` is inside a parallel expression."""
    return _parallel_size(tokens, k) > 0


def inside_expression(tokens: list[str], i: int) -> bool:
    """True when a break before ``tokens[i]`` would divide a parallel expression."""
    for c in range(max(0, i - 3), min(len(tokens), i + 3)):
        n = _parallel_size(tokens, c)
        if n and c - n + 1 < i <= c + n:
            return True
    return False


def boundary_kind(tokens: list[str], k: int) -> int:
    """How good a place the end of ``tokens[k]`` is to end a unit or a line:
    2 = sentence end, 1 = clause end, 0 = neither (or inside a parallel expression)."""
    token = tokens[k]
    if SENTENCE_END.search(token):
        return 2
    if CLAUSE_END.search(token) and not protected_comma(tokens, k):
        return 1
    return 0


# ---------------------------------------------------------------- re-segmentation


def _punctuated(tokens: list[str]) -> bool:
    return any(SENTENCE_END.search(t) or CLAUSE_END.search(t) for t in tokens)


def _estimate_words(seg: Segment) -> list[Word]:
    """Word times for a segment that has none (for example a transcript read from an
    .srt file), shared out by character count. Only used to choose unit boundaries."""
    tokens = seg.text.split()
    if not tokens:
        return []
    total = sum(len(t) + 1 for t in tokens)
    span = max(seg.end - seg.start, 0.0)
    out, t = [], seg.start
    for tok in tokens:
        d = span * (len(tok) + 1) / total
        out.append(Word(text=tok, start=t, end=t + d))
        t += d
    out[-1] = out[-1].model_copy(update={"end": seg.end})
    return out


def resegment(segments: list[Segment], rules: SegmentationRules) -> list[Segment]:
    """Regroup source segments into subtitle-sized units that end at sentence or
    clause boundaries, so a translation never has to finish a sentence that started
    in the previous subtitle.

    Segments with word timings use them. Segments without (a transcript read from an
    .srt file) get word times shared out by character count; a unit whose start or
    end falls inside such a segment is marked ``timing_estimated``. A transcript with
    no punctuation and no word timings is returned unchanged.
    """
    words: list[tuple[Word, Segment, bool]] = []  # (word, source segment, estimated)
    passthrough: list[Segment] = []
    for seg in segments:
        if seg.words:
            words.extend((w, seg, False) for w in seg.words)
        elif seg.text.strip():
            words.extend((w, seg, True) for w in _estimate_words(seg))
        else:
            passthrough.append(seg)
    if not words:
        return segments

    tokens = [w.text.strip() for w, _, _ in words]
    if all(est for _, _, est in words) and not _punctuated(tokens):
        # An unpunctuated transcript without word timings (such as automatic
        # captions) gives nothing better to regroup by, so its own cues are kept.
        return segments
    groups: list[tuple[int, int]] = []  # [start, end) word index ranges
    g0 = 0

    def length(a: int, b: int) -> int:
        return len(" ".join(tokens[a:b]))

    i = 0
    while i < len(words):
        word = words[i][0]
        if i + 1 == len(words):
            break
        nxt = words[i + 1][0]
        start = words[g0][0].start
        duration = word.end - start
        size = length(g0, i + 1)
        pause = nxt.start - word.end
        kind = boundary_kind(tokens, i)
        long_enough = duration >= rules.min_duration
        whole = _rest_of_sentence_fits(words, tokens, g0, i, rules)

        clause_cut = kind == 1 and not whole
        clause_cut = clause_cut and (
            size >= rules.max_chars * 0.6 or duration >= rules.max_duration * 0.6
        )
        pause_cut = pause >= LONG_PAUSE or (
            pause >= PAUSE and not whole and not inside_expression(tokens, i + 1)
        )
        cut = (long_enough and (kind == 2 or pause_cut)) or clause_cut
        if cut:
            groups.append((g0, i + 1))
            g0 = i + 1
            i += 1
            continue
        next_size = size + 1 + len(tokens[i + 1])
        next_duration = nxt.end - start
        if next_size > rules.max_chars or next_duration > rules.max_duration:
            k = _best_cut(words, tokens, g0, i + 1, rules)
            groups.append((g0, k))
            g0 = k
        i += 1
    if g0 < len(words):
        groups.append((g0, len(words)))

    out: list[Segment] = []
    for a, b in groups:
        group = words[a:b]
        sources = {id(s): s for _, s, _ in group}.values()
        logprobs = [s.avg_logprob for s in sources if s.avg_logprob is not None]
        nospeech = [s.no_speech_prob for s in sources if s.no_speech_prob is not None]
        first_w, first_seg, first_est = group[0]
        last_w, last_seg, last_est = group[-1]
        starts_inside = first_est and (a > 0 and words[a - 1][1] is first_seg)
        ends_inside = last_est and (b < len(words) and words[b][1] is last_seg)
        out.append(
            Segment(
                id=0,
                start=first_w.start,
                end=last_w.end,
                text=" ".join(tokens[a:b]),
                avg_logprob=min(logprobs) if logprobs else None,
                no_speech_prob=max(nospeech) if nospeech else None,
                words=[w for w, _, est in group if not est],
                alignment_fallback=any(s.alignment_fallback for s in sources),
                timing_estimated=bool(starts_inside or ends_inside),
            )
        )
    merged = sorted(out + passthrough, key=lambda s: s.start)
    for n, seg in enumerate(merged, start=1):
        seg.id = n
    return merged


def _rest_of_sentence_fits(words, tokens, g0: int, i: int, rules: SegmentationRules) -> bool:
    """True when the words up to the next sentence end still fit in the unit that
    starts at ``g0``, so a clause such as "garbage in, garbage out." stays whole."""
    if _ends_sentence(tokens[i]):
        return True
    start = words[g0][0].start
    size = len(" ".join(tokens[g0 : i + 1]))
    for j in range(i + 1, len(words)):
        size += 1 + len(tokens[j])
        if size > rules.max_chars or words[j][0].end - start > rules.max_duration:
            return False
        if _ends_sentence(tokens[j]):
            return True
    return False


def _best_cut(words, tokens, g0: int, end: int, rules: SegmentationRules) -> int:
    """The unit starting at ``g0`` cannot take word ``end``: choose where it ends.

    Sentence ends beat clause ends, which beat a break before a conjunction; a line
    never ends on a weak word such as "the" or "of"; and a piece too short to read
    (under the minimum duration) is avoided when a nearly-as-good cut exists.
    Returns the index of the first word of the next unit.
    """
    best_k, best_score = end, float("-inf")
    span = end - g0
    for k in range(g0 + 1, end + 1):
        last = k - 1
        kind = boundary_kind(tokens, last)
        score = {2: 40.0, 1: 25.0, 0: 0.0}[kind]
        if kind == 0 and k < len(tokens) and _bare(tokens[k]) in CLAUSE_OPENERS:
            score += 10
        if kind == 0 and _bare(tokens[last]) in WEAK_ENDINGS:
            score -= 30
        if k < len(tokens) and inside_expression(tokens, k):
            score -= 30
        if words[last][0].end - words[g0][0].start < rules.min_duration:
            score -= 40
        if kind < 2 and _rest_is_one_unit(words, tokens, k, rules):
            score += 15  # what is left of the sentence fits in the next unit
        if k < len(words) and words[k][1] is not words[last][1]:
            score += 5  # a segment boundary from speech recognition or the .srt
        score += 10 * (k - g0) / span  # prefer fuller units among equals
        if score > best_score:
            best_k, best_score = k, score
    return best_k


def _rest_is_one_unit(words, tokens, k: int, rules: SegmentationRules) -> bool:
    """True when the words from ``k`` to the end of their sentence make one readable
    unit: within the size and duration limits and not shorter than the minimum."""
    if k >= len(words):
        return False
    start = words[k][0].start
    size = -1
    for j in range(k, len(words)):
        size += 1 + len(tokens[j])
        duration = words[j][0].end - start
        if size > rules.max_chars or duration > rules.max_duration:
            return False
        if _ends_sentence(tokens[j]):
            return duration >= rules.min_duration
    return False


def mark_clip_edges(segments: list[Segment]) -> list[Segment]:
    """Mark a first unit that starts mid-sentence and a last unit that stops before
    its sentence ends, which happens when a clip is cut out of a longer video.

    A first unit starts mid-sentence when its first letter is lower case (speech
    recognition capitalises sentence starts) or it opens with an ellipsis. A last
    unit is unfinished when it has no sentence-final punctuation.
    """
    speech = [s for s in segments if s.text.strip()]
    if not speech or not _punctuated([t for s in speech for t in s.text.split()]):
        return segments  # without punctuation there is no telling where sentences are
    first, last = speech[0], speech[-1]
    text = first.text.strip()
    letter = next((c for c in text if c.isalpha()), "")
    if text.startswith(("...", "…")) or (letter and letter.islower()):
        first.starts_mid_sentence = True
    if not _ends_sentence(last.text.strip().split()[-1]):
        last.ends_mid_sentence = True
    return segments


# ---------------------------------------------------------------- line breaking


def _break_score(words: list[str], i: int, rules: SegmentationRules) -> float:
    """Score a line break before ``words[i]``."""
    left, right = " ".join(words[:i]), " ".join(words[i:])
    ll, rl = visible_length(left), visible_length(right)
    if ll > rules.max_chars_per_line or rl > rules.max_chars_per_line:
        return float("-inf")
    score = 0.0
    last = words[i - 1]
    kind = boundary_kind(words, i - 1)
    if kind == 2:
        score += 30
    elif kind == 1:
        score += 20
    elif last.lower() in WEAK_ENDINGS:
        score -= 25
    if inside_expression(words, i):
        score -= 25  # inside "garbage in, garbage out"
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
        score = _break_score(words, i, rules)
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
        kind = boundary_kind(words, i - 1)
        if kind == 2:
            score += 40
        elif kind == 1:
            score += 25
        elif last.lower() in WEAK_ENDINGS:
            score -= 30
        if inside_expression(words, i):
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
        text = mark_partial(text, seg)
        duration = max(seg.end - seg.start, 0.0)
        chunks = split_text(text, rules, duration)
        total = sum(visible_length(c) for c in chunks) or 1
        t = seg.start
        for k, chunk in enumerate(chunks):
            share = visible_length(chunk) / total
            end = seg.end if k == len(chunks) - 1 else t + duration * share
            flags: list[Flag] = []
            if len(chunks) > 1 or seg.timing_estimated:
                flags.append(Flag.TIMING_ESTIMATED)
            if (seg.starts_mid_sentence and k == 0) or (
                seg.ends_mid_sentence and k == len(chunks) - 1
            ):
                flags.append(Flag.PARTIAL_SENTENCE)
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


ELLIPSIS = "…"


def mark_partial(text: str, seg: Segment) -> str:
    """Show that a translation is part of a sentence cut by the clip's edge: a
    leading ellipsis when the sentence began before the clip, a trailing one when
    the clip ends before it does. Added only if the translator left it out."""
    text = text.strip()
    if not text:
        return text
    if seg.starts_mid_sentence and not text.startswith((ELLIPSIS, "...")):
        text = ELLIPSIS + text
    if seg.ends_mid_sentence and not text.endswith((ELLIPSIS, "...")):
        text = re.sub(r"[،,؛;:]+$", "", text) + ELLIPSIS
    return text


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
