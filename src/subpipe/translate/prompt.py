"""Prompt construction for context-aware batch translation."""

from __future__ import annotations

import json

from subpipe.glossary import GlossaryEntry
from subpipe.models import Segment

SYSTEM_TEMPLATE = """You are a professional audiovisual translator producing a first-draft \
subtitle translation from {source} into {target}. A human translator will review your draft.

Rules:
- Translate every line listed under "translate". Return exactly one output line per input \
line, with the same id, in the same order. Never merge, split, skip or reorder lines.
- Lines under "context_before" and "context_after" are for understanding only. Do not \
translate them and do not include them in the output.
- When a "glossary" is given, use each target term exactly as written whenever its source \
term appears. A target equal to the source means keep it unchanged.
- Keep names, pronouns, gender agreement and tone consistent with the context.
- Subtitles are read quickly: write natural, concise language, not a word-for-word \
rendering. {length_rule}
- Set "uncertain" to true when a line has an idiom, wordplay, slang, a cultural reference, \
an unclear technical term, or an ambiguous speaker or referent, and give a short reason in \
"note", written in {target} for the reviewer.
- A line with "starts_mid_sentence" continues a sentence that began before the clip, so \
its beginning is missing: translate the words that are there as a fragment, start it with \
"…", and do not invent the missing part. A line with "ends_mid_sentence" stops before its \
sentence ends: translate it as a fragment and end it with "…".
- Return only JSON matching the required schema."""


LENGTH_AIM = "Aim for no more than {max_chars} characters per line item where the meaning allows."
LENGTH_BUDGET = (
    'Each line under "translate" has "max_chars", the most characters a viewer can read in '
    "the time that line is on screen. Stay within it: shorten, drop filler and repeated words, "
    "and keep the meaning. Never exceed {max_chars} characters."
)


def system_prompt(
    source_lang: str, target_lang: str, max_chars: int = 84, *, char_budget: bool = False
) -> str:
    rule = (LENGTH_BUDGET if char_budget else LENGTH_AIM).format(max_chars=max_chars)
    return SYSTEM_TEMPLATE.format(source=source_lang, target=target_lang, length_rule=rule)


def char_budget(segment: Segment, max_cps: float, max_chars: int) -> int:
    """Characters a viewer can read while the line is on screen, capped at what fits
    on the screen. Never below 8, so very short lines still say something."""
    duration = max(segment.end - segment.start, 0.0)
    return max(8, min(max_chars, int(duration * max_cps)))


def user_prompt(
    batch: list[Segment],
    before: list[Segment],
    after: list[Segment],
    glossary: list[GlossaryEntry] | None = None,
    *,
    max_cps: float = 17.0,
    max_chars: int = 84,
    char_budget_on: bool = False,
) -> str:
    payload: dict = {}
    if glossary:
        payload["glossary"] = [
            {"source": e.source, "target": e.target, **({"note": e.note} if e.note else {})}
            for e in glossary
        ]
    payload["context_before"] = [{"id": s.id, "text": s.text} for s in before]
    items = []
    for s in batch:
        item: dict = {"id": s.id, "text": s.text}
        if char_budget_on:
            item["max_chars"] = char_budget(s, max_cps, max_chars)
        if s.starts_mid_sentence:
            item["starts_mid_sentence"] = True
        if s.ends_mid_sentence:
            item["ends_mid_sentence"] = True
        items.append(item)
    payload["translate"] = items
    payload["context_after"] = [{"id": s.id, "text": s.text} for s in after]
    return json.dumps(payload, ensure_ascii=False, indent=1)
