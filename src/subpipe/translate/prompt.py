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
rendering. Aim for no more than {max_chars} characters per line item where the meaning allows.
- Set "uncertain" to true when a line has an idiom, wordplay, slang, a cultural reference, \
an unclear technical term, or an ambiguous speaker or referent, and give a short reason in \
"note" (in English).
- Return only JSON matching the required schema."""


def system_prompt(source_lang: str, target_lang: str, max_chars: int = 84) -> str:
    return SYSTEM_TEMPLATE.format(source=source_lang, target=target_lang, max_chars=max_chars)


def user_prompt(
    batch: list[Segment],
    before: list[Segment],
    after: list[Segment],
    glossary: list[GlossaryEntry] | None = None,
) -> str:
    payload: dict = {}
    if glossary:
        payload["glossary"] = [
            {"source": e.source, "target": e.target, **({"note": e.note} if e.note else {})}
            for e in glossary
        ]
    payload["context_before"] = [{"id": s.id, "text": s.text} for s in before]
    payload["translate"] = [{"id": s.id, "text": s.text} for s in batch]
    payload["context_after"] = [{"id": s.id, "text": s.text} for s in after]
    return json.dumps(payload, ensure_ascii=False, indent=1)
