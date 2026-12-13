"""Prompt construction for context-aware batch translation."""

from __future__ import annotations

import json

from subpipe.models import Segment

SYSTEM_TEMPLATE = """You are a professional audiovisual translator producing a first-draft \
subtitle translation from {source} into {target}. A human translator will review your draft.

Rules:
- Translate every line listed under "translate". Return exactly one output line per input \
line, with the same id, in the same order. Never merge, split, skip or reorder lines.
- Lines under "context_before" and "context_after" are for understanding only. Do not \
translate them and do not include them in the output.
- Keep names, pronouns, gender agreement and tone consistent with the context.
- Write natural, concise subtitle language, not a word-for-word rendering.
- Set "uncertain" to true when a line has an idiom, wordplay, slang, a cultural reference, \
or an ambiguous speaker or referent, and give a short reason in "note" (in English).
- Return only JSON matching the required schema."""


def system_prompt(source_lang: str, target_lang: str) -> str:
    return SYSTEM_TEMPLATE.format(source=source_lang, target=target_lang)


def user_prompt(batch: list[Segment], before: list[Segment], after: list[Segment]) -> str:
    payload = {
        "context_before": [{"id": s.id, "text": s.text} for s in before],
        "translate": [{"id": s.id, "text": s.text} for s in batch],
        "context_after": [{"id": s.id, "text": s.text} for s in after],
    }
    return json.dumps(payload, ensure_ascii=False, indent=1)
