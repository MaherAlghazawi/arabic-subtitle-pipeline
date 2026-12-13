"""Glossary of names and terms that must be kept or translated a fixed way.

File format: UTF-8 CSV with a header row ``source,target,note``. A target equal
to the source (for example a brand name) means "keep as is".
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from pydantic import BaseModel

from subpipe.arabic import normalize_arabic


class GlossaryEntry(BaseModel):
    source: str
    target: str
    note: str | None = None

    def pattern(self) -> re.Pattern[str]:
        return re.compile(rf"(?<!\w){re.escape(self.source)}(?!\w)", re.IGNORECASE)


class Glossary(BaseModel):
    entries: list[GlossaryEntry] = []

    @classmethod
    def load(cls, path: Path) -> Glossary:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        missing = {"source", "target"} - set(rows[0].keys() if rows else [])
        if missing:
            raise ValueError(f"Glossary {path} needs columns source,target[,note]")
        return cls(
            entries=[
                GlossaryEntry(
                    source=r["source"].strip(),
                    target=r["target"].strip(),
                    note=(r.get("note") or "").strip() or None,
                )
                for r in rows
                if r.get("source", "").strip()
            ]
        )

    def matching(self, texts: list[str]) -> list[GlossaryEntry]:
        """Entries whose source term occurs in any of ``texts``."""
        return [e for e in self.entries if any(e.pattern().search(t) for t in texts)]

    def misses(self, source: str, translation: str) -> list[GlossaryEntry]:
        """Entries required by ``source`` whose target is missing in ``translation``."""
        norm_translation = normalize_arabic(translation).lower()
        out = []
        for e in self.entries:
            if e.pattern().search(source):
                target = normalize_arabic(e.target).lower() or e.target.lower()
                if target not in norm_translation and e.target.lower() not in translation.lower():
                    out.append(e)
        return out
