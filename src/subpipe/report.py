"""Translator review report: every subtitle with its flags, riskiest first."""

from __future__ import annotations

import csv
from datetime import timedelta
from pathlib import Path

from subpipe.arabic import RLM
from subpipe.models import Flag, Subtitle

RISK_WEIGHTS: dict[Flag, int] = {
    Flag.LOW_ASR_CONFIDENCE: 4,
    Flag.LLM_UNCERTAIN: 3,
    Flag.GLOSSARY_MISS: 3,
    Flag.ALIGNMENT_FALLBACK: 1,
    Flag.TIMING_ESTIMATED: 1,
    Flag.PARTIAL_SENTENCE: 1,
    Flag.READING_SPEED: 2,
    Flag.LINE_TOO_LONG: 2,
    Flag.TOO_MANY_LINES: 2,
    Flag.TOO_SHORT: 1,
    Flag.TOO_LONG: 1,
    Flag.GAP_TOO_SMALL: 1,
}


def risk(sub: Subtitle) -> int:
    return sum(RISK_WEIGHTS.get(f, 1) for f in set(sub.flags))


def ranked(subs: list[Subtitle]) -> list[Subtitle]:
    return sorted(subs, key=lambda s: (-risk(s), s.index))


def _ts(seconds: float) -> str:
    td = timedelta(seconds=round(seconds, 3))
    total = int(td.total_seconds())
    ms = int(round((seconds - int(seconds)) * 1000)) % 1000
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d},{ms:03d}"


def _plain(text: str) -> str:
    return text.replace(RLM, "").replace("\n", " / ")


def write_csv(subs: list[Subtitle], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so Excel opens Arabic text correctly
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["rank", "index", "start", "end", "risk", "flags", "source", "translation", "notes"]
        )
        for rank, s in enumerate(ranked(subs), start=1):
            w.writerow(
                [
                    rank,
                    s.index,
                    _ts(s.start),
                    _ts(s.end),
                    risk(s),
                    ";".join(sorted(set(s.flags))),
                    s.source_text,
                    _plain(s.text),
                    " | ".join(s.notes),
                ]
            )
    return path


def write_markdown(subs: list[Subtitle], path: Path, *, title: str = "Review report") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    flagged = [s for s in subs if s.flags]
    counts: dict[str, int] = {}
    for s in subs:
        for f in set(s.flags):
            counts[f] = counts.get(f, 0) + 1
    lines = [
        f"# {title}",
        "",
        f"{len(subs)} subtitles, {len(flagged)} with at least one flag. "
        "Riskiest lines first. This is a machine draft: every line needs human review.",
        "",
        "| Flag | Subtitles |",
        "|---|---|",
        *[f"| `{k}` | {v} |" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])],
        "",
        "| # | Time | Risk | Flags | Source | Translation | Notes |",
        "|---|---|---|---|---|---|---|",
    ]

    def cell(text: str) -> str:
        return text.replace("|", "\\|").replace("\n", " ")

    for s in ranked(subs):
        flags = ", ".join(sorted(set(s.flags))) or "-"
        notes = cell(" | ".join(s.notes))
        lines.append(
            f"| {s.index} | {_ts(s.start)} | {risk(s)} | {flags} "
            f"| {cell(s.source_text)} | {cell(_plain(s.text))} | {notes} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
