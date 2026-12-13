"""Read and write .srt files."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import srt

from subpipe.models import Segment, Subtitle


def _compose(items: list[srt.Subtitle]) -> str:
    # reindex=False keeps our numbering; utf-8 without BOM suits most players
    return srt.compose(items, reindex=False)


def write_subtitles(subs: list[Subtitle], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    items = [
        srt.Subtitle(
            index=s.index,
            start=timedelta(seconds=s.start),
            end=timedelta(seconds=s.end),
            content=s.text,
        )
        for s in subs
    ]
    path.write_text(_compose(items), encoding="utf-8")
    return path


def write_source_srt(segments: list[Segment], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    items = [
        srt.Subtitle(
            index=i,
            start=timedelta(seconds=s.start),
            end=timedelta(seconds=s.end),
            content=s.text,
        )
        for i, s in enumerate(segments, start=1)
    ]
    path.write_text(_compose(items), encoding="utf-8")
    return path


def read_srt(path: Path) -> list[srt.Subtitle]:
    return list(srt.parse(path.read_text(encoding="utf-8-sig")))
