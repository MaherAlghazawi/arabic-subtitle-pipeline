"""Read and write .srt files."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import srt

from subpipe.models import Segment, TranslatedSegment


def to_subtitles(items: list[TranslatedSegment]) -> list[srt.Subtitle]:
    return [
        srt.Subtitle(
            index=i,
            start=timedelta(seconds=item.segment.start),
            end=timedelta(seconds=item.segment.end),
            content=item.translation,
        )
        for i, item in enumerate(items, start=1)
    ]


def write_srt(items: list[TranslatedSegment], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8 without BOM; most players and editing tools read it correctly
    path.write_text(srt.compose(to_subtitles(items)), encoding="utf-8")
    return path


def write_source_srt(segments: list[Segment], path: Path) -> Path:
    items = [TranslatedSegment(segment=s, translation=s.text) for s in segments]
    return write_srt(items, path)


def read_srt(path: Path) -> list[srt.Subtitle]:
    return list(srt.parse(path.read_text(encoding="utf-8-sig")))
