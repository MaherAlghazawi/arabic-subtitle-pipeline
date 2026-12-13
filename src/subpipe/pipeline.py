"""Orchestration: video -> audio -> transcription -> translation -> .srt."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from subpipe.audio import extract_audio, probe_duration
from subpipe.config import Provider, Settings
from subpipe.models import Segment, TranslatedSegment
from subpipe.srt_io import read_srt, write_source_srt, write_srt
from subpipe.transcribe import transcribe
from subpipe.translate import make_translator

log = logging.getLogger(__name__)


@dataclass
class RunResult:
    srt_path: Path
    source_srt_path: Path | None
    segments: list[TranslatedSegment]
    timings: dict[str, float] = field(default_factory=dict)
    media_duration: float | None = None
    log_path: Path | None = None


def transcribe_video(video: Path, out_dir: Path, settings: Settings) -> tuple[list[Segment], dict]:
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    wav = extract_audio(video, out_dir / "audio.wav")
    timings["extract_audio"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    segments = transcribe(
        wav,
        model_size=settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
        language=settings.source_lang,
    )
    timings["transcribe"] = time.perf_counter() - t0
    return segments, timings


def segments_from_srt(path: Path) -> list[Segment]:
    return [
        Segment(
            id=i,
            start=sub.start.total_seconds(),
            end=sub.end.total_seconds(),
            text=" ".join(sub.content.split()),
        )
        for i, sub in enumerate(read_srt(path), start=1)
    ]


def run(
    video: Path,
    out_dir: Path,
    settings: Settings,
    provider: Provider | None = None,
    *,
    source_srt: Path | None = None,
) -> RunResult:
    """Run the full pipeline. With ``source_srt`` the ASR stage is skipped."""
    out_dir.mkdir(parents=True, exist_ok=True)
    provider = provider or settings.provider
    timings: dict[str, float] = {}
    media_duration: float | None = None
    source_out: Path | None = None

    if source_srt is not None:
        segments = segments_from_srt(source_srt)
    else:
        media_duration = probe_duration(video)
        segments, asr_timings = transcribe_video(video, out_dir, settings)
        timings.update(asr_timings)
        source_out = write_source_srt(segments, out_dir / f"source.{settings.source_lang}.srt")

    if not segments:
        raise RuntimeError("No speech was detected, so there is nothing to translate.")

    translator = make_translator(settings, provider)
    t0 = time.perf_counter()
    translated = translator.translate(segments)
    timings["translate"] = time.perf_counter() - t0

    srt_path = write_srt(translated, out_dir / "output.ar.srt")
    stats = translator.stats
    total = sum(timings.values())
    run_log = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "input": str(video) if source_srt is None else str(source_srt),
        "provider": provider,
        "model": translator.model,
        "whisper_model": settings.whisper_model if source_srt is None else None,
        "segments": len(translated),
        "uncertain_lines": sum(t.uncertain for t in translated),
        "media_duration_s": media_duration,
        "timings_s": {k: round(v, 3) for k, v in timings.items()},
        "total_s": round(total, 3),
        "real_time_factor": round(total / media_duration, 3) if media_duration else None,
        "tokens": stats.usage.model_dump(),
        "requests": stats.requests,
        "retries": stats.retries,
        "cache_hits": stats.cache_hits,
        "cost_usd": round(stats.cost_usd, 6) if stats.cost_usd is not None else None,
    }
    log_path = out_dir / "run_log.json"
    log_path.write_text(json.dumps(run_log, indent=2, ensure_ascii=False), encoding="utf-8")
    return RunResult(srt_path, source_out, translated, timings, media_duration, log_path)
