"""Orchestration:

video -> audio -> transcription (word timestamps) -> WhisperX alignment
      -> re-segmentation into subtitle units -> context-aware translation
      -> segmentation rules -> output.ar.srt + review report
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from subpipe import report
from subpipe.audio import extract_audio, probe_duration
from subpipe.config import Provider, Settings
from subpipe.glossary import Glossary
from subpipe.models import Flag, Segment, Subtitle, TranslatedSegment
from subpipe.segment import build_subtitles, mark_clip_edges, resegment
from subpipe.srt_io import read_srt, write_source_srt, write_subtitles
from subpipe.transcribe import transcribe
from subpipe.translate import make_translator

log = logging.getLogger(__name__)


@dataclass
class RunResult:
    srt_path: Path
    source_srt_path: Path | None
    subtitles: list[Subtitle]
    translated: list[TranslatedSegment]
    report_md: Path
    report_csv: Path
    log_path: Path
    timings: dict[str, float] = field(default_factory=dict)
    media_duration: float | None = None


def _noop(stage: str) -> None:
    pass


def transcribe_video(
    video: Path, out_dir: Path, settings: Settings, on_stage: Callable[[str], None] = _noop
) -> tuple[list[Segment], dict[str, float], dict]:
    """Audio extraction, ASR and (optional) alignment."""
    timings: dict[str, float] = {}
    on_stage("audio")
    info: dict = {"alignment": "disabled"}
    t0 = time.perf_counter()
    wav = extract_audio(video, out_dir / "audio.wav")
    timings["extract_audio"] = time.perf_counter() - t0

    on_stage("transcribe")
    t0 = time.perf_counter()
    segments = transcribe(
        wav,
        model_size=settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
        language=settings.source_lang,
        local_files_only=settings.local,
    )
    timings["transcribe"] = time.perf_counter() - t0

    if settings.align and segments:
        from subpipe.align import AlignmentUnavailable, align_segments

        on_stage("align")
        t0 = time.perf_counter()
        try:
            segments = align_segments(
                segments,
                wav,
                language=settings.source_lang,
                device=settings.whisper_device,
                model_cache_only=settings.local,
            )
            failed = sum(s.alignment_fallback for s in segments)
            info["alignment"] = f"whisperx ({failed} of {len(segments)} segments fell back)"
        except AlignmentUnavailable as exc:
            log.warning("%s Using faster-whisper word timestamps.", exc)
            info["alignment"] = "faster-whisper word timestamps (WhisperX not installed)"
        except Exception as exc:  # noqa: BLE001 - whole-run alignment failure
            log.warning("WhisperX alignment failed (%s); using faster-whisper timings.", exc)
            segments = [s.model_copy(update={"alignment_fallback": True}) for s in segments]
            info["alignment"] = f"failed: {exc}"
        timings["align"] = time.perf_counter() - t0
    return segments, timings, info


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


def flag_subtitles(
    subs: list[Subtitle],
    translated: list[TranslatedSegment],
    settings: Settings,
    glossary: Glossary | None,
) -> None:
    by_id = {t.segment.id: t for t in translated}
    for sub in subs:
        item = by_id[sub.segment_id]
        seg = item.segment
        reasons = []
        if seg.avg_logprob is not None and seg.avg_logprob < settings.min_avg_logprob:
            reasons.append(f"avg_logprob {seg.avg_logprob:.2f}")
        if seg.no_speech_prob is not None and seg.no_speech_prob > settings.max_no_speech_prob:
            reasons.append(f"no_speech_prob {seg.no_speech_prob:.2f}")
        low_words = [
            w.text
            for w in seg.words
            if w.probability is not None and w.probability < settings.min_word_probability
        ]
        if low_words:
            reasons.append("unsure words: " + ", ".join(low_words[:5]))
        if reasons:
            sub.flags.append(Flag.LOW_ASR_CONFIDENCE)
            sub.notes.append("ASR: " + "; ".join(reasons))
        if item.uncertain:
            sub.flags.append(Flag.LLM_UNCERTAIN)
            if item.note:
                sub.notes.append("LLM: " + item.note)
        if seg.alignment_fallback:
            sub.flags.append(Flag.ALIGNMENT_FALLBACK)
        if glossary:
            misses = glossary.misses(seg.text, item.translation)
            if misses:
                sub.flags.append(Flag.GLOSSARY_MISS)
                sub.notes.append(
                    "Glossary: " + ", ".join(f"{e.source} -> {e.target}" for e in misses)
                )


def run(
    video: Path,
    out_dir: Path,
    settings: Settings,
    provider: Provider | None = None,
    *,
    source_srt: Path | None = None,
    on_stage: Callable[[str], None] = _noop,
) -> RunResult:
    """Run the full pipeline. With ``source_srt`` the ASR stage is skipped.
    ``on_stage`` is called with audio, transcribe, align, translate and subtitles
    as each stage starts."""
    from subpipe.privacy import network_guard

    if settings.local:
        provider = "ollama"
    guard = network_guard() if settings.local else nullcontext()
    with guard:
        return _run(video, out_dir, settings, provider or settings.provider, source_srt, on_stage)


def _run(video, out_dir, settings, provider, source_srt, on_stage=_noop) -> RunResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    rules = settings.rules()
    timings: dict[str, float] = {}
    media_duration: float | None = None
    source_out: Path | None = None
    info: dict = {}

    if source_srt is not None:
        segments = segments_from_srt(source_srt)
    else:
        media_duration = probe_duration(video)
        segments, asr_timings, info = transcribe_video(video, out_dir, settings, on_stage)
        timings.update(asr_timings)
        source_out = write_source_srt(segments, out_dir / f"source.{settings.source_lang}.srt")

    if not segments:
        raise RuntimeError("No speech was detected, so there is nothing to translate.")

    asr_segments = len(segments)
    segments = mark_clip_edges(resegment(segments, rules))

    glossary = Glossary.load(settings.glossary) if settings.glossary else None
    translator = make_translator(settings, provider)
    on_stage("translate")
    t0 = time.perf_counter()
    translated = translator.translate(segments)
    timings["translate"] = time.perf_counter() - t0

    on_stage("subtitles")
    t0 = time.perf_counter()
    subs = build_subtitles(translated, rules, arabic_target=_is_arabic(settings.target_lang))
    flag_subtitles(subs, translated, settings, glossary)
    timings["segment"] = time.perf_counter() - t0

    srt_path = write_subtitles(subs, out_dir / "output.ar.srt")
    report_md = report.write_markdown(subs, out_dir / "review_report.md")
    report_csv = report.write_csv(subs, out_dir / "review_report.csv")

    stats = translator.stats
    total = sum(timings.values())
    flag_counts: dict[str, int] = {}
    for s in subs:
        for f in set(s.flags):
            flag_counts[f] = flag_counts.get(f, 0) + 1
    rule_violations = sum(1 for s in subs if any(f in s.flags for f in _rule_flags()))
    run_log = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "input": str((source_srt or video).resolve()),
        "provider": provider,
        "model": translator.model,
        "local_mode": settings.local,
        "whisper_model": settings.whisper_model if source_srt is None else None,
        "alignment": info.get("alignment"),
        "asr_segments": asr_segments if source_srt is None else None,
        "translation_units": len(translated),
        "subtitles": len(subs),
        "flag_counts": flag_counts,
        "rule_violation_rate": round(rule_violations / len(subs), 4) if subs else None,
        "media_duration_s": media_duration,
        "timings_s": {k: round(v, 3) for k, v in timings.items()},
        "total_s": round(total, 3),
        "real_time_factor": round(total / media_duration, 3) if media_duration else None,
        "tokens": stats.usage.model_dump(),
        "requests": stats.requests,
        "retries": stats.retries,
        "cache_hits": stats.cache_hits,
        "cost_usd": round(stats.cost_usd, 6) if stats.cost_usd is not None else None,
        "rules": rules.model_dump(),
    }
    log_path = out_dir / "run_log.json"
    log_path.write_text(json.dumps(run_log, indent=2, ensure_ascii=False), encoding="utf-8")
    return RunResult(
        srt_path,
        source_out,
        subs,
        translated,
        report_md,
        report_csv,
        log_path,
        timings,
        media_duration,
    )


def _rule_flags():
    from subpipe.models import RULE_FLAGS

    return RULE_FLAGS


def _is_arabic(target_lang: str) -> bool:
    return "arab" in target_lang.lower() or target_lang.lower() in ("ar", "msa")
