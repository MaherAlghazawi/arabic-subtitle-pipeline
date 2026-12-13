"""Speech-to-text with faster-whisper, keeping per-segment confidence values."""

from __future__ import annotations

from pathlib import Path

from subpipe.models import Segment, Word


def transcribe(
    audio: Path,
    *,
    model_size: str = "small",
    device: str = "auto",
    compute_type: str = "default",
    language: str | None = "en",
    local_files_only: bool = False,
) -> list[Segment]:
    """Transcribe ``audio`` and return segments with timestamps and confidence.

    Voice-activity detection is on so that silence and music do not produce
    invented text. ``local_files_only`` forbids model downloads (privacy mode).
    """
    from faster_whisper import WhisperModel  # heavy import, keep it lazy

    model = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        local_files_only=local_files_only,
    )
    raw_segments, _info = model.transcribe(
        str(audio),
        language=language,
        vad_filter=True,
        beam_size=5,
        condition_on_previous_text=False,
        word_timestamps=True,
    )
    segments: list[Segment] = []
    for raw in raw_segments:  # generator: transcription runs while iterating
        text = raw.text.strip()
        if not text:
            continue
        segments.append(
            Segment(
                id=len(segments) + 1,
                start=raw.start,
                end=raw.end,
                text=text,
                avg_logprob=raw.avg_logprob,
                no_speech_prob=raw.no_speech_prob,
                words=[
                    Word(text=w.word.strip(), start=w.start, end=w.end, probability=w.probability)
                    for w in (raw.words or [])
                    if w.word.strip()
                ],
            )
        )
    return segments
