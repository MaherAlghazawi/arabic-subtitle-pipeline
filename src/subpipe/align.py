"""Word-level alignment with WhisperX (wav2vec2 forced alignment).

WhisperX is an optional dependency (``pip install -e ".[align]"``). Each segment is
aligned on its own so the segment list stays 1:1 with the ASR output. When a
segment cannot be aligned, it keeps its faster-whisper word timings (or segment
timings) and is flagged ``alignment_fallback`` for the review report.
"""

from __future__ import annotations

import logging
from pathlib import Path

from subpipe.models import Segment, Word

log = logging.getLogger(__name__)


class AlignmentUnavailable(RuntimeError):
    pass


def align_segments(
    segments: list[Segment],
    audio: Path,
    *,
    language: str,
    device: str = "cpu",
    model_cache_only: bool = False,
) -> list[Segment]:
    try:
        import whisperx
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise AlignmentUnavailable(
            'WhisperX is not installed. Install it with: pip install -e ".[align]"'
        ) from exc

    device = "cpu" if device == "auto" else device
    model, metadata = whisperx.load_align_model(
        language_code=language, device=device, model_cache_only=model_cache_only
    )
    waveform = whisperx.load_audio(str(audio))

    out: list[Segment] = []
    for seg in segments:
        try:
            result = whisperx.align(
                [{"start": seg.start, "end": seg.end, "text": seg.text}],
                model,
                metadata,
                waveform,
                device,
                return_char_alignments=False,
            )
            words = _words_from(result)
            if not words:
                raise ValueError("no aligned words")
            out.append(
                seg.model_copy(
                    update={
                        "words": _keep_probabilities(words, seg.words),
                        "start": words[0].start,
                        "end": words[-1].end,
                    }
                )
            )
        except Exception as exc:  # noqa: BLE001 - any failure falls back for this segment
            log.warning("alignment failed for segment %d: %s", seg.id, exc)
            out.append(seg.model_copy(update={"alignment_fallback": True}))
    return out


def _words_from(result: dict) -> list[Word]:
    words: list[Word] = []
    for sub in result.get("segments", []):
        for w in sub.get("words", []):
            if "start" in w and "end" in w and w.get("word", "").strip():
                words.append(Word(text=w["word"].strip(), start=w["start"], end=w["end"]))
    return words


def _keep_probabilities(aligned: list[Word], asr: list[Word]) -> list[Word]:
    """Carry over ASR word probabilities when the word sequence matches."""
    if len(aligned) == len(asr):
        pairs = zip(aligned, asr, strict=True)
        return [a.model_copy(update={"probability": b.probability}) for a, b in pairs]
    return aligned
