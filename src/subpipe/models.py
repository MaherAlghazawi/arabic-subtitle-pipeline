"""Typed data models shared across pipeline stages."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Word(BaseModel):
    text: str
    start: float
    end: float
    probability: float | None = None


class Segment(BaseModel):
    """One unit of source speech: an ASR segment, or a re-segmented subtitle unit."""

    id: int
    start: float = Field(ge=0, description="Start time in seconds")
    end: float = Field(ge=0, description="End time in seconds")
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    words: list[Word] = Field(default_factory=list)
    alignment_fallback: bool = False
    # Set by re-segmentation when a unit boundary fell inside a segment that had no
    # word timings, so its times were shared out by character count.
    timing_estimated: bool = False
    # Set for the first unit when the clip starts in the middle of a sentence, and
    # for the last unit when the clip ends before the sentence does.
    starts_mid_sentence: bool = False
    ends_mid_sentence: bool = False

    @property
    def min_word_probability(self) -> float | None:
        probs = [w.probability for w in self.words if w.probability is not None]
        return min(probs) if probs else None


class TranslatedSegment(BaseModel):
    """A source segment paired with its translation and model flags."""

    segment: Segment
    translation: str
    uncertain: bool = False
    note: str | None = None


class Flag(StrEnum):
    LOW_ASR_CONFIDENCE = "low_asr_confidence"
    LLM_UNCERTAIN = "llm_uncertain"
    GLOSSARY_MISS = "glossary_miss"
    ALIGNMENT_FALLBACK = "alignment_fallback"
    LINE_TOO_LONG = "line_too_long"
    TOO_MANY_LINES = "too_many_lines"
    READING_SPEED = "reading_speed"
    TOO_SHORT = "too_short"
    TOO_LONG = "too_long"
    GAP_TOO_SMALL = "gap_too_small"
    TIMING_ESTIMATED = "timing_estimated"
    PARTIAL_SENTENCE = "partial_sentence"


RULE_FLAGS = {
    Flag.LINE_TOO_LONG,
    Flag.TOO_MANY_LINES,
    Flag.READING_SPEED,
    Flag.TOO_SHORT,
    Flag.TOO_LONG,
    Flag.GAP_TOO_SMALL,
}


class Subtitle(BaseModel):
    """One finished subtitle event."""

    index: int
    start: float
    end: float
    lines: list[str]
    source_text: str
    segment_id: int
    flags: list[Flag] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def duration(self) -> float:
        return self.end - self.start


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )
