"""Typed data models shared across pipeline stages."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Segment(BaseModel):
    """One transcribed speech segment from the ASR stage."""

    id: int
    start: float = Field(ge=0, description="Start time in seconds")
    end: float = Field(ge=0, description="End time in seconds")
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


class TranslatedSegment(BaseModel):
    """A source segment paired with its translation and model flags."""

    segment: Segment
    translation: str
    uncertain: bool = False
    note: str | None = None


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )
