"""Structured output schema the translation model must return."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TranslatedLine(BaseModel):
    id: int = Field(description="The id of the source line being translated")
    text: str = Field(description="The translation of that line only")
    uncertain: bool = Field(
        description="True if the line contains an idiom, wordplay, slang, or an ambiguous "
        "reference the translator should check"
    )
    note: str | None = Field(
        default=None, description="Short reason when uncertain is true, otherwise null"
    )


class TranslationBatch(BaseModel):
    lines: list[TranslatedLine]
