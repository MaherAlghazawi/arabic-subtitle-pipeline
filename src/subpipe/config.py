"""Typed settings loaded from environment variables and an optional .env file."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["anthropic", "openai", "ollama"]

# USD per 1M tokens (input, output). Only prices checked against the provider's
# published pricing are listed; unknown models log tokens without a cost.
KNOWN_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


PROVIDER_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")


def load_provider_keys(env_file: Path | str = ".env") -> None:
    """Copy provider API keys from .env into the environment, where the SDKs look
    for them. A key already set in the environment wins."""
    from dotenv import dotenv_values

    path = Path(env_file)
    if not path.is_file():
        return
    for key, value in dotenv_values(path).items():
        if key in PROVIDER_KEYS and value and not os.environ.get(key):
            os.environ[key] = value


def has_key(provider: str) -> bool:
    name = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(provider)
    return name is None or bool(os.environ.get(name))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SUBPIPE_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    provider: Provider = "anthropic"

    whisper_model: str = "small"
    whisper_device: str = "auto"
    whisper_compute_type: str = "default"
    source_lang: str = "en"
    target_lang: str = "Modern Standard Arabic"

    anthropic_model: str = "claude-opus-5-5"
    openai_model: str = ""
    ollama_model: str = "qwen2.5:7b"
    ollama_host: str = "http://localhost:11434"

    batch_size: int = 20
    context_size: int = 3
    max_retries: int = 3

    cache_dir: Path = Path(".cache")
    glossary: Path | None = None

    # Alignment (WhisperX, optional extra)
    align: bool = True

    # Privacy mode: no network except a local Ollama server
    local: bool = False

    # Give each line a character budget from its duration in the translation prompt.
    # Off by default: in one measured run it raised rule compliance but cost meaning.
    char_budget: bool = False

    # Confidence thresholds for the review report
    min_avg_logprob: float = -0.8
    max_no_speech_prob: float = 0.5
    min_word_probability: float = 0.35

    # Subtitle rules (common professional defaults, all configurable)
    max_lines: int = 2
    max_chars_per_line: int = 42
    max_cps: float = 17.0
    min_duration: float = 1.0
    max_duration: float = 7.0
    min_gap: float = 0.083
    insert_rlm: bool = True

    price_input_per_m: float | None = None
    price_output_per_m: float | None = None

    def rules(self):
        from subpipe.segment import SegmentationRules

        return SegmentationRules(
            max_lines=self.max_lines,
            max_chars_per_line=self.max_chars_per_line,
            max_cps=self.max_cps,
            min_duration=self.min_duration,
            max_duration=self.max_duration,
            min_gap=self.min_gap,
            insert_rlm=self.insert_rlm,
        )

    def model_for(self, provider: Provider) -> str:
        return {
            "anthropic": self.anthropic_model,
            "openai": self.openai_model,
            "ollama": self.ollama_model,
        }[provider]

    def price_for(self, model: str) -> tuple[float, float] | None:
        if self.price_input_per_m is not None and self.price_output_per_m is not None:
            return (self.price_input_per_m, self.price_output_per_m)
        return KNOWN_PRICES.get(model)
