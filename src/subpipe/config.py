"""Typed settings loaded from environment variables and an optional .env file."""

from __future__ import annotations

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

    price_input_per_m: float | None = None
    price_output_per_m: float | None = None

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
