"""Translation provider interface and backends."""

from __future__ import annotations

from subpipe.config import Provider, Settings
from subpipe.translate.base import MappingMismatch, TranslationError, Translator
from subpipe.translate.cache import TranslationCache

__all__ = ["MappingMismatch", "TranslationError", "Translator", "make_translator"]


def make_translator(settings: Settings, provider: Provider | None = None) -> Translator:
    provider = provider or settings.provider
    model = settings.model_for(provider)
    common = dict(
        source_lang=_lang_name(settings.source_lang),
        target_lang=settings.target_lang,
        batch_size=settings.batch_size,
        context_size=settings.context_size,
        max_retries=settings.max_retries,
        cache=TranslationCache(settings.cache_dir),
        price=settings.price_for(model),
    )
    if provider == "anthropic":
        from subpipe.translate.anthropic_backend import AnthropicTranslator

        return AnthropicTranslator(model, **common)
    if provider == "openai":
        from subpipe.translate.openai_backend import OpenAITranslator

        return OpenAITranslator(model, **common)
    if provider == "ollama":
        from subpipe.translate.ollama_backend import OllamaTranslator

        return OllamaTranslator(model, host=settings.ollama_host, **common)
    raise TranslationError(f"Unknown provider: {provider}")


def _lang_name(code: str) -> str:
    return {"en": "English", "ar": "Arabic"}.get(code, code)
