"""Translation provider interface and backends."""

from __future__ import annotations

from subpipe.config import Provider, Settings
from subpipe.glossary import Glossary
from subpipe.translate.base import MappingMismatch, TranslationError, Translator
from subpipe.translate.cache import TranslationCache

__all__ = ["MappingMismatch", "TranslationError", "Translator", "make_translator"]


def make_translator(settings: Settings, provider: Provider | None = None) -> Translator:
    provider = provider or settings.provider
    if settings.local and provider != "ollama":
        raise TranslationError("--local only allows the ollama provider.")
    model = settings.model_for(provider)
    common = dict(
        source_lang=_lang_name(settings.source_lang),
        target_lang=settings.target_lang,
        batch_size=settings.batch_size,
        context_size=settings.context_size,
        max_retries=settings.max_retries,
        cache=TranslationCache(settings.cache_dir),
        price=settings.price_for(model),
        glossary=Glossary.load(settings.glossary) if settings.glossary else None,
        max_chars=settings.max_lines * settings.max_chars_per_line,
        max_cps=settings.max_cps,
        char_budget=settings.char_budget,
    )
    if provider == "anthropic":
        from subpipe.translate.anthropic_backend import AnthropicTranslator

        return AnthropicTranslator(model, **common)
    if provider == "openai":
        from subpipe.translate.openai_backend import OpenAITranslator

        return OpenAITranslator(model, **common)
    if provider == "ollama":
        from subpipe.privacy import is_local_url

        if settings.local and not is_local_url(settings.ollama_host):
            raise TranslationError(
                f"--local needs a local Ollama server, but SUBPIPE_OLLAMA_HOST is "
                f"{settings.ollama_host}"
            )
        from subpipe.translate.ollama_backend import OllamaTranslator

        return OllamaTranslator(model, host=settings.ollama_host, **common)
    raise TranslationError(f"Unknown provider: {provider}")


def _lang_name(code: str) -> str:
    return {"en": "English", "ar": "Arabic"}.get(code, code)
