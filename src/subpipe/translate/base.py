"""Provider-independent translation logic: batching, context, 1:1 validation,
retries, caching and token/cost accounting."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from pydantic import ValidationError

from subpipe.glossary import Glossary
from subpipe.models import Segment, TokenUsage, TranslatedSegment
from subpipe.translate.cache import TranslationCache
from subpipe.translate.prompt import system_prompt, user_prompt
from subpipe.translate.schema import TranslationBatch

log = logging.getLogger(__name__)


class TranslationError(RuntimeError):
    pass


class MappingMismatch(TranslationError):
    """The model returned a different set or order of line ids than requested."""


@dataclass
class TranslationStats:
    usage: TokenUsage = field(default_factory=TokenUsage)
    requests: int = 0
    retries: int = 0
    cache_hits: int = 0
    cost_usd: float | None = None


def validate_mapping(batch: list[Segment], result: TranslationBatch) -> None:
    expected = [s.id for s in batch]
    got = [line.id for line in result.lines]
    if got != expected:
        raise MappingMismatch(f"expected ids {expected}, got {got}")
    empty = [line.id for line in result.lines if not line.text.strip()]
    if empty:
        raise MappingMismatch(f"empty translation for ids {empty}")


class Translator(ABC):
    """Base class. Backends implement only :meth:`_request`."""

    provider: str = "base"

    def __init__(
        self,
        model: str,
        *,
        source_lang: str = "English",
        target_lang: str = "Modern Standard Arabic",
        batch_size: int = 20,
        context_size: int = 3,
        max_retries: int = 3,
        cache: TranslationCache | None = None,
        price: tuple[float, float] | None = None,
        glossary: Glossary | None = None,
        max_chars: int = 84,
        max_cps: float = 17.0,
        char_budget: bool = False,
    ) -> None:
        if not model:
            raise TranslationError(f"No model configured for provider '{self.provider}'.")
        self.model = model
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.batch_size = batch_size
        self.context_size = context_size
        self.max_retries = max_retries
        self.cache = cache
        self.price = price
        self.glossary = glossary or Glossary()
        self.max_chars = max_chars
        self.max_cps = max_cps
        self.char_budget = char_budget
        self.stats = TranslationStats()

    @abstractmethod
    def _request(self, system: str, user: str) -> tuple[TranslationBatch, TokenUsage]:
        """Send one request and return the parsed batch plus token usage."""

    def translate(self, segments: list[Segment]) -> list[TranslatedSegment]:
        system = system_prompt(
            self.source_lang, self.target_lang, self.max_chars, char_budget=self.char_budget
        )
        out: list[TranslatedSegment] = []
        for start in range(0, len(segments), self.batch_size):
            batch = segments[start : start + self.batch_size]
            before = segments[max(0, start - self.context_size) : start]
            end = start + len(batch)
            after = segments[end : end + self.context_size]
            result = self._translate_batch(system, batch, before, after)
            for seg, line in zip(batch, result.lines, strict=True):
                out.append(
                    TranslatedSegment(
                        segment=seg,
                        translation=line.text.strip(),
                        uncertain=line.uncertain,
                        note=line.note,
                    )
                )
        self._update_cost()
        return out

    def _translate_batch(
        self,
        system: str,
        batch: list[Segment],
        before: list[Segment],
        after: list[Segment],
    ) -> TranslationBatch:
        terms = self.glossary.matching([s.text for s in [*before, *batch, *after]])
        user = user_prompt(
            batch,
            before,
            after,
            terms,
            max_cps=self.max_cps,
            max_chars=self.max_chars,
            char_budget_on=self.char_budget,
        )
        key = TranslationCache.key(self.provider, self.model, system, user)
        if self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                self.stats.cache_hits += 1
                return cached

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                result, usage = self._request(system, user)
                self.stats.requests += 1
                self.stats.usage = self.stats.usage + usage
                validate_mapping(batch, result)
            except (MappingMismatch, ValidationError, ValueError) as exc:
                last_error = exc
                self.stats.retries += 1
                log.warning("batch %s attempt %d failed: %s", batch[0].id, attempt, exc)
                continue
            if self.cache is not None:
                self.cache.put(key, result)
            return result
        raise TranslationError(
            f"Batch starting at segment {batch[0].id} failed after "
            f"{self.max_retries} attempts: {last_error}"
        )

    def _update_cost(self) -> None:
        if self.price is None:
            self.stats.cost_usd = None
            return
        price_in, price_out = self.price
        u = self.stats.usage
        self.stats.cost_usd = (u.input_tokens * price_in + u.output_tokens * price_out) / 1e6
