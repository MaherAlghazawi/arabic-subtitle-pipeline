from __future__ import annotations

from subpipe.models import TokenUsage
from subpipe.translate.base import TranslationError, Translator
from subpipe.translate.schema import TranslationBatch


class AnthropicTranslator(Translator):
    provider = "anthropic"

    def __init__(self, model: str, **kwargs) -> None:
        super().__init__(model, **kwargs)
        import anthropic

        self._client = anthropic.Anthropic()

    def _request(self, system: str, user: str) -> tuple[TranslationBatch, TokenUsage]:
        response = self._client.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=TranslationBatch,
            output_config={"effort": "low"},
        )
        if response.stop_reason == "refusal":
            raise TranslationError("The model declined to translate this batch.")
        if response.parsed_output is None:
            raise ValueError(f"no parsed output (stop_reason={response.stop_reason})")
        usage = TokenUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        return response.parsed_output, usage
