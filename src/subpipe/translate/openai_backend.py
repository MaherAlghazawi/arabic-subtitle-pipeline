from __future__ import annotations

from subpipe.models import TokenUsage
from subpipe.translate.base import TranslationError, Translator
from subpipe.translate.schema import TranslationBatch


class OpenAITranslator(Translator):
    provider = "openai"

    def __init__(self, model: str, **kwargs) -> None:
        super().__init__(model, **kwargs)
        import openai

        self._client = openai.OpenAI()

    def _request(self, system: str, user: str) -> tuple[TranslationBatch, TokenUsage]:
        completion = self._client.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format=TranslationBatch,
        )
        message = completion.choices[0].message
        if message.refusal:
            raise TranslationError(f"The model declined to translate: {message.refusal}")
        if message.parsed is None:
            raise ValueError("no parsed output")
        usage = TokenUsage(
            input_tokens=completion.usage.prompt_tokens if completion.usage else 0,
            output_tokens=completion.usage.completion_tokens if completion.usage else 0,
        )
        return message.parsed, usage
