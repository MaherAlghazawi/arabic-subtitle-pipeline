from __future__ import annotations

from subpipe.models import TokenUsage
from subpipe.translate.base import Translator
from subpipe.translate.schema import TranslationBatch


class OllamaTranslator(Translator):
    """Local translation through an Ollama server. No external network calls."""

    provider = "ollama"

    def __init__(self, model: str, *, host: str = "http://localhost:11434", **kwargs) -> None:
        super().__init__(model, **kwargs)
        import ollama

        self._client = ollama.Client(host=host)

    def _request(self, system: str, user: str) -> tuple[TranslationBatch, TokenUsage]:
        response = self._client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            format=TranslationBatch.model_json_schema(),
            options={"temperature": 0},
        )
        batch = TranslationBatch.model_validate_json(response.message.content or "")
        usage = TokenUsage(
            input_tokens=response.prompt_eval_count or 0,
            output_tokens=response.eval_count or 0,
        )
        return batch, usage
