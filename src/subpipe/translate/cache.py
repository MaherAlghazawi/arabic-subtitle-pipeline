"""On-disk translation cache keyed by provider, model, prompt and batch."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from subpipe.translate.schema import TranslationBatch


class TranslationCache:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    @staticmethod
    def key(provider: str, model: str, system: str, user: str) -> str:
        blob = json.dumps([provider, model, system, user], ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / "translations" / f"{key}.json"

    def get(self, key: str) -> TranslationBatch | None:
        path = self._path(key)
        if not path.exists():
            return None
        return TranslationBatch.model_validate_json(path.read_text(encoding="utf-8"))

    def put(self, key: str, batch: TranslationBatch) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(batch.model_dump_json(indent=1), encoding="utf-8")
