from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from subpipe.models import Segment, TokenUsage
from subpipe.translate.base import Translator
from subpipe.translate.schema import TranslatedLine, TranslationBatch

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def make_segments(n: int) -> list[Segment]:
    return [
        Segment(id=i, start=i * 2.0, end=i * 2.0 + 1.5, text=f"line {i}") for i in range(1, n + 1)
    ]


class FakeTranslator(Translator):
    """Echoes ids back; ``script`` can inject bad responses for retry tests."""

    provider = "fake"

    def __init__(self, script=None, **kwargs):
        super().__init__("fake-model", **kwargs)
        self.script = list(script or [])
        self.calls: list[str] = []

    def _request(self, system, user):
        import json

        self.calls.append(user)
        ids = [item["id"] for item in json.loads(user)["translate"]]
        mode = self.script.pop(0) if self.script else "ok"
        if mode == "drop":
            ids = ids[:-1]
        elif mode == "swap" and len(ids) > 1:
            ids[0], ids[1] = ids[1], ids[0]
        elif mode == "invalid":
            raise ValueError("invalid json")
        lines = [
            TranslatedLine(id=i, text=f"سطر {i}", uncertain=(i % 5 == 0), note=None) for i in ids
        ]
        return TranslationBatch(lines=lines), TokenUsage(input_tokens=100, output_tokens=50)


@pytest.fixture
def tone_video(tmp_path: Path) -> Path:
    path = tmp_path / "tone.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=2",
            "-shortest",
            "-ac",
            "2",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.fixture
def silent_video(tmp_path: Path) -> Path:
    path = tmp_path / "noaudio.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=1",
            str(path),
        ],
        check=True,
    )
    return path
