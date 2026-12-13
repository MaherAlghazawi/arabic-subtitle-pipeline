"""Audio extraction with FFmpeg: mono, 16 kHz, 16-bit PCM WAV."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

SAMPLE_RATE = 16_000


class AudioError(RuntimeError):
    """Raised when audio cannot be extracted from the input file."""


def _require(tool: str) -> str:
    path = shutil.which(tool)
    if path is None:
        raise AudioError(
            f"'{tool}' was not found on PATH. Install FFmpeg (https://ffmpeg.org/download.html) "
            "and make sure both ffmpeg and ffprobe are on PATH."
        )
    return path


def probe_duration(path: Path) -> float:
    """Return media duration in seconds."""
    ffprobe = _require("ffprobe")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AudioError(f"ffprobe could not read {path}: {result.stderr.strip()}")
    return float(json.loads(result.stdout)["format"]["duration"])


def has_audio_stream(path: Path) -> bool:
    ffprobe = _require("ffprobe")
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AudioError(f"ffprobe could not read {path}: {result.stderr.strip()}")
    return bool(json.loads(result.stdout).get("streams"))


def extract_audio(video: Path, out_wav: Path) -> Path:
    """Extract a mono 16 kHz WAV from ``video`` into ``out_wav``."""
    if not video.exists():
        raise AudioError(f"Input file not found: {video}")
    ffmpeg = _require("ffmpeg")
    if not has_audio_stream(video):
        raise AudioError(f"{video} has no audio stream.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(video),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AudioError(f"FFmpeg failed on {video}: {result.stderr.strip()}")
    return out_wav
