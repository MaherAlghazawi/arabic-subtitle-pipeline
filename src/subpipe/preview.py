"""Burned-in preview: render the subtitles onto (a stretch of) the video.

This is for checking the draft by eye, not for delivery: the subtitles become
part of the picture. FFmpeg's ``subtitles`` filter (libass with FriBidi and
HarfBuzz) handles right-to-left text and Arabic letter shaping.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from datetime import timedelta
from pathlib import Path

import srt

from subpipe.audio import AudioError, has_audio_stream, probe_duration
from subpipe.srt_io import read_srt

DEFAULT_FONT = "Arial"  # has Arabic glyphs on Windows; libass falls back to another font elsewhere
DEFAULT_FONT_SIZE = 24


def shifted_srt(items: list[srt.Subtitle], start: float, duration: float | None) -> str:
    """Cut the cues to the window [start, start + duration) and move them so the
    window starts at 0, matching a clip cut with ``-ss start``."""
    out = []
    for item in items:
        s = item.start.total_seconds() - start
        e = item.end.total_seconds() - start
        if e <= 0 or (duration is not None and s >= duration):
            continue
        out.append(
            srt.Subtitle(
                index=len(out) + 1,
                start=timedelta(seconds=max(s, 0.0)),
                end=timedelta(seconds=e),
                content=item.content,
            )
        )
    return srt.compose(out, reindex=False)


def _force_style(font: str, font_size: int) -> str:
    # BorderStyle=3 draws a box in OutlineColour behind each line; alpha 0x60 keeps
    # it see-through, so text stays readable over on-screen titles and busy frames.
    return (
        f"FontName={font},FontSize={font_size},PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H60000000,BackColour=&H60000000,BorderStyle=3,Outline=1,"
        "Shadow=0,MarginV=20,"
        # Encoding=-1 makes libass pick the base direction from the text (RTL for Arabic)
        "Encoding=-1"
    )


def burn_preview(
    video: Path,
    subtitles: Path,
    out: Path,
    *,
    start: float = 0.0,
    duration: float | None = 60.0,
    font: str = DEFAULT_FONT,
    font_size: int = DEFAULT_FONT_SIZE,
) -> Path:
    """Write an .mp4 of the window with the subtitles burned in."""
    if shutil.which("ffmpeg") is None:
        raise AudioError("ffmpeg was not found on PATH. Install FFmpeg and try again.")
    if not video.exists():
        raise FileNotFoundError(f"Video not found: {video}")
    if not subtitles.exists():
        raise FileNotFoundError(f"Subtitle file not found: {subtitles}")
    media = probe_duration(video)
    if start >= media:
        raise ValueError(f"--start {start:g}s is past the end of the video ({media:.1f}s).")

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        # The subtitles filter parses its argument, so give it a plain relative
        # name in its working directory instead of escaping a Windows path.
        window = shifted_srt(read_srt(subtitles), start, duration)
        Path(tmp, "subs.srt").write_text(window, encoding="utf-8")
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}"]
        if duration is not None:
            cmd += ["-t", f"{duration:.3f}"]
        cmd += [
            "-i",
            str(video.resolve()),
        ]
        # FFmpeg cannot open an empty .srt, so a window without cues gets no filter.
        if window.strip():
            style = _force_style(font, font_size)
            cmd += ["-vf", f"subtitles=subs.srt:charenc=UTF-8:force_style='{style}'"]
        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
        ]
        cmd += ["-c:a", "aac", "-b:a", "128k"] if has_audio_stream(video) else ["-an"]
        cmd += ["-movflags", "+faststart", str(out.resolve())]
        proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AudioError(f"ffmpeg could not render the preview:\n{proc.stderr.strip()[-2000:]}")
    return out
