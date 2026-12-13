"""Command-line interface."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Annotated

import typer

from subpipe.audio import AudioError
from subpipe.config import Provider, Settings

app = typer.Typer(add_completion=False, help="English-to-Arabic subtitle draft pipeline.")


def _settings(**overrides) -> Settings:
    return Settings(**{k: v for k, v in overrides.items() if v is not None})


def _fail(exc: Exception) -> None:
    typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
    raise typer.Exit(1) from exc


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


@app.command()
def run(
    video: Annotated[Path, typer.Argument(help="Input video or audio file")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output folder")] = Path("out"),
    provider: Annotated[Provider | None, typer.Option(help="Translation provider")] = None,
    model: Annotated[str | None, typer.Option(help="Override the provider's model")] = None,
    whisper_model: Annotated[str | None, typer.Option(help="faster-whisper model size")] = None,
    source_lang: Annotated[str | None, typer.Option(help="Spoken language code")] = None,
    glossary: Annotated[
        Path | None, typer.Option(help="CSV glossary with columns source,target,note")
    ] = None,
    local: Annotated[
        bool, typer.Option("--local", help="Privacy mode: no network, Ollama translation")
    ] = False,
    align: Annotated[bool, typer.Option("--align/--no-align", help="WhisperX alignment")] = True,
    rlm: Annotated[bool, typer.Option("--rlm/--no-rlm", help="Insert right-to-left marks")] = True,
    source_srt: Annotated[
        Path | None, typer.Option(help="Skip speech-to-text and translate this .srt instead")
    ] = None,
) -> None:
    """Video -> transcription -> alignment -> translation -> output.ar.srt + review report."""
    from subpipe.pipeline import run as run_pipeline
    from subpipe.translate import TranslationError

    settings = _settings(
        whisper_model=whisper_model,
        source_lang=source_lang,
        glossary=glossary,
        local=local or None,
        align=align,
        insert_rlm=rlm,
    )
    chosen = "ollama" if settings.local else (provider or settings.provider)
    if model:
        settings = settings.model_copy(update={f"{chosen}_model": model})
    try:
        result = run_pipeline(video, out, settings, chosen, source_srt=source_srt)
    except (AudioError, TranslationError, FileNotFoundError) as exc:
        _fail(exc)
    summary = json.loads(result.log_path.read_text(encoding="utf-8"))
    summary.pop("rules", None)
    typer.echo(f"Wrote {result.srt_path}")
    typer.echo(f"Wrote {result.report_md} and {result.report_csv.name}")
    typer.echo(json.dumps(summary, indent=2, ensure_ascii=False))


@app.command("transcribe")
def transcribe_cmd(
    video: Annotated[Path, typer.Argument(help="Input video or audio file")],
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("out"),
    whisper_model: Annotated[str | None, typer.Option()] = None,
    source_lang: Annotated[str | None, typer.Option()] = None,
    align: Annotated[bool, typer.Option("--align/--no-align")] = True,
) -> None:
    """Speech-to-text only (no translation, no API calls)."""
    from subpipe.audio import probe_duration
    from subpipe.pipeline import transcribe_video
    from subpipe.srt_io import write_source_srt

    settings = _settings(whisper_model=whisper_model, source_lang=source_lang, align=align)
    try:
        duration = probe_duration(video)
        t0 = time.perf_counter()
        segments, _timings, info = transcribe_video(video, out, settings)
        total = time.perf_counter() - t0
    except AudioError as exc:
        _fail(exc)
    path = write_source_srt(segments, out / f"source.{settings.source_lang}.srt")
    typer.echo(f"Wrote {path} ({len(segments)} segments; alignment: {info['alignment']})")
    typer.echo(
        f"media {duration:.1f}s, processing {total:.1f}s, real-time factor {total / duration:.2f}"
    )


if __name__ == "__main__":
    app()
