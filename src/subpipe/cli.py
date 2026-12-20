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
    from subpipe.config import load_provider_keys

    load_provider_keys()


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
    char_budget: Annotated[
        bool,
        typer.Option(
            "--char-budget",
            help="Ask for each line to fit its reading-speed budget (shorter, may lose meaning)",
        ),
    ] = False,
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
        char_budget=char_budget or None,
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


@app.command("evaluate")
def evaluate_cmd(
    hyp: Annotated[Path, typer.Argument(help="Arabic subtitles to score (output.ar.srt)")],
    ref: Annotated[Path | None, typer.Option(help="Reference Arabic .srt")] = None,
    hyp_source: Annotated[
        Path | None, typer.Option(help="Pipeline transcript (source.en.srt) for ASR WER")
    ] = None,
    ref_source: Annotated[Path | None, typer.Option(help="Reference English .srt")] = None,
    run_log: Annotated[
        Path | None, typer.Option(help="run_log.json of the run (speed, cost, rules)")
    ] = None,
    offset: Annotated[
        float, typer.Option(help="Where the clip starts in the reference, in seconds")
    ] = 0.0,
    until: Annotated[
        float | None, typer.Option(help="Clip length in seconds (default: from run_log)")
    ] = None,
    label: Annotated[str | None, typer.Option(help="Name of this run in the table")] = None,
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Write results JSON here")] = None,
) -> None:
    """Score a run against reference subtitles. Prints JSON and a table row."""
    from subpipe.evaluate import evaluate, markdown_table

    hyp_dir = hyp.parent
    if hyp_source is None and (hyp_dir / "source.en.srt").exists() and ref_source is not None:
        hyp_source = hyp_dir / "source.en.srt"
    if run_log is None and (hyp_dir / "run_log.json").exists():
        run_log = hyp_dir / "run_log.json"
    try:
        result = evaluate(hyp, ref, hyp_source, ref_source, run_log, offset, until, label=label)
    except (FileNotFoundError, ValueError) as exc:
        _fail(exc)
    path = out or hyp_dir / "eval.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    typer.echo(json.dumps(result, indent=2, ensure_ascii=False))
    typer.echo(f"Wrote {path}")
    typer.echo(markdown_table([result]))


@app.command("results-table")
def results_table_cmd(
    results: Annotated[list[Path], typer.Argument(help="eval.json files, one per row")],
) -> None:
    """Print a Markdown table from eval.json files, for the README."""
    from subpipe.evaluate import markdown_table

    rows = [json.loads(p.read_text(encoding="utf-8")) for p in results]
    typer.echo(markdown_table(rows))


@app.command("preview")
def preview_cmd(
    video: Annotated[Path, typer.Argument(help="The original video")],
    subtitles: Annotated[Path, typer.Argument(help="Subtitles to burn in (output.ar.srt)")],
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("out/preview.mp4"),
    start: Annotated[float, typer.Option(help="Start of the preview, in seconds")] = 0.0,
    duration: Annotated[
        float | None, typer.Option(help="Length in seconds (default 60; 0 = to the end)")
    ] = 60.0,
    font: Annotated[str | None, typer.Option(help="Font name for the subtitles")] = None,
    font_size: Annotated[int | None, typer.Option(help="Font size")] = None,
) -> None:
    """Render a short .mp4 with the subtitles burned in, to check them by eye."""
    from subpipe.preview import DEFAULT_FONT, DEFAULT_FONT_SIZE, burn_preview

    try:
        path = burn_preview(
            video,
            subtitles,
            out,
            start=start,
            duration=duration or None,
            font=font or DEFAULT_FONT,
            font_size=font_size or DEFAULT_FONT_SIZE,
        )
    except (AudioError, FileNotFoundError, ValueError) as exc:
        _fail(exc)
    typer.echo(f"Wrote {path}")


@app.command("ui")
def ui_cmd(
    host: Annotated[
        str, typer.Option(help="Address to listen on; 0.0.0.0 exposes it to the network")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 7860,
) -> None:
    """Start the web UI (needs the ui extra)."""
    try:
        from subpipe.web.app import serve
    except ImportError as exc:
        _fail(RuntimeError(f'{exc}. Install it with: pip install -e ".[ui]"'))
    typer.echo(f"Open http://{host}:{port} in your browser. Press Ctrl+C to stop.")
    serve(host, port)


if __name__ == "__main__":
    app()
