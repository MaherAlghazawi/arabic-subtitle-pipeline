"""Gradio web UI: upload a video, get the Arabic draft, the review report and a
burned-in preview.

API keys are read from the environment or .env, never typed into the page.
The server listens on 127.0.0.1 unless told otherwise.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from subpipe.config import Settings
from subpipe.models import RULE_FLAGS
from subpipe.report import ranked, risk

PROVIDERS = ["anthropic", "openai", "ollama"]
WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3"]
REVIEW_HEADERS = ["#", "Start", "Risk", "Flags", "Source", "Arabic draft", "Notes"]


def _ts(seconds: float) -> str:
    m, s = divmod(seconds, 60)
    return f"{int(m):02d}:{s:06.3f}"


def review_rows(subs, limit: int = 200) -> list[list]:
    rows = []
    for s in ranked(subs)[:limit]:
        rows.append(
            [
                s.index,
                _ts(s.start),
                risk(s),
                ", ".join(sorted(set(s.flags))),
                s.source_text,
                s.text.replace("‏", ""),
                " | ".join(s.notes),
            ]
        )
    return rows


def summary_markdown(log: dict) -> str:
    rules = sum(v for k, v in log.get("flag_counts", {}).items() if k in RULE_FLAGS)
    cost = log.get("cost_usd")
    lines = [
        f"**{log['subtitles']} subtitles** from {log.get('translation_units')} translation units",
        f"- Translation: `{log['provider']}` / `{log['model']}`"
        + (" (privacy mode)" if log.get("local_mode") else ""),
        f"- Alignment: {log.get('alignment') or 'n/a'}",
        f"- Processing time: {log['total_s']:.1f} s"
        + (
            f" (real-time factor {log['real_time_factor']:.2f})"
            if log.get("real_time_factor") is not None
            else ""
        ),
        f"- Tokens: {log['tokens']['input_tokens']} in / {log['tokens']['output_tokens']} out"
        + (f", cost about ${cost:.4f} at list price" if cost is not None else ""),
        f"- Rule flags: {rules}; all flags: {json.dumps(log.get('flag_counts', {}))}",
    ]
    return "\n".join(lines)


def run_job(
    video: str | None,
    provider: str,
    model: str,
    whisper_model: str,
    glossary: str | None,
    align: bool,
    local: bool,
    make_preview: bool,
    preview_seconds: float,
    work_dir: Path | None = None,
):
    """The UI's single action. Returns values for the output components."""
    from subpipe.pipeline import run as run_pipeline

    if not video:
        raise ValueError("Upload a video or audio file first.")
    out = Path(work_dir or tempfile.mkdtemp(prefix="subpipe-"))
    settings = Settings(
        whisper_model=whisper_model,
        glossary=Path(glossary) if glossary else None,
        align=align,
        local=local,
    )
    chosen = "ollama" if local else provider
    if model.strip():
        settings = settings.model_copy(update={f"{chosen}_model": model.strip()})
    result = run_pipeline(Path(video), out, settings, chosen)
    log = json.loads(result.log_path.read_text(encoding="utf-8"))
    preview = None
    if make_preview:
        from subpipe.preview import burn_preview

        preview = str(
            burn_preview(
                Path(video), result.srt_path, out / "preview.mp4", duration=preview_seconds
            )
        )
    files = [
        str(p) for p in (result.srt_path, result.report_csv, result.report_md, result.log_path)
    ]
    if result.source_srt_path:
        files.insert(1, str(result.source_srt_path))
    return summary_markdown(log), review_rows(result.subtitles), files, preview


def build_app():
    # No usage analytics: the page may handle unreleased material.
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio as gr

    def on_run(*args):
        try:
            return run_job(*args)
        except Exception as exc:  # shown to the user in the page
            raise gr.Error(str(exc)) from exc

    with gr.Blocks(title="Arabic subtitle draft") as app:
        gr.Markdown(
            "# Arabic subtitle draft\n"
            "English speech in, a timed Arabic `.srt` out, with a review report that "
            "puts the riskiest lines first. A first draft for a translator, not a "
            "finished subtitle. API keys come from the server's environment or `.env`."
        )
        with gr.Row():
            with gr.Column():
                video = gr.File(
                    label="Video or audio", file_types=["video", "audio"], type="filepath"
                )
                provider = gr.Dropdown(PROVIDERS, value="anthropic", label="Translation provider")
                model = gr.Textbox(label="Model (empty = default for the provider)")
                whisper_model = gr.Dropdown(
                    WHISPER_MODELS, value="small", label="Whisper model (larger = slower)"
                )
                glossary = gr.File(
                    label="Glossary CSV (source,target,note)", file_types=[".csv"], type="filepath"
                )
                align = gr.Checkbox(value=True, label="WhisperX alignment (needs the align extra)")
                local = gr.Checkbox(
                    value=False, label="Privacy mode: no network, Ollama on this machine"
                )
                make_preview = gr.Checkbox(value=True, label="Burned-in preview")
                preview_seconds = gr.Slider(10, 300, value=60, step=10, label="Preview length (s)")
                run_btn = gr.Button("Create Arabic draft", variant="primary")
            with gr.Column():
                summary = gr.Markdown()
                preview = gr.Video(label="Preview")
                files = gr.File(label="Downloads", file_count="multiple")
        review = gr.Dataframe(
            headers=REVIEW_HEADERS, label="Review report (riskiest first)", wrap=True
        )
        run_btn.click(
            on_run,
            inputs=[
                video,
                provider,
                model,
                whisper_model,
                glossary,
                align,
                local,
                make_preview,
                preview_seconds,
            ],
            outputs=[summary, review, files, preview],
        )
    return app


def launch(host: str = "127.0.0.1", port: int = 7860, **kwargs):
    app = build_app()
    app.launch(server_name=host, server_port=port, footer_links=[], **kwargs)
    return app
