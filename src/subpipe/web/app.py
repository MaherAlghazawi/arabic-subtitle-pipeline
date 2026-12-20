"""Web app: a FastAPI backend with a hand-built Arabic (RTL) page.

Jobs run one at a time in a background thread. Uploads and outputs live in a
temporary folder per job. API keys come from the server's environment or .env;
the page never sees them, it only learns whether a key is present.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import mimetypes
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from subpipe.arabic import RLM, add_rlm, arabic_punctuation
from subpipe.config import Settings, has_key
from subpipe.models import RULE_FLAGS, Flag, Subtitle
from subpipe.report import ranked, risk
from subpipe.segment import SegmentationRules, check_rules

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
mimetypes.add_type("font/woff2", ".woff2")  # missing from the Windows registry
PROVIDERS = ["anthropic", "openai", "ollama"]
WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3"]
DOWNLOADS = {
    "output.ar.srt": "text/plain; charset=utf-8",
    "source.en.srt": "text/plain; charset=utf-8",
    "review_report.csv": "text/csv; charset=utf-8",
    "review_report.md": "text/markdown; charset=utf-8",
    "run_log.json": "application/json",
    "preview.mp4": "video/mp4",
}
MEDIA_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".mp3", ".wav", ".m4a", ".flac"}


@dataclass
class Job:
    id: str
    dir: Path
    video: Path
    name: str
    status: str = "queued"  # queued, running, done, error
    stage: str | None = None
    error: str | None = None
    summary: dict | None = None
    rows: list[dict] = field(default_factory=list)
    subs: list[Subtitle] = field(default_factory=list)
    rules: SegmentationRules | None = None
    edited: set[int] = field(default_factory=set)
    reviewed: set[int] = field(default_factory=set)
    created: float = field(default_factory=time.time)

    def public(self) -> dict:
        files = [n for n in DOWNLOADS if (self.dir / n).exists()]
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "stage": self.stage,
            "error": self.error,
            "summary": self.summary,
            "rows": self.rows,
            "files": files,
        }


def summarize(log_data: dict, subs) -> dict:
    flagged = sum(1 for s in subs if s.flags)
    rule = sum(1 for s in subs if any(f in RULE_FLAGS for f in s.flags))
    return {
        "subtitles": log_data["subtitles"],
        "flagged": flagged,
        "rule_violations": rule,
        "flag_counts": log_data.get("flag_counts", {}),
        "provider": log_data["provider"],
        "model": log_data["model"],
        "local_mode": log_data.get("local_mode", False),
        "alignment": log_data.get("alignment"),
        "media_duration_s": log_data.get("media_duration_s"),
        "total_s": log_data.get("total_s"),
        "real_time_factor": log_data.get("real_time_factor"),
        "cost_usd": log_data.get("cost_usd"),
        "tokens": log_data.get("tokens"),
    }


# Flags about meaning. A reviewer who edits a line, or marks it reviewed, has dealt
# with them; layout and timing flags are checked again instead.
MEANING_FLAGS = {Flag.LOW_ASR_CONFIDENCE, Flag.LLM_UNCERTAIN, Flag.GLOSSARY_MISS}


def review_row(s, edited: set[int] = frozenset(), reviewed: set[int] = frozenset()) -> dict:
    return {
        "index": s.index,
        "start": round(s.start, 3),
        "end": round(s.end, 3),
        "risk": risk(s),
        "flags": sorted({str(f) for f in s.flags}),
        "source": s.source_text,
        "translation": s.text.replace(RLM, ""),
        "notes": s.notes,
        "edited": s.index in edited,
        "reviewed": s.index in reviewed,
    }


def review_rows(subs, edited: set[int] = frozenset(), reviewed: set[int] = frozenset()):
    return [review_row(s, edited, reviewed) for s in ranked(subs)]


def ollama_running(host: str, timeout: float = 0.5) -> bool:
    """True when an Ollama server answers at host. Ollama needs no key, so this is
    what "ready" means for it."""
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(host.rstrip("/") + "/api/tags", timeout=timeout) as r:
            return r.status == 200
    except (OSError, ValueError):
        return False


MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
}


def srt_to_vtt(text: str) -> str:
    """WebVTT for the page's player: same cues, a header, and dots in the times."""
    import re

    body = re.sub(r"(\d{2}:\d{2}:\d{2}),(\d{3})", r"\1.\2", text.replace("\r\n", "\n"))
    return "WEBVTT\n\n" + body.lstrip("\ufeff")


class SubtitleEdit(BaseModel):
    text: str | None = Field(None, max_length=500)
    reviewed: bool | None = None


class PreviewRequest(BaseModel):
    start: float = Field(0.0, ge=0)
    duration: float = Field(60.0, gt=0, le=600)


def create_app(work_root: Path | None = None) -> FastAPI:
    root = Path(work_root or tempfile.mkdtemp(prefix="subpipe-web-"))
    root.mkdir(parents=True, exist_ok=True)
    jobs: dict[str, Job] = {}
    lock = threading.Lock()
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="subpipe-job")

    app = FastAPI(title="Arabic subtitle draft", docs_url=None, redoc_url=None)

    @app.get("/api/meta")
    def meta() -> dict:
        from subpipe import __version__

        return {"version": __version__}

    def run(job: Job, settings: Settings, provider: str) -> None:
        from subpipe.pipeline import run as run_pipeline

        def on_stage(stage: str) -> None:
            job.stage = stage

        job.status = "running"
        try:
            result = run_pipeline(job.video, job.dir, settings, provider, on_stage=on_stage)
            log_data = json.loads(result.log_path.read_text(encoding="utf-8"))
            job.subs = result.subtitles
            job.rules = settings.rules()
            job.summary = summarize(log_data, result.subtitles)
            job.rows = review_rows(result.subtitles)
            job.status = "done"
            job.stage = None
        except Exception as exc:  # reported to the page
            log.exception("job %s failed", job.id)
            job.error = str(exc) or exc.__class__.__name__
            job.status = "error"

    def get_job(job_id: str) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "لا توجد مهمة بهذا الرقم.")
        return job

    @app.get("/api/config")
    def config() -> dict:
        s = Settings()
        return {
            "providers": [
                {
                    "id": p,
                    "model": s.model_for(p) if p != "openai" else s.openai_model,
                    "ready": ollama_running(s.ollama_host) if p == "ollama" else has_key(p),
                }
                for p in PROVIDERS
            ],
            "default_provider": s.provider,
            "whisper_models": WHISPER_MODELS,
            "whisper_model": s.whisper_model,
            "align_available": importlib.util.find_spec("whisperx") is not None,
            "rules": s.rules().model_dump(),
        }

    @app.post("/api/jobs")
    def create_job(
        video: Annotated[UploadFile, File()],
        provider: Annotated[str, Form()] = "anthropic",
        model: Annotated[str, Form()] = "",
        whisper_model: Annotated[str, Form()] = "small",
        align: Annotated[bool, Form()] = True,
        local: Annotated[bool, Form()] = False,
        char_budget: Annotated[bool, Form()] = False,
        glossary: Annotated[UploadFile | None, File()] = None,
    ) -> dict:
        suffix = Path(video.filename or "").suffix.lower()
        if suffix not in MEDIA_SUFFIXES:
            raise HTTPException(400, "هذا النوع من الملفات غير مدعوم. ارفع فيديو أو ملفًا صوتيًا.")
        if provider not in PROVIDERS:
            raise HTTPException(400, "مزوّد الترجمة غير معروف.")
        if whisper_model not in WHISPER_MODELS:
            raise HTTPException(400, "نموذج Whisper غير معروف.")
        chosen = "ollama" if local else provider
        if not has_key(chosen):
            raise HTTPException(
                400,
                f"لا يوجد مفتاح API لـ {chosen}. أضفه إلى ملف .env على الخادم ثم أعد تشغيله.",
            )
        job_id = uuid.uuid4().hex[:12]
        job_dir = root / job_id
        job_dir.mkdir()
        video_path = job_dir / f"input{suffix}"
        with video_path.open("wb") as f:
            shutil.copyfileobj(video.file, f)
        glossary_path = None
        if glossary is not None and glossary.filename:
            glossary_path = job_dir / "glossary.csv"
            with glossary_path.open("wb") as f:
                shutil.copyfileobj(glossary.file, f)
        settings = Settings(
            whisper_model=whisper_model,
            glossary=glossary_path,
            align=align,
            local=local,
            char_budget=char_budget,
        )
        if model.strip():
            settings = settings.model_copy(update={f"{chosen}_model": model.strip()})
        job = Job(job_id, job_dir, video_path, Path(video.filename or "video").name)
        with lock:
            jobs[job_id] = job
        worker.submit(run, job, settings, chosen)
        return job.public()

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict:
        data = get_job(job_id).public()
        if data["status"] in ("queued", "running"):
            data["rows"] = []
        return data

    @app.patch("/api/jobs/{job_id}/subtitles/{index}")
    def edit_subtitle(job_id: str, index: int, edit: SubtitleEdit) -> dict:
        """Save a reviewer's change to one line and rewrite the .srt and reports."""
        from subpipe import report
        from subpipe.srt_io import write_subtitles

        job = get_job(job_id)
        if job.status != "done":
            raise HTTPException(409, "انتظر حتى تنتهي الترجمة.")
        pos = next((i for i, s in enumerate(job.subs) if s.index == index), None)
        if pos is None:
            raise HTTPException(404, "لا يوجد سطر بهذا الرقم.")
        sub = job.subs[pos]
        rules = job.rules or SegmentationRules()
        with lock:
            if edit.text is not None:
                lines = [ln.replace(RLM, "").strip() for ln in edit.text.splitlines()]
                lines = [arabic_punctuation(ln) for ln in lines if ln]
                if not lines:
                    raise HTTPException(400, "السطر فارغ. اكتب الترجمة أو تراجع عن التعديل.")
                if rules.insert_rlm:
                    lines = [add_rlm(ln) for ln in lines]
                sub.lines = lines
                job.edited.add(index)
            if edit.text is not None or edit.reviewed:
                job.reviewed.add(index)
                sub.flags = [f for f in sub.flags if f not in MEANING_FLAGS]
            elif edit.reviewed is False:
                job.reviewed.discard(index)
            nxt = job.subs[pos + 1] if pos + 1 < len(job.subs) else None
            sub.flags = [f for f in sub.flags if f not in RULE_FLAGS]
            sub.flags += check_rules(sub, nxt, rules)
            write_subtitles(job.subs, job.dir / "output.ar.srt")
            report.write_markdown(job.subs, job.dir / "review_report.md")
            report.write_csv(job.subs, job.dir / "review_report.csv")
            job.rows = review_rows(job.subs, job.edited, job.reviewed)
            if job.summary is not None:
                job.summary["flagged"] = sum(1 for s in job.subs if s.flags)
                job.summary["edited"] = len(job.edited)
        return {
            "row": review_row(sub, job.edited, job.reviewed),
            "flagged": job.summary["flagged"] if job.summary else None,
            "edited": len(job.edited),
        }

    @app.post("/api/jobs/{job_id}/preview")
    def make_preview(job_id: str, req: PreviewRequest) -> dict:
        from subpipe.audio import AudioError
        from subpipe.preview import burn_preview

        job = get_job(job_id)
        if job.status != "done":
            raise HTTPException(409, "انتظر حتى تنتهي الترجمة.")
        try:
            burn_preview(
                job.video,
                job.dir / "output.ar.srt",
                job.dir / "preview.mp4",
                start=req.start,
                duration=req.duration,
            )
        except (AudioError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"url": f"/api/jobs/{job_id}/files/preview.mp4?t={int(time.time())}"}

    @app.get("/api/jobs/{job_id}/files/{name}")
    def download(job_id: str, name: str) -> FileResponse:
        job = get_job(job_id)
        if name not in DOWNLOADS or not (job.dir / name).exists():
            raise HTTPException(404, "الملف غير موجود.")
        stem = Path(job.name).stem
        filename = name if name == "preview.mp4" else f"{stem}.{name}"
        return FileResponse(
            job.dir / name,
            media_type=DOWNLOADS[name],
            filename=filename,
            content_disposition_type="inline" if name == "preview.mp4" else "attachment",
        )

    @app.get("/api/jobs/{job_id}/media")
    def media(job_id: str) -> FileResponse:
        job = get_job(job_id)
        return FileResponse(
            job.video,
            media_type=MEDIA_TYPES.get(job.video.suffix.lower(), "application/octet-stream"),
            content_disposition_type="inline",
        )

    @app.get("/api/jobs/{job_id}/subtitles.vtt")
    def subtitles_vtt(job_id: str) -> Response:
        job = get_job(job_id)
        path = job.dir / "output.ar.srt"
        if not path.exists():
            raise HTTPException(404, "الترجمة غير جاهزة بعد.")
        return Response(
            srt_to_vtt(path.read_text(encoding="utf-8")),
            media_type="text/vtt; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def serve(host: str = "127.0.0.1", port: int = 7860) -> None:
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port, log_level="warning")
