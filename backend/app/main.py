"""FastAPI service for podcast upload, processing status, timeline, and clip editing."""

from __future__ import annotations

import base64
import json
import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse

from backend.app.config import settings
from backend.app.db import JobRepository
from backend.app.schemas import ClipEditRequest, ReprocessRequest
from backend.llm.highlight_analyzer import VALID_HIGHLIGHT_CATEGORIES
from backend.llm.ollama_client import OllamaClient
from backend.services.clipping_service import generate_crop_preview, render_clip_with_smart_reframing
from backend.services.processing_service import run_podcast_processing
from backend.transcription.subtitle_renderer import SubtitleStyle
from engine.subtitles import build_clip_cues, optionally_translate_cues, write_srt
from ml.config import PROJECT_ROOT

repo = JobRepository()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    yield
    repo.close()


app = FastAPI(title="Podcast Intelligence & Auto-Clipping Engine", version="0.1.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _run_job_background(job_id: str, source_path: Path, job_dir: Path, options: dict[str, Any]) -> None:
    try:
        repo.update_progress(job_id, "processing", 5, "Starting pipeline")

        def _cb(msg: str, pct: int) -> None:
            repo.update_progress(job_id, "processing", pct, msg)

        style = SubtitleStyle(
            position=str(options.get("subtitle_position", "bottom")),
            font_size=int(options.get("subtitle_font_size", 58)),
        )
        res = run_podcast_processing(
            media_path=source_path,
            work_dir=job_dir,
            top_k=int(options.get("top_k", 5)),
            aspect_ratio=str(options.get("aspect_ratio", "9:16")),
            reframing_mode=str(options.get("reframing_mode", "smart_face")),
            burn_subtitles=bool(options.get("burn_subtitles", True)),
            subtitle_style=style,
            language_hint=options.get("language_hint") or None,
            use_llm=bool(options.get("use_llm", True)),
            llm_model=options.get("llm_model") or None,
            highlight_category=str(options.get("highlight_category", "general")),
            min_clip_sec=float(options.get("min_clip_sec", 15.0)),
            max_clip_sec=float(options.get("max_clip_sec", 60.0)),
            device=settings.device,
            progress_cb=_cb,
        )
        repo.save_completed_result(job_id, res)
    except Exception as exc:  # noqa: BLE001
        repo.mark_failed(job_id, str(exc))


@app.get("/api/health")
def health() -> dict[str, Any]:
    llm = OllamaClient().status()
    return {
        "status": "ok",
        "mongodb_connected": repo.using_mongodb,
        "device": settings.device,
        "llm_available": llm["available"],
        "llm_model": llm["active_model"],
    }


@app.get("/api/llm/status")
def llm_status(model: str | None = None) -> dict[str, Any]:
    """Return local Ollama server status, installed models, and supported highlight categories."""
    st = OllamaClient().status(requested_model=model)
    st["categories"] = list(VALID_HIGHLIGHT_CATEGORIES)
    return st


@app.post("/api/jobs/upload")
async def upload_podcast(
    file: UploadFile = File(...),
    top_k: int = Form(5),
    aspect_ratio: str = Form("9:16"),
    reframing_mode: str = Form("smart_face"),
    burn_subtitles: bool = Form(True),
    language_hint: str = Form(""),
    subtitle_position: str = Form("bottom"),
    subtitle_font_size: int = Form(58),
    use_llm: bool = Form(True),
    llm_model: str = Form(""),
    highlight_category: str = Form("general"),
    min_clip_sec: float = Form(15.0),
    max_clip_sec: float = Form(60.0),
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    job_dir = settings.storage_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "podcast.mp4").name
    dest = job_dir / safe_name

    with dest.open("wb") as out_fh:
        shutil.copyfileobj(file.file, out_fh)

    options = {
        "top_k": top_k,
        "aspect_ratio": aspect_ratio,
        "reframing_mode": reframing_mode,
        "burn_subtitles": burn_subtitles,
        "language_hint": language_hint.strip() or None,
        "subtitle_position": subtitle_position,
        "subtitle_font_size": subtitle_font_size,
        "use_llm": use_llm,
        "llm_model": llm_model.strip() or None,
        "highlight_category": highlight_category.strip().lower() or "general",
        "min_clip_sec": float(min_clip_sec),
        "max_clip_sec": float(max(min_clip_sec + 5.0, max_clip_sec)),
    }
    job_doc = repo.create_job(job_id, safe_name, str(dest), options)
    worker = threading.Thread(
        target=_run_job_background,
        args=(job_id, dest, job_dir, options),
        daemon=True,
    )
    worker.start()
    return job_doc


@app.post("/api/jobs/{job_id}/reprocess")
def reprocess_job(job_id: str, body: ReprocessRequest | None = Body(default=None)) -> dict[str, Any]:
    job = repo.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    src = Path(job["source_path"])
    if not src.exists():
        raise HTTPException(status_code=404, detail="Source media file not found")
    opts = dict(job.get("options") or {})
    if body is not None:
        for k, v in body.model_dump(exclude_none=True).items():
            opts[k] = v
    repo.clear_job_outputs(job_id)
    repo.update_progress(job_id, "queued", 0, "Re-queued for LLM + ML context processing")
    worker = threading.Thread(
        target=_run_job_background,
        args=(job_id, src, src.parent, opts),
        daemon=True,
    )
    worker.start()
    return repo.get_job(job_id) or job


@app.get("/api/jobs")
def list_jobs() -> list[dict[str, Any]]:
    return repo.list_jobs()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = repo.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/jobs/{job_id}/transcript")
def get_transcript(job_id: str) -> list[dict[str, Any]]:
    if not repo.get_job(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    return repo.get_transcript(job_id)


@app.get("/api/jobs/{job_id}/timeline")
def get_timeline(job_id: str) -> list[dict[str, Any]]:
    if not repo.get_job(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    return repo.get_segments(job_id)


@app.get("/api/jobs/{job_id}/clips")
def get_clips(job_id: str) -> list[dict[str, Any]]:
    if not repo.get_job(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    return repo.get_clips(job_id)


@app.patch("/api/jobs/{job_id}/clips/{rank}")
def edit_and_rerender_clip(job_id: str, rank: int, body: ClipEditRequest) -> dict[str, Any]:
    job = repo.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if body.end_sec <= body.start_sec + 1.0:
        raise HTTPException(status_code=400, detail="end_sec must be at least 1.0s greater than start_sec")

    clips_dir = settings.storage_dir / job_id / "clips"
    out_file = clips_dir / f"clip_{rank:02d}.mp4"
    style = SubtitleStyle(
        font_name=body.subtitle_style.font_name,
        font_size=body.subtitle_style.font_size,
        primary_color=body.subtitle_style.primary_color,
        outline_color=body.subtitle_style.outline_color,
        position=body.subtitle_style.position,
        max_words_per_cue=body.subtitle_style.max_words_per_cue,
    )
    render_info = render_clip_with_smart_reframing(
        media_path=job["source_path"],
        output_path=out_file,
        start_sec=body.start_sec,
        end_sec=body.end_sec,
        asr_segments=repo.get_transcript(job_id),
        aspect_ratio=body.aspect_ratio,
        reframing_mode=body.reframing_mode,
        burn_subtitles=body.burn_subtitles,
        subtitle_style=style,
        subtitle_dir=clips_dir,
        cache_dir=settings.storage_dir / job_id / "reframe_cache",
        diar_segments=repo.get_transcript(job_id),
    )
    updated = repo.update_clip(job_id, rank, render_info)
    if not updated:
        raise HTTPException(status_code=404, detail="Clip rank not found")
    return updated


@app.get("/api/jobs/{job_id}/clips/{rank}/preview")
def preview_clip_reframing(
    job_id: str,
    rank: int,
    t: float | None = None,
    aspect_ratio: str = "9:16",
    reframing_mode: str = "smart_face",
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> dict[str, Any]:
    """Return annotated horizontal frame, vertical cropped preview, and cached trajectory."""
    job = repo.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    clips = repo.get_clips(job_id)
    clip = next((c for c in clips if int(c["rank"]) == int(rank)), None)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")

    s = float(start_sec if start_sec is not None else clip["start_sec"])
    e = float(end_sec if end_sec is not None else clip["end_sec"])
    ts = float(t if t is not None else 0.5 * (s + e))
    try:
        horiz_jpg, vert_jpg, meta = generate_crop_preview(
            media_path=job["source_path"],
            start_sec=s,
            end_sec=e,
            timestamp_sec=ts,
            aspect_ratio=aspect_ratio,
            reframing_mode=reframing_mode,
            diar_segments=repo.get_transcript(job_id),
            cache_dir=settings.storage_dir / job_id / "reframe_cache",
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    meta["horizontal_jpeg_b64"] = base64.b64encode(horiz_jpg).decode("ascii")
    meta["vertical_jpeg_b64"] = base64.b64encode(vert_jpg).decode("ascii")
    return meta


@app.get("/api/jobs/{job_id}/clips/{rank}/video")
def download_clip_video(job_id: str, rank: int) -> FileResponse:
    clips = repo.get_clips(job_id)
    clip = next((c for c in clips if int(c["rank"]) == int(rank)), None)
    if not clip or not Path(clip["clip_path"]).exists():
        raise HTTPException(status_code=404, detail="Clip video not found")
    return FileResponse(clip["clip_path"], media_type="video/mp4", filename=f"{job_id}_clip_{rank:02d}.mp4")


@app.get("/api/jobs/{job_id}/clips/{rank}/subtitles")
def download_clip_subtitles(job_id: str, rank: int, translate_to: str | None = None) -> PlainTextResponse:
    clips = repo.get_clips(job_id)
    clip = next((c for c in clips if int(c["rank"]) == int(rank)), None)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")
    transcript = repo.get_transcript(job_id)
    cues = build_clip_cues(transcript, clip_start=float(clip["start_sec"]), clip_end=float(clip["end_sec"]))
    if translate_to:
        cues = optionally_translate_cues(cues, target_lang=translate_to, device=settings.device)
        srt_tmp = settings.storage_dir / job_id / "clips" / f"clip_{rank:02d}_{translate_to}.srt"
        write_srt(cues, srt_tmp)
        return PlainTextResponse(srt_tmp.read_text(encoding="utf-8"), media_type="text/plain; charset=utf-8")

    srt_path = clip.get("srt_path")
    if srt_path and Path(srt_path).exists():
        return PlainTextResponse(Path(srt_path).read_text(encoding="utf-8"), media_type="text/plain; charset=utf-8")
    srt_tmp = settings.storage_dir / job_id / "clips" / f"clip_{rank:02d}.srt"
    write_srt(cues, srt_tmp)
    return PlainTextResponse(srt_tmp.read_text(encoding="utf-8"), media_type="text/plain; charset=utf-8")


@app.get("/api/research/metrics")
def get_research_metrics() -> dict[str, Any]:
    """Expose real evaluation artifacts generated by ML pipelines."""
    docs_dir = PROJECT_ROOT / "docs"
    payload: dict[str, Any] = {}
    for key, fname in [
        ("dataset_audit", "dataset_audit.json"),
        ("asr_fleurs", "asr_fleurs_eval.json"),
        ("diarization_ami", "diarization_ami_eval.json"),
        ("meld_emotion", "meld_emotion_eval.json"),
        ("highlight_experiments", "highlight_experiments.json"),
    ]:
        p = docs_dir / fname
        if p.exists():
            payload[key] = json.loads(p.read_text(encoding="utf-8"))
    return payload
