"""Podcast processing orchestration service connecting ASR, Diarization, ML, Local LLM, and Video."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from backend.transcription.subtitle_renderer import SubtitleStyle
from engine.pipeline import process_podcast_pipeline


def run_podcast_processing(
    media_path: str | Path,
    work_dir: str | Path,
    top_k: int = 5,
    aspect_ratio: str = "9:16",
    reframing_mode: str = "smart_face",
    burn_subtitles: bool = True,
    subtitle_style: SubtitleStyle | None = None,
    language_hint: str | None = None,
    use_llm: bool = True,
    llm_model: str | None = None,
    highlight_category: str = "general",
    min_clip_sec: float = 15.0,
    max_clip_sec: float = 60.0,
    device: str = "cpu",
    progress_cb: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    """Execute end-to-end podcast processing with local LLM, ML ranking, and dynamic face reframing."""
    return process_podcast_pipeline(
        media_path=media_path,
        work_dir=work_dir,
        top_k=top_k,
        aspect_ratio=aspect_ratio,
        reframing_mode=reframing_mode,
        burn_subtitles=burn_subtitles,
        subtitle_style=subtitle_style,
        language_hint=language_hint,
        use_llm=use_llm,
        llm_model=llm_model,
        highlight_category=highlight_category,
        min_clip_sec=min_clip_sec,
        max_clip_sec=max_clip_sec,
        device=device,
        progress_cb=progress_cb,
    )
