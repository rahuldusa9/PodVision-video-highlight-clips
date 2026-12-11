"""Pydantic request/response models for the Podcast Intelligence API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SubtitleStyleInput(BaseModel):
    font_name: str = ""
    font_size: int = Field(default=58, ge=24, le=120)
    primary_color: str = "&H00FFFFFF"
    outline_color: str = "&H00000000"
    position: str = Field(default="bottom", pattern="^(bottom|middle|top)$")
    max_words_per_cue: int = Field(default=7, ge=2, le=14)


class ClipEditRequest(BaseModel):
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.1)
    aspect_ratio: str = Field(default="9:16", pattern="^(9:16|1:1|16:9)$")
    reframing_mode: str = Field(default="smart_face", pattern="^(smart_face|active_speaker|group|center)$")
    burn_subtitles: bool = True
    subtitle_style: SubtitleStyleInput = Field(default_factory=SubtitleStyleInput)


class ReprocessRequest(BaseModel):
    use_llm: bool | None = None
    llm_model: str | None = None
    highlight_category: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=15)
    min_clip_sec: float | None = Field(default=None, ge=5.0, le=90.0)
    max_clip_sec: float | None = Field(default=None, ge=10.0, le=180.0)
    reframing_mode: str | None = Field(default=None, pattern="^(smart_face|active_speaker|group|center)$")
    aspect_ratio: str | None = Field(default=None, pattern="^(9:16|1:1|16:9)$")
    language_hint: str | None = None


class JobSummary(BaseModel):
    job_id: str
    filename: str
    status: str
    progress_pct: int
    stage_message: str
    created_at: str
    media: dict[str, Any] | None = None
    detected_language: str | None = None
    num_speakers: int | None = None
    processing_seconds: float | None = None
    error: str | None = None
