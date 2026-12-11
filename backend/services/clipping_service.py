"""Clipping service wrapping dynamic OpenCV face reframing, subtitles, and previewing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from backend.transcription.subtitle_renderer import SubtitleStyle
from backend.video.smart_reframing import (
    compute_or_load_crop_trajectory,
    render_annotated_preview_images,
)
from backend.video.video_renderer import render_dynamic_clip


def render_clip_with_smart_reframing(
    media_path: str | Path,
    output_path: str | Path,
    start_sec: float,
    end_sec: float,
    asr_segments: Sequence[dict[str, Any]] | None = None,
    aspect_ratio: str = "9:16",
    reframing_mode: str = "smart_face",
    burn_subtitles: bool = True,
    subtitle_style: SubtitleStyle | None = None,
    subtitle_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    diar_segments: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Render a clip with cached face tracking trajectory and multilingual ASS subtitles."""
    return render_dynamic_clip(
        media_path=media_path,
        output_path=output_path,
        start_sec=start_sec,
        end_sec=end_sec,
        asr_segments=asr_segments,
        aspect_ratio=aspect_ratio,
        reframing_mode=reframing_mode,
        burn_subtitles=burn_subtitles,
        subtitle_style=subtitle_style,
        subtitle_dir=subtitle_dir,
        cache_dir=cache_dir,
        diar_segments=diar_segments,
    )


def generate_crop_preview(
    media_path: str | Path,
    start_sec: float,
    end_sec: float,
    timestamp_sec: float,
    aspect_ratio: str = "9:16",
    reframing_mode: str = "smart_face",
    diar_segments: Sequence[dict[str, Any]] | None = None,
    cache_dir: str | Path | None = None,
) -> tuple[bytes, bytes, dict[str, Any]]:
    """Compute/load cached face trajectory and render annotated horizontal + vertical preview JPEGs."""
    traj = compute_or_load_crop_trajectory(
        media_path,
        start_sec=start_sec,
        end_sec=end_sec,
        aspect_ratio=aspect_ratio,
        reframing_mode=reframing_mode,
        diar_segments=diar_segments,
        cache_dir=cache_dir,
    )
    clamped_t = max(start_sec, min(float(timestamp_sec), max(start_sec, end_sec - 0.05)))
    horiz_jpg, vert_jpg, frame_meta = render_annotated_preview_images(media_path, traj, clamped_t)
    frame_meta["trajectory"] = traj.get("trajectory", [])
    frame_meta["speaker_face_binding"] = traj.get("speaker_face_binding", {})
    frame_meta["source_width"] = traj.get("source_width")
    frame_meta["source_height"] = traj.get("source_height")
    frame_meta["aspect_ratio"] = aspect_ratio
    frame_meta["reframing_mode"] = reframing_mode
    return horiz_jpg, vert_jpg, frame_meta
