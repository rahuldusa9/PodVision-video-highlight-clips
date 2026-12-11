"""Compatibility adapter delegating video rendering to backend.video smart reframing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from backend.video.face_detector import YuNetFaceDetector
from backend.video.video_reader import VideoReader
from backend.video.video_renderer import render_dynamic_clip
from engine.subtitles import SubtitleStyle


def estimate_speaker_crop_center_x(
    video_path: str | Path,
    start_sec: float,
    end_sec: float,
    sample_fps: float = 2.0,
) -> float:
    """Sample frames with YuNet and return median normalized face x-center."""
    reader = VideoReader(video_path)
    src_w = max(reader.meta.width, 1)
    detector = YuNetFaceDetector()
    stride = max(1, int(round(reader.meta.fps / max(sample_fps, 0.5))))
    centers: list[float] = []
    for _idx, _ts, frame in reader.iter_frames(start_sec=start_sec, end_sec=end_sec, stride=stride):
        dets = detector.detect(frame)
        if dets:
            centers.append(float(np.clip(dets[0].center_x / src_w, 0.1, 0.9)))
    return float(np.median(centers)) if centers else 0.5


def render_clip(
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
    """Render a validated, dynamically face-reframed, subtitled MP4 clip."""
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
