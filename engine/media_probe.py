"""FFmpeg media probing, audio extraction, and timestamp boundary validation."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MediaInfo:
    """Validated properties of an input podcast video or audio file."""

    path: Path
    duration_sec: float
    width: int
    height: int
    fps: float
    has_video: bool
    has_audio: bool


def probe_media(media_path: str | Path) -> MediaInfo:
    """Inspect duration, resolution, FPS, and streams using ffprobe."""
    path = Path(media_path)
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)

    duration = float(data.get("format", {}).get("duration", 0.0))
    width, height, fps = 0, 0, 30.0
    has_video, has_audio = False, False

    for stream in data.get("streams", []):
        codec_type = stream.get("codec_type")
        if codec_type == "video" and not has_video:
            has_video = True
            width = int(stream.get("width", 0))
            height = int(stream.get("height", 0))
            rate_str = stream.get("r_frame_rate", "30/1")
            if "/" in rate_str:
                num, den = rate_str.split("/", 1)
                fps = float(num) / max(float(den), 1.0)
            else:
                fps = float(rate_str)
            if duration <= 0.0 and stream.get("duration"):
                duration = float(stream["duration"])
        elif codec_type == "audio":
            has_audio = True
            if duration <= 0.0 and stream.get("duration"):
                duration = float(stream["duration"])

    if duration <= 0.0:
        raise ValueError(f"Invalid or zero media duration for {path}")

    return MediaInfo(
        path=path,
        duration_sec=duration,
        width=width,
        height=height,
        fps=fps,
        has_video=has_video,
        has_audio=has_audio,
    )


def extract_audio_wav(
    media_path: str | Path,
    output_wav: str | Path,
    sample_rate: int = 16000,
) -> Path:
    """Extract mono 16 kHz PCM WAV using FFmpeg for ASR, diarization, and audio features."""
    src = Path(media_path)
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {proc.stderr[-500:]}")
    return dst


def validate_clip_boundaries(
    start_sec: float,
    end_sec: float,
    media_duration_sec: float,
    min_duration_sec: float = 5.0,
    max_duration_sec: float = 90.0,
) -> tuple[float, float]:
    """Never trust predicted timestamps blindly: clamp & enforce valid duration against media."""
    if media_duration_sec <= 0.0:
        raise ValueError(f"Media duration must be positive, got {media_duration_sec}")

    s = max(0.0, min(float(start_sec), media_duration_sec - 0.1))
    e = max(s + 0.1, min(float(end_sec), media_duration_sec))

    if (e - s) > max_duration_sec:
        e = min(media_duration_sec, s + max_duration_sec)
    if (e - s) < min_duration_sec:
        needed = min_duration_sec - (e - s)
        expand_after = min(needed, media_duration_sec - e)
        e += expand_after
        remaining = min_duration_sec - (e - s)
        if remaining > 0:
            s = max(0.0, s - remaining)

    if e <= s:
        raise ValueError(f"Unable to construct valid clip range for duration={media_duration_sec}")
    return round(s, 3), round(e, 3)
