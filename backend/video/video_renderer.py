"""Streaming OpenCV cropper + FFmpeg video/audio/subtitle encoder."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Sequence

import cv2

from backend.transcription.subtitle_renderer import SubtitleStyle, get_fonts_dir, write_ass, write_srt
from backend.transcription.subtitle_segmenter import segment_subtitles
from backend.video.smart_reframing import compute_or_load_crop_trajectory, interpolate_crop_at
from backend.video.video_reader import VideoReader
from engine.media_probe import MediaInfo, probe_media, validate_clip_boundaries


def _escape_ffmpeg_filter_path(path: Path) -> str:
    s = str(path.resolve()).replace("\\", "/")
    return s.replace(":", "\\:")


def render_dynamic_clip(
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
    sample_interval_sec: float = 0.5,
) -> dict[str, Any]:
    """Stream cropped frames via OpenCV into FFmpeg with synced original audio & Telugu-safe ASS subtitles."""
    src = Path(media_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    info: MediaInfo = probe_media(src)
    s_valid, e_valid = validate_clip_boundaries(
        start_sec,
        end_sec,
        media_duration_sec=info.duration_sec,
        min_duration_sec=2.0,
        max_duration_sec=180.0,
    )
    clip_dur = round(e_valid - s_valid, 3)

    if aspect_ratio == "9:16":
        out_w, out_h = 1080, 1920
    elif aspect_ratio == "1:1":
        out_w, out_h = 1080, 1080
    else:
        out_w, out_h = 1920, 1080

    sub_base = Path(subtitle_dir) if subtitle_dir else out.parent
    srt_path: Path | None = None
    ass_path: Path | None = None
    cues: list[dict[str, Any]] = []
    if asr_segments:
        cues = segment_subtitles(
            asr_segments,
            clip_start=s_valid,
            clip_end=e_valid,
            max_words_per_cue=(subtitle_style.max_words_per_cue if subtitle_style else 7),
        )
        if cues:
            srt_path = write_srt(cues, sub_base / f"{out.stem}.srt")
            ass_path = write_ass(
                cues,
                sub_base / f"{out.stem}.ass",
                style=subtitle_style,
                play_res_x=out_w,
                play_res_y=out_h,
            )

    fonts_dir = get_fonts_dir()
    ass_filter = ""
    if burn_subtitles and ass_path is not None:
        esc_ass = _escape_ffmpeg_filter_path(ass_path)
        if fonts_dir is not None:
            ass_filter = f"ass='{esc_ass}':fontsdir='{_escape_ffmpeg_filter_path(fonts_dir)}'"
        else:
            ass_filter = f"ass='{esc_ass}'"

    trajectory_data: dict[str, Any] | None = None
    if info.has_video and info.width > 0 and info.height > 0:
        trajectory_data = compute_or_load_crop_trajectory(
            src,
            start_sec=s_valid,
            end_sec=e_valid,
            aspect_ratio=aspect_ratio,
            reframing_mode=reframing_mode,
            sample_interval_sec=sample_interval_sec,
            diar_segments=diar_segments or asr_segments,
            cache_dir=cache_dir or (out.parent / "reframe_cache"),
        )
        traj = trajectory_data["trajectory"]
        reader = VideoReader(src)
        fps = reader.meta.fps
        src_w, src_h = reader.meta.width, reader.meta.height

        vf_pipe = ass_filter if ass_filter else "null"
        cmd = [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{out_w}x{out_h}",
            "-r", f"{fps:.4f}",
            "-i", "pipe:0",
            "-ss", f"{s_valid:.3f}",
            "-t", f"{clip_dur:.3f}",
            "-i", str(src),
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-vf", vf_pipe,
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            str(out),
        ]
        # Redirect FFmpeg logs to a temp file rather than PIPE to prevent OS pipe deadlock while streaming rawvideo stdin
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w+b", suffix=".log", delete=True) as log_fh:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_fh)
            try:
                assert proc.stdin is not None
                for _rel_idx, ts, frame in reader.iter_frames(start_sec=s_valid, end_sec=e_valid, stride=1):
                    cx, cy, cw, ch = interpolate_crop_at(traj, ts)
                    cx = max(0, min(cx, max(0, src_w - cw)))
                    cy = max(0, min(cy, max(0, src_h - ch)))
                    patch = frame[cy : cy + ch, cx : cx + cw]
                    if patch.shape[1] != out_w or patch.shape[0] != out_h:
                        resized = cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_AREA if cw > out_w else cv2.INTER_LINEAR)
                    else:
                        resized = patch
                    proc.stdin.write(resized.tobytes())
                proc.stdin.close()
            except BrokenPipeError:
                pass
            rc = proc.wait()
            if rc != 0:
                log_fh.seek(0)
                err_txt = log_fh.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"FFmpeg dynamic render failed: {err_txt[-600:]}")
    else:
        vf = ass_filter if ass_filter else "null"
        cmd = [
            "ffmpeg",
            "-y",
            "-f", "lavfi",
            "-i", f"color=c=#111827:s={out_w}x{out_h}:r=30:d={clip_dur:.3f}",
            "-ss", f"{s_valid:.3f}",
            "-t", f"{clip_dur:.3f}",
            "-i", str(src),
            "-vf", vf,
            "-shortest",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            str(out),
        ]
        res_proc = subprocess.run(cmd, capture_output=True, text=True)
        if res_proc.returncode != 0:
            raise RuntimeError(f"FFmpeg audio-only render failed: {res_proc.stderr[-600:]}")

    rendered_info = probe_media(out)
    faces_detected_frames = sum(1 for s in (trajectory_data.get("samples") or []) if len(s.get("tracks") or []) > 0) if trajectory_data else 0
    return {
        "clip_path": str(out),
        "srt_path": str(srt_path) if srt_path else None,
        "ass_path": str(ass_path) if ass_path else None,
        "start_sec": s_valid,
        "end_sec": e_valid,
        "duration_sec": round(rendered_info.duration_sec, 3),
        "width": rendered_info.width,
        "height": rendered_info.height,
        "aspect_ratio": aspect_ratio,
        "reframing_mode": reframing_mode,
        "faces_detected_samples": faces_detected_frames,
        "trajectory_keyframes": trajectory_data.get("trajectory", [])[:60] if trajectory_data else [],
        "speaker_face_binding": trajectory_data.get("speaker_face_binding", {}) if trajectory_data else {},
        "subtitle_cues_count": len(cues),
    }
