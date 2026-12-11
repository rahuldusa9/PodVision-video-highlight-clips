"""Stage 4 tests: boundary validation, thought segmentation, subtitles, and FFmpeg 9:16 render."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from engine.boundary_optimizer import (
    build_thought_segments,
    optimize_clip_boundaries,
    select_non_overlapping_top_clips,
)
from engine.media_probe import probe_media, validate_clip_boundaries
from engine.subtitles import SubtitleStyle, build_clip_cues, write_ass, write_srt
from engine.video_editor import render_clip


def test_validate_clip_boundaries_clamps_to_media() -> None:
    s, e = validate_clip_boundaries(-5.0, 45.0, media_duration_sec=20.0, min_duration_sec=5.0, max_duration_sec=30.0)
    assert s == 0.0
    assert e == 20.0

    s2, e2 = validate_clip_boundaries(18.0, 19.0, media_duration_sec=20.0, min_duration_sec=5.0, max_duration_sec=30.0)
    assert e2 - s2 >= 5.0
    assert e2 <= 20.0


def test_boundary_optimizer_and_selection() -> None:
    utterances = [
        {"segment_idx": 0, "start": 0.0, "end": 6.0, "text": "Why did we build this?", "speaker_id": "SPEAKER_00", "language": "en"},
        {"segment_idx": 1, "start": 6.2, "end": 14.0, "text": "Because latency was too high.", "speaker_id": "SPEAKER_01", "language": "en"},
        {"segment_idx": 2, "start": 15.5, "end": 23.0, "text": "That changed everything.", "speaker_id": "SPEAKER_01", "language": "en"},
    ]
    thoughts = build_thought_segments(utterances, target_min_sec=10.0, target_max_sec=20.0)
    assert len(thoughts) >= 1

    rms = np.ones(1000, dtype=np.float32) * 0.2
    rms[450] = 0.001  # valley at 450 * 0.032 = 14.4s
    opt = optimize_clip_boundaries(5.5, 14.2, utterances, rms, 0.032, media_duration_sec=30.0, min_clip_sec=10.0)
    assert 0.0 <= opt["start_sec"] < opt["end_sec"] <= 30.0

    scored = [
        {"segment_idx": 0, "start": 1.0, "end": 15.0, "highlight_score": 0.92, "text": "A"},
        {"segment_idx": 1, "start": 2.0, "end": 16.0, "highlight_score": 0.85, "text": "Overlap"},
        {"segment_idx": 2, "start": 18.0, "end": 29.0, "highlight_score": 0.78, "text": "B"},
    ]
    picks = select_non_overlapping_top_clips(scored, utterances, media_duration_sec=30.0, top_k=2, min_clip_sec=8.0)
    assert len(picks) == 2
    assert picks[0]["rank"] == 1 and picks[1]["rank"] == 2

    # Verify backward context pulls in initiating question + forward continuation completes thought
    qa_utts = [
        {"segment_idx": 0, "start": 0.0, "end": 4.5, "text": "Why did your team rewrite the whole engine?", "speaker_id": "SPEAKER_00"},
        {"segment_idx": 1, "start": 4.9, "end": 12.0, "text": "Because the latency was ruining user retention.", "speaker_id": "SPEAKER_01"},
        {"segment_idx": 2, "start": 12.4, "end": 19.0, "text": "So we built a streaming pipeline from scratch.", "speaker_id": "SPEAKER_01"},
        {"segment_idx": 3, "start": 23.0, "end": 30.0, "text": "Now let's switch topics completely.", "speaker_id": "SPEAKER_00"},
    ]
    ctx_opt = optimize_clip_boundaries(4.9, 12.0, qa_utts, None, 0.032, media_duration_sec=32.0, min_clip_sec=10.0, max_clip_sec=30.0)
    assert ctx_opt["start_sec"] <= 0.1
    assert ctx_opt["end_sec"] >= 19.0
    assert "included_initiating_question" in ctx_opt["adjustments"]
    assert "continued_discourse_payoff" in ctx_opt["adjustments"]


def test_subtitles_and_ffmpeg_vertical_render(tmp_path: Path) -> None:
    # Generate a tiny 6-second 640x360 synthetic MP4 with sine audio using FFmpeg
    src_mp4 = tmp_path / "sample_podcast.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc=duration=6:size=640x360:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    asr_segs = [
        {
            "start": 0.5,
            "end": 4.5,
            "text": "ఈ podcast లో machine learning గురించి మాట్లాడుతున్నాము.",
            "language": "te",
            "words": [
                {"word": "ఈ", "start": 0.5, "end": 0.9},
                {"word": "podcast", "start": 1.0, "end": 1.6},
                {"word": "లో", "start": 1.7, "end": 2.0},
                {"word": "machine", "start": 2.1, "end": 2.8},
                {"word": "learning", "start": 2.9, "end": 3.8},
            ],
        }
    ]
    cues = build_clip_cues(asr_segs, clip_start=0.5, clip_end=5.0, max_words_per_cue=3)
    assert len(cues) == 2
    srt_p = write_srt(cues, tmp_path / "test.srt")
    ass_p = write_ass(cues, tmp_path / "test.ass", style=SubtitleStyle())
    assert srt_p.exists() and "podcast" in srt_p.read_text(encoding="utf-8")
    assert ass_p.exists()

    out_mp4 = tmp_path / "clip_9x16.mp4"
    res = render_clip(
        src_mp4,
        out_mp4,
        start_sec=0.5,
        end_sec=5.0,
        asr_segments=asr_segs,
        aspect_ratio="9:16",
        burn_subtitles=True,
    )
    info = probe_media(out_mp4)
    assert info.width == 1080 and info.height == 1920
    assert info.has_audio is True
    assert 4.0 <= res["duration_sec"] <= 5.5
