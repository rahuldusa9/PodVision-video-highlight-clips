"""Stage 7 end-to-end integration test: Media -> ASR -> Diarize -> ML HighlightPredictor -> 9:16 Clip."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from engine.media_probe import probe_media
from engine.pipeline import process_podcast_pipeline
from ml.models.predictor import HighlightPredictor, default_highlight_bundle_path


def _create_speech_like_wav(out_wav: Path, duration_sec: float = 16.0, sr: int = 16000) -> None:
    """Try offline pyttsx3 TTS; fall back to two-pitch syllabic formant audio for headless sandboxes."""
    try:
        import comtypes.client

        comtypes.client.gen_dir = None
        import pyttsx3

        engine = pyttsx3.init()
        engine.save_to_file(
            "Why did we build this podcast highlight engine? Because machine learning models "
            "combine vocal energy, emotional intensity, and storytelling patterns to find the best moments.",
            str(out_wav),
        )
        engine.runAndWait()
        if out_wav.exists() and out_wav.stat().st_size > 2000:
            return
    except Exception:  # noqa: BLE001
        pass

    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    envelope = np.where((np.sin(2 * np.pi * 1.4 * t) > -0.2), 1.0, 0.08)
    # Switch pitch at midpoint to simulate two podcast speakers
    f0 = np.where(t < duration_sec / 2.0, 125.0, 205.0)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = 0.25 * envelope * (np.sin(phase) + 0.45 * np.sin(2.5 * phase) + 0.25 * np.sin(5.2 * phase))
    sf.write(str(out_wav), sig.astype(np.float32), sr)


def test_end_to_end_pipeline_with_trained_model(tmp_path: Path) -> None:
    bundle_path = default_highlight_bundle_path()
    assert bundle_path.exists(), "Run Stage 3B train_highlights first to export bundle.joblib"

    speech_wav = tmp_path / "speech.wav"
    _create_speech_like_wav(speech_wav, duration_sec=16.0, sr=16000)

    src_mp4 = tmp_path / "synthetic_podcast.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc=duration=16:size=640x360:rate=24",
            "-i", str(speech_wav),
            "-shortest",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    work_dir = tmp_path / "out"
    res = process_podcast_pipeline(
        media_path=src_mp4,
        work_dir=work_dir,
        top_k=1,
        aspect_ratio="9:16",
        burn_subtitles=True,
        device="cpu",
    )
    assert res["media"]["duration_sec"] >= 5.0
    assert len(res["clips"]) == 1
    clip_info = probe_media(res["clips"][0]["clip_path"])
    assert clip_info.width == 1080 and clip_info.height == 1920
    assert clip_info.has_audio is True
    assert res["clips"][0]["model_used"] != ""

    # Verify live HighlightPredictor directly on English + Hindi/Telugu code-switched segments
    predictor = HighlightPredictor(device="cpu")
    scored = predictor.score_segments(
        segments=[
            {
                "segment_idx": 0,
                "start": 0.0,
                "end": 8.0,
                "duration": 8.0,
                "text": "Why did that happen? Honestly I never realized how big this secret mistake was!",
                "speaker_id": "SPEAKER_00",
                "is_speaker_change": False,
                "pause_before_sec": 0.2,
                "language": "en",
            },
            {
                "segment_idx": 1,
                "start": 8.0,
                "end": 16.0,
                "duration": 8.0,
                "text": "Asalu podcast లో machine learning model చాలా super గా work అవుతుంది yaar!",
                "speaker_id": "SPEAKER_01",
                "is_speaker_change": True,
                "pause_before_sec": 0.6,
                "language": "te",
            },
        ],
        audio=speech_wav,
        episode_id="e2e_multilingual_smoke",
        media_duration_sec=16.0,
    )
    assert len(scored) == 2
    assert all(0.0 <= float(s["highlight_score"]) <= 1.0 for s in scored)
    assert scored[1]["is_code_switched"] is True
