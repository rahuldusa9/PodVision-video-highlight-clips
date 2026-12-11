"""Stage 5 FastAPI tests using TestClient and in-memory repository."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import main as api_main
from backend.app.db import JobRepository


def test_api_health_and_research_and_clip_edit(tmp_path: Path, monkeypatch) -> None:
    orig_repo = api_main.repo
    orig_repo.close()
    test_repo = JobRepository(force_memory=True)
    monkeypatch.setattr(api_main, "repo", test_repo)
    monkeypatch.setattr(api_main.settings, "storage_dir", tmp_path)

    with TestClient(api_main.app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        lst = client.get("/api/llm/status")
        assert lst.status_code == 200
        assert "categories" in lst.json() and "educational" in lst.json()["categories"]

        # Seed a completed job with a tiny real MP4 to test PATCH clip re-render & download
        job_id = "demojob123"
        job_dir = tmp_path / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        src_mp4 = job_dir / "demo.mp4"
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

        test_repo.create_job(job_id, "demo.mp4", str(src_mp4), {"aspect_ratio": "9:16"})
        test_repo.save_completed_result(
            job_id,
            {
                "media": {"filename": "demo.mp4", "duration_sec": 6.0, "width": 640, "height": 360, "has_video": True, "has_audio": True},
                "detected_language": "en",
                "language_probability": 0.99,
                "num_speakers": 1,
                "speaker_counts": {"SPEAKER_00": 1},
                "transcript": [{"segment_idx": 0, "start": 0.5, "end": 5.0, "text": "Hello podcast listeners.", "speaker_id": "SPEAKER_00", "language": "en"}],
                "segments": [{"segment_idx": 0, "start": 0.5, "end": 5.0, "text": "Hello podcast listeners.", "highlight_score": 0.88}],
                "clips": [{"rank": 1, "start_sec": 0.5, "end_sec": 4.5, "duration_sec": 4.0, "highlight_score": 0.88, "clip_path": str(job_dir / "clips" / "clip_01.mp4")}],
                "processing_seconds": 1.2,
            },
        )

        patch_resp = client.patch(
            f"/api/jobs/{job_id}/clips/1",
            json={
                "start_sec": 1.0,
                "end_sec": 5.0,
                "aspect_ratio": "9:16",
                "reframing_mode": "smart_face",
                "burn_subtitles": True,
                "subtitle_style": {"font_size": 52, "position": "bottom"},
            },
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["width"] == 1080
        assert patch_resp.json()["height"] == 1920

        prev_resp = client.get(
            f"/api/jobs/{job_id}/clips/1/preview",
            params={"t": "2.5", "aspect_ratio": "9:16", "reframing_mode": "smart_face"},
        )
        assert prev_resp.status_code == 200
        prev_json = prev_resp.json()
        assert len(prev_json["horizontal_jpeg_b64"]) > 500
        assert len(prev_json["vertical_jpeg_b64"]) > 500

        vid_resp = client.get(f"/api/jobs/{job_id}/clips/1/video")
        assert vid_resp.status_code == 200
        assert len(vid_resp.content) > 1000

        srt_resp = client.get(f"/api/jobs/{job_id}/clips/1/subtitles")
        assert srt_resp.status_code == 200
        assert "Hello podcast listeners." in srt_resp.text
