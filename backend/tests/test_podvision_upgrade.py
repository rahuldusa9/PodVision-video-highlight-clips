"""Comprehensive PodVision AI tests: OpenCV YuNet/CSRT reframing & Telugu/EN/HI subtitles."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.transcription.language_detection import (
    count_grapheme_clusters,
    detect_language_and_codeswitch,
    split_words_preserve_graphemes,
)
from backend.transcription.subtitle_renderer import SubtitleStyle, get_fonts_dir, write_ass, write_srt
from backend.transcription.subtitle_segmenter import segment_subtitles
from backend.transcription.transcript_normalizer import inspect_and_normalize_transcript
from backend.transcription.whisper_transcriber import WhisperTranscriber
from backend.video.crop_optimizer import compute_crop_dimensions, select_target_subject, smooth_crop_trajectory
from backend.video.face_detector import DEFAULT_YUNET_PATH, FaceDetection, YuNetFaceDetector
from backend.video.face_tracker import MultiFaceTracker
from backend.video.smart_reframing import compute_or_load_crop_trajectory, render_annotated_preview_images
from backend.video.video_renderer import render_dynamic_clip


def test_yunet_missing_weights_raises_explicit_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="YuNet ONNX weights not found"):
        YuNetFaceDetector(model_path=tmp_path / "missing_yunet.onnx")
    assert DEFAULT_YUNET_PATH.exists(), "Download face_detection_yunet_2023mar.onnx before running face tests"


def test_face_tracker_and_crop_optimizer_modes() -> None:
    # Simulate 1 speaker moving left -> right, leaving frame briefly, then returning
    src_w, src_h = 1280, 720
    cw, ch = compute_crop_dimensions(src_w, src_h, "9:16")
    assert cw == 404 and ch == 720

    raw_samples = []
    # 1. Single speaker moving across frame t=0..3s
    for i in range(6):
        cx = 220 + i * 160
        bbox = [cx - 60, 120, 120, 150]
        tracks = [{"track_id": 1, "bbox": bbox, "area": 18000, "confidence": 0.92, "mouth_motion": 3.5}]
        tx, ty, mode_used, tid, conf = select_target_subject(tracks, "smart_face", src_w, src_h, cw, ch)
        assert mode_used == "smart_face" and tid == 1 and conf > 0.9
        raw_samples.append({"t": i * 0.5, "target_cx": tx, "target_cy": ty, "mode_used": mode_used, "num_faces": 1, "chosen_track_id": tid, "confidence": conf})

    # 2. Face leaves frame temporarily at t=3.0 -> fallback center; recovers at t=3.5
    tx_empty, ty_empty, mode_empty, tid_empty, _ = select_target_subject([], "smart_face", src_w, src_h, cw, ch)
    assert mode_empty == "fallback_center" and tid_empty is None
    raw_samples.append({"t": 3.0, "target_cx": tx_empty, "target_cy": ty_empty, "mode_used": mode_empty, "num_faces": 0, "chosen_track_id": None, "confidence": 0.0})

    traj = smooth_crop_trajectory(raw_samples, src_w, src_h, cw, ch, fps=30.0)
    assert len(traj) == len(raw_samples)
    # Verify crop moves rightward following speaker and never exceeds bounds
    assert traj[5].x > traj[0].x
    assert all(0 <= f.x <= src_w - cw and 0 <= f.y <= src_h - ch for f in traj)

    # 3. Two people: active speaker framing + group mode
    two_faces = [
        {"track_id": 1, "bbox": [200, 140, 120, 140], "area": 16800, "confidence": 0.90, "mouth_motion": 0.4},
        {"track_id": 2, "bbox": [900, 150, 120, 140], "area": 16800, "confidence": 0.91, "mouth_motion": 5.2},
    ]
    _, _, act_mode, act_tid, _ = select_target_subject(two_faces, "active_speaker", src_w, src_h, cw, ch)
    assert act_mode == "active_speaker_visual" and act_tid == 2

    # In group mode when two faces are close enough (< 88% of crop_w), both fit inside union center
    close_faces = [
        {"track_id": 1, "bbox": [450, 150, 100, 130], "area": 13000, "confidence": 0.9, "mouth_motion": 1.0},
        {"track_id": 2, "bbox": [610, 150, 100, 130], "area": 13000, "confidence": 0.9, "mouth_motion": 1.0},
    ]
    gx, _, g_mode, _, _ = select_target_subject(close_faces, "group", src_w, src_h, cw, ch)
    assert g_mode == "group_union" and 560 <= gx <= 600


def test_multiface_tracker_recovery_and_occlusion() -> None:
    tracker = MultiFaceTracker(use_csrt=True, max_missed_detects=2)
    f0 = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.rectangle(f0, (100, 80), (190, 190), (200, 200, 200), -1)
    det = [FaceDetection((100, 80, 90, 110), 145.0, 135.0, 0.95, [])]
    st0 = tracker.update_with_detections(f0, det)
    assert len(st0) == 1 and st0[0]["track_id"] == 1

    # Simulate temporary occlusion (0 detections for 2 detection cycles -> kept, then 3rd -> dropped)
    st1 = tracker.update_with_detections(f0, [])
    assert len(st1) == 1 and st1[0]["occluded"] is True
    tracker.update_with_detections(f0, [])
    st3 = tracker.update_with_detections(f0, [])
    assert len(st3) == 0
    # Re-detection recovers cleanly
    st4 = tracker.update_with_detections(f0, det)
    assert len(st4) == 1 and st4[0]["track_id"] == 2


def test_real_video_yunet_detection_cache_and_preview(tmp_path: Path) -> None:
    real_vid = Path("data/jobs/005c8a48f6c9/vidssave.com Can 10 Minutes a Day Make You a Better Communicator_ _ Vinh Giang _ Raj Shamani Clips 480P.mp4")
    if not real_vid.exists():
        pytest.skip("Real sample podcast video not present on disk")

    cache_dir = tmp_path / "cache"
    traj = compute_or_load_crop_trajectory(
        real_vid,
        start_sec=25.0,
        end_sec=31.0,
        aspect_ratio="9:16",
        reframing_mode="smart_face",
        sample_interval_sec=0.5,
        cache_dir=cache_dir,
    )
    assert len(list(cache_dir.glob("reframe_*.json"))) == 1
    assert any(len(s["tracks"]) >= 1 for s in traj["samples"])
    assert all(0 <= f["x"] <= traj["source_width"] - traj["crop_width"] for f in traj["trajectory"])

    horiz, vert, meta = render_annotated_preview_images(real_vid, traj, 27.5)
    assert len(horiz) > 5000 and len(vert) > 3000
    assert meta["crop"]["width"] == traj["crop_width"]

    # Cache hit on repeat call with same parameters
    traj_cached = compute_or_load_crop_trajectory(
        real_vid,
        start_sec=25.0,
        end_sec=31.0,
        aspect_ratio="9:16",
        reframing_mode="smart_face",
        cache_dir=cache_dir,
    )
    assert traj_cached["trajectory"] == traj["trajectory"]


def test_telugu_unicode_normalizer_and_grapheme_segmenter() -> None:
    # Legitimate Telugu sentence with conjuncts (క్ష, త్ర) and vowel signs must be preserved untouched
    good_te = "మనం podcast లో machine learning గురించి స్పష్టంగా నేర్చుకుందాం."
    res_good = inspect_and_normalize_transcript(good_te, expected_lang="te")
    assert res_good["text"] == good_te
    assert res_good["is_suspect_hallucination"] is False
    assert count_grapheme_clusters("గురించి") == 3  # గు + రిం + చి
    assert split_words_preserve_graphemes(good_te)[0] == "మనం"

    # Detect character-by-character Varnamala fragmentation and Devanagari drift rather than fabricating words
    frag = inspect_and_normalize_transcript("లా రి కి పా ర సి", expected_lang="te")
    assert "telugu_char_fragmentation" in frag["flags"]
    assert frag["is_suspect_hallucination"] is True

    rep = inspect_and_normalize_transcript("కకకకకక కకకకక", expected_lang="te")
    assert "repeated_character_run" in rep["flags"]

    dev_drift = inspect_and_normalize_transcript("रात्तिर एदे ते मुडु गंटल", expected_lang="te")
    assert "devanagari_drift_on_telugu" in dev_drift["flags"]
    assert dev_drift["needs_telugu_redecode"] is True

    # Phrase-level cue segmentation never leaves 1-character Telugu cues
    cues = segment_subtitles(
        [
            {
                "start": 0.0,
                "end": 4.2,
                "language": "te",
                "text": "విద్యార్థులు రోజుకు పది నిమిషాలు సాధన చేయాలి.",
                "words": [
                    {"word": "విద్యార్థులు", "start": 0.0, "end": 0.8},
                    {"word": "రోజుకు", "start": 0.8, "end": 1.4},
                    {"word": "పది", "start": 1.4, "end": 1.9},
                    {"word": "నిమిషాలు", "start": 1.9, "end": 2.6},
                    {"word": "సాధన", "start": 2.6, "end": 3.3},
                    {"word": "చేయాలి.", "start": 3.3, "end": 4.2},
                ],
            }
        ],
        clip_start=0.0,
        clip_end=4.5,
        max_words_per_cue=4,
    )
    assert len(cues) == 2
    assert all(len(c["text"].split()) >= 2 for c in cues)
    assert all(float(c["end"]) > float(c["start"]) for c in cues)


def test_actual_telugu_podcast_transcription_and_rendered_frame(tmp_path: Path) -> None:
    telugu_wav = Path("data/jobs/b5264ecc8979/audio_16k.wav")
    if not telugu_wav.exists():
        pytest.skip("Real Telugu podcast WAV not present")

    from engine.diarization import load_mono_16k

    wav = load_mono_16k(telugu_wav, 16000)
    asr = WhisperTranscriber(device="cpu")
    res = asr.transcribe(wav[16000 * 15 : 16000 * 35], language="te", vad_filter=True)
    assert len(res["segments"]) >= 1
    combined = res["full_text"]
    assert "\ufffd" not in combined and "<|" not in combined
    # Confirm Devanagari drift was eliminated in favor of Telugu script
    ratios = detect_language_and_codeswitch(combined, whisper_lang="te")["script_ratios"]
    assert ratios["devanagari"] == 0.0
    assert ratios["telugu"] > 0.3

    # Verify SRT + ASS export and Noto Sans Telugu FFmpeg frame burn-in
    cues = segment_subtitles(
        [{"start": 0.2, "end": 3.8, "text": "ఈ podcast లో ముఖ్యమైన నియమం 137.", "language": "te"}],
        clip_start=0.0,
        clip_end=4.0,
    )
    srt_p = write_srt(cues, tmp_path / "te.srt")
    ass_p = write_ass(cues, tmp_path / "te.ass", style=SubtitleStyle(position="bottom", font_size=64))
    assert "ముఖ్యమైన" in srt_p.read_text(encoding="utf-8")
    assert "Noto Sans Telugu" in ass_p.read_text(encoding="utf-8") or "Nirmala UI" in ass_p.read_text(encoding="utf-8")

    # Render an actual PNG frame with FFmpeg/libass and confirm non-black subtitle pixels appear
    fdir = get_fonts_dir()
    esc_ass = str(ass_p.resolve()).replace("\\", "/").replace(":", "\\:")
    vf = f"ass='{esc_ass}':fontsdir='{str(fdir.resolve()).replace(chr(92), '/').replace(':', chr(92) + ':')}'" if fdir else f"ass='{esc_ass}'"
    frame_png = tmp_path / "sub_frame.png"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=#000000:s=1080x1920:d=2",
            "-ss", "1.0", "-vframes", "1",
            "-vf", vf,
            str(frame_png),
        ],
        check=True,
        capture_output=True,
    )
    img = cv2.imread(str(frame_png))
    assert img is not None and img.shape == (1920, 1080, 3)
    # Bottom subtitle band must contain crisp white rendered glyphs (non-zero pixels)
    bottom_band = img[1350:1820, :]
    assert int(np.sum(bottom_band > 180)) > 1500


def test_english_and_hindi_subtitle_regressions(tmp_path: Path) -> None:
    cues = segment_subtitles(
        [
            {"start": 0.0, "end": 2.5, "text": "How does dynamic reframing preserve speaker context?", "language": "en"},
            {"start": 2.6, "end": 5.0, "text": "यहाँ हिंदी और English दोनों साथ चलते हैं।", "language": "hi"},
        ],
        clip_start=0.0,
        clip_end=5.5,
    )
    assert len(cues) >= 2
    assert any("speaker context" in c["text"] for c in cues)
    assert any("हिंदी" in c["text"] for c in cues)
    srt_p = write_srt(cues, tmp_path / "reg.srt")
    assert "हिंदी" in srt_p.read_text(encoding="utf-8")
