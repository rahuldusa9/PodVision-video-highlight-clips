"""End-to-end podcast processing orchestrator (FFmpeg -> ASR -> Diarization -> ML + Local LLM -> Clips)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from backend.llm.highlight_analyzer import combine_llm_and_ml_candidates, discover_llm_highlights
from engine.asr import MultilingualASR
from engine.boundary_optimizer import build_thought_segments, select_non_overlapping_top_clips
from engine.diarization import SpeakerDiarizer, load_mono_16k
from engine.media_probe import extract_audio_wav, probe_media
from engine.subtitles import SubtitleStyle
from engine.video_editor import render_clip
from ml.features.audio_dsp import compute_rms_frames
from ml.features.multilingual_embed import encode_texts_multilingual
from ml.models.predictor import HighlightPredictor


def process_podcast_pipeline(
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
    """Run FFmpeg -> Whisper -> Diarization -> Trained ML + Local LLM -> OpenCV Dynamic Clips."""
    t0 = time.perf_counter()
    src = Path(media_path)
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _step(msg: str, pct: int) -> None:
        if progress_cb is not None:
            progress_cb(msg, pct)

    _step("Extracting 16 kHz audio stream via FFmpeg", 10)
    media_info = probe_media(src)
    wav_path = out_dir / "audio_16k.wav"
    if not wav_path.exists() or wav_path.stat().st_size < 1024:
        extract_audio_wav(src, wav_path, sample_rate=16000)

    lang_key = (language_hint or "auto").strip().lower() or "auto"
    tr_cache = out_dir / f"transcript_cache_{lang_key}.json"
    if tr_cache.exists():
        _step(f"Loaded cached transcript & speakers ({lang_key})", 58)
        cached = json.loads(tr_cache.read_text(encoding="utf-8"))
        asr_res = cached["asr_res"]
        diar_res = cached["diar_res"]
    else:
        _step(f"Loading Whisper model & starting ASR ({media_info.duration_sec:.0f}s audio)", 22)
        asr = MultilingualASR(device=device)
        _step(f"Transcribing speech (0s / {media_info.duration_sec:.0f}s)", 28)
        asr_res = asr.transcribe(
            wav_path,
            language=language_hint,
            vad_filter=True,
            progress_cb=lambda frac, info_msg: _step(info_msg, 28 + int(22 * frac)),
        )

        _step(f"Diarizing speakers across {len(asr_res['segments'])} utterances", 54)
        diarizer = SpeakerDiarizer(max_speakers=6)
        diar_res = diarizer.diarize(wav_path, asr_res["segments"])
        tr_cache.write_text(
            json.dumps({"asr_res": asr_res, "diar_res": diar_res}, ensure_ascii=False),
            encoding="utf-8",
        )

    _step("Grouping semantic thoughts & extracting HuBERT/text/emotion features", 64)
    utt_texts = [str(u.get("text", "")).strip() for u in diar_res["segments"]]
    utt_emb = encode_texts_multilingual(utt_texts, device=device) if utt_texts else None
    candidate_segments = build_thought_segments(diar_res["segments"], utterance_embeddings=utt_emb)
    if not candidate_segments:
        candidate_segments = diar_res["segments"]
    if not candidate_segments:
        candidate_segments = [
            {
                "segment_idx": 0,
                "start": 0.0,
                "end": min(media_info.duration_sec, 15.0),
                "duration": min(media_info.duration_sec, 15.0),
                "text": "",
                "speaker_id": "SPEAKER_00",
                "is_speaker_change": False,
                "pause_before_sec": 0.0,
                "language": asr_res["detected_language"] or "en",
                "is_code_switched": False,
                "code_switch_type": "none",
            }
        ]

    _step(f"Scoring {len(candidate_segments)} segments with trained multimodal ML model", 70)
    predictor = HighlightPredictor(device=device)
    ml_scored_segments = predictor.score_segments(
        candidate_segments,
        audio=wav_path,
        episode_id=src.stem,
        media_duration_sec=media_info.duration_sec,
    )

    wav = load_mono_16k(wav_path, sample_rate=16000)
    rms = compute_rms_frames(wav, frame_length=1024, hop_length=512)
    rms_hop_sec = 512 / 16000.0

    llm_status: dict[str, Any] = {
        "llm_used": False,
        "model_used": None,
        "category": highlight_category,
        "candidates": [],
        "error": None if not use_llm else "Skipped",
    }
    if use_llm and diar_res["segments"]:
        _step(f"Analyzing conversation via local LLM ({llm_model or 'qwen2.5:3b-instruct'}, {highlight_category})", 78)
        llm_status = discover_llm_highlights(
            asr_segments=diar_res["segments"],
            media_duration_sec=media_info.duration_sec,
            category=highlight_category,
            top_k=top_k,
            min_clip_sec=min_clip_sec,
            max_clip_sec=max_clip_sec,
            model_name=llm_model,
            audio_rms=rms,
            rms_hop_sec=rms_hop_sec,
            utterance_embeddings=utt_emb,
            cache_dir=out_dir / "llm_cache",
        )

    _step("Combining LLM context, ML scores & optimizing clip boundaries", 83)
    if llm_status.get("candidates"):
        top_candidates = combine_llm_and_ml_candidates(
            llm_result=llm_status,
            ml_scored_segments=ml_scored_segments,
            asr_segments=diar_res["segments"],
            media_duration_sec=media_info.duration_sec,
            audio_rms=rms,
            rms_hop_sec=rms_hop_sec,
            utterance_embeddings=utt_emb,
            top_k=top_k,
            min_clip_sec=min_clip_sec,
            max_clip_sec=max_clip_sec,
        )
    else:
        top_candidates = select_non_overlapping_top_clips(
            ml_scored_segments,
            asr_segments=diar_res["segments"],
            media_duration_sec=media_info.duration_sec,
            audio_rms=rms,
            rms_hop_sec=rms_hop_sec,
            utterance_embeddings=utt_emb,
            top_k=top_k,
            min_clip_sec=min_clip_sec,
            max_clip_sec=max_clip_sec,
        )
        for cand in top_candidates:
            cand["ml_score"] = cand.get("highlight_score", 0.0)
            cand["llm_score"] = None
            cand["scoring_mode"] = "ml_only_fallback"

    clips_dir = out_dir / "clips"
    rendered_clips: list[dict[str, Any]] = []
    n_cands = max(len(top_candidates), 1)
    for c_i, cand in enumerate(top_candidates):
        rank = int(cand["rank"])
        _step(
            f"Reframing & rendering clip {c_i + 1}/{n_cands} ({aspect_ratio}, {reframing_mode}, {cand['duration_sec']:.1f}s)",
            86 + int(12 * c_i / n_cands),
        )
        clip_file = clips_dir / f"clip_{rank:02d}.mp4"
        render_info = render_clip(
            media_path=src,
            output_path=clip_file,
            start_sec=float(cand["start_sec"]),
            end_sec=float(cand["end_sec"]),
            asr_segments=diar_res["segments"],
            aspect_ratio=aspect_ratio,
            reframing_mode=reframing_mode,
            burn_subtitles=burn_subtitles,
            subtitle_style=subtitle_style,
            subtitle_dir=clips_dir,
            cache_dir=out_dir / "reframe_cache",
            diar_segments=diar_res["segments"],
        )
        merged = dict(cand)
        merged.update(render_info)
        merged.pop("words", None)
        rendered_clips.append(merged)

    clean_utterances = [dict(u) for u in diar_res["segments"]]
    clean_scored = []
    for s in ml_scored_segments:
        item = dict(s)
        item.pop("words", None)
        clean_scored.append(item)

    _step("Completed", 100)
    return {
        "media": {
            "filename": src.name,
            "duration_sec": round(media_info.duration_sec, 3),
            "width": media_info.width,
            "height": media_info.height,
            "has_video": media_info.has_video,
            "has_audio": media_info.has_audio,
        },
        "detected_language": asr_res["detected_language"],
        "language_probability": round(asr_res["language_probability"], 4),
        "num_speakers": diar_res["num_speakers"],
        "speaker_counts": diar_res["speaker_counts"],
        "llm_status": {
            "llm_used": bool(llm_status.get("llm_used")),
            "model_used": llm_status.get("model_used"),
            "category": llm_status.get("category", highlight_category),
            "candidates_found": len(llm_status.get("candidates") or []),
            "error": llm_status.get("error"),
        },
        "transcript": clean_utterances,
        "segments": clean_scored,
        "clips": rendered_clips,
        "processing_seconds": round(time.perf_counter() - t0, 2),
    }
