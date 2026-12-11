"""Tests for local Ollama LLM highlight discovery, JSON validation, fallback & ML separation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.llm.highlight_analyzer import (
    combine_llm_and_ml_candidates,
    discover_llm_highlights,
)
from backend.llm.ollama_client import OllamaClient, extract_json_payload


def test_json_parser_and_unreachable_ollama_fallback() -> None:
    raw = "<think>analyzing podcast</think>\n```json\n{\"highlights\": [{\"start_sec\": 1.0, \"end_sec\": 18.0}]}\n```"
    parsed = extract_json_payload(raw)
    assert len(parsed["highlights"]) == 1

    with pytest.raises(ValueError, match="No JSON delimiter"):
        extract_json_payload("Plain text without json")

    # Unreachable Ollama endpoint must gracefully return llm_used=False without throwing
    bad_client = OllamaClient(base_url="http://127.0.0.1:19999", timeout_sec=1.0)
    st = bad_client.status()
    assert st["available"] is False

    res = discover_llm_highlights(
        asr_segments=[{"start": 0.0, "end": 12.0, "speaker_id": "SPEAKER_00", "text": "Hello world.", "language": "en"}],
        media_duration_sec=20.0,
        client=bad_client,
    )
    assert res["llm_used"] is False
    assert res["candidates"] == []


def test_llm_timestamp_validation_and_ml_separation(tmp_path: Path) -> None:
    utterances = [
        {"segment_idx": 0, "start": 0.0, "end": 4.5, "speaker_id": "SPEAKER_00", "language": "en", "text": "Why did your team rebuild the engine?"},
        {"segment_idx": 1, "start": 4.8, "end": 11.5, "speaker_id": "SPEAKER_01", "language": "en", "text": "Because latency was hurting retention."},
        {"segment_idx": 2, "start": 11.9, "end": 18.5, "speaker_id": "SPEAKER_01", "language": "en", "text": "So we replaced every bottleneck from scratch."},
    ]

    class _FakeOllama(OllamaClient):
        def resolve_model(self, requested_model=None):
            return "qwen2.5:3b-instruct", ["qwen2.5:3b-instruct"]

        def chat_json(self, system_prompt, user_prompt, model=None, temperature=None):
            return {
                "highlights": [
                    {
                        # LLM guesses start=5.0 (mid-answer) -> validator must pull in initiating question & continuation
                        "start_sec": 5.0,
                        "end_sec": 11.0,
                        "topic": "Latency Re-architecture",
                        "category": "educational",
                        "highlight_explanation": "Clear cause-and-effect engineering lesson.",
                        "opening_hook": "Why rewrite a working engine?",
                        "importance_score": 0.88,
                        "suggested_title": "Rebuilding for Latency",
                        "context_summary": "Host asks why they rebuilt; guest explains retention loss.",
                        "primary_speaker": "SPEAKER_01",
                    },
                    {
                        # Bogus out-of-range timestamps must be rejected
                        "start_sec": 500.0,
                        "end_sec": 540.0,
                        "topic": "Hallucinated",
                        "category": "general",
                        "highlight_explanation": "Invalid.",
                        "opening_hook": "Invalid.",
                        "importance_score": 0.99,
                        "suggested_title": "Invalid",
                        "context_summary": "Invalid.",
                    },
                ]
            }, "qwen2.5:3b-instruct"

    cache_dir = tmp_path / "llm_cache"
    llm_res = discover_llm_highlights(
        asr_segments=utterances,
        media_duration_sec=25.0,
        category="educational",
        top_k=3,
        min_clip_sec=10.0,
        max_clip_sec=30.0,
        cache_dir=cache_dir,
        client=_FakeOllama(),
    )
    assert llm_res["llm_used"] is True
    assert len(llm_res["candidates"]) == 1
    cand = llm_res["candidates"][0]
    assert cand["start_sec"] <= 0.1  # Initiating question included
    assert cand["end_sec"] >= 18.5   # Continuation payoff included
    assert "llm_timestamp_grounded" in cand["boundary_adjustments"]
    assert len(list(cache_dir.glob("llm_highlights_*.json"))) == 1

    # Verify ML and LLM scores stay transparently separated in hybrid ranking
    ml_segs = [
        {
            "segment_idx": 0,
            "start": 0.0,
            "end": 18.5,
            "duration": 18.5,
            "text": "Why did your team rebuild the engine? Because latency was hurting retention.",
            "speaker_id": "SPEAKER_01",
            "highlight_score": 0.12,
            "raw_model_score": 0.65,
            "model_used": "multimodal_fusion_net",
            "explanation": "core episode topic",
        }
    ]
    ranked = combine_llm_and_ml_candidates(
        llm_result=llm_res,
        ml_scored_segments=ml_segs,
        asr_segments=utterances,
        media_duration_sec=25.0,
        audio_rms=None,
        rms_hop_sec=0.032,
        utterance_embeddings=None,
        top_k=2,
        min_clip_sec=10.0,
        max_clip_sec=30.0,
    )
    assert ranked[0]["scoring_mode"] == "hybrid_llm_plus_ml"
    assert ranked[0]["ml_score"] == 0.12
    assert ranked[0]["llm_score"] == 0.88
    assert ranked[0]["llm_analysis"]["suggested_title"] == "Rebuilding for Latency"


def test_live_ollama_qwen25_on_real_transcript(tmp_path: Path) -> None:
    st = OllamaClient().status()
    if not st["available"] or not st["active_model"]:
        pytest.skip("Local Ollama service not running")

    tr_cache = Path("data/jobs/005c8a48f6c9/transcript_cache_auto.json")
    # Build utterances cleanly from real podcast transcript on disk if available, else realistic multi-turn sample
    if tr_cache.exists():
        utts = json.loads(tr_cache.read_text(encoding="utf-8"))["diar_res"]["segments"][:30]
        dur = max(float(u["end"]) for u in utts) + 2.0
    else:
        utts = [
            {"segment_idx": 0, "start": 0.0, "end": 6.0, "speaker_id": "SPEAKER_00", "language": "en", "text": "Give me a simple lazy 10-minute rule I can follow for 30 days to become a great communicator."},
            {"segment_idx": 1, "start": 6.2, "end": 14.0, "speaker_id": "SPEAKER_01", "language": "en", "text": "Look, you can't undo a 10-year vocal habit in one day. Record a three-minute video every single day for a month."},
            {"segment_idx": 2, "start": 14.2, "end": 23.0, "speaker_id": "SPEAKER_01", "language": "en", "text": "Watch it back with three lenses: auditory, visual, and transcript, and fix one tiny thing daily."},
            {"segment_idx": 3, "start": 23.4, "end": 31.0, "speaker_id": "SPEAKER_01", "language": "en", "text": "By day 30 you've improved 30 compounding skills—even a billion-dollar CEO I coached saw results in six weeks."},
        ]
        dur = 35.0

    res = discover_llm_highlights(
        asr_segments=utts,
        media_duration_sec=dur,
        category="educational",
        top_k=2,
        min_clip_sec=12.0,
        max_clip_sec=35.0,
        model_name="qwen2.5:3b-instruct",
        cache_dir=tmp_path / "live_cache",
    )
    assert res["llm_used"] is True
    assert len(res["candidates"]) >= 1
    c0 = res["candidates"][0]
    assert 0.0 <= c0["start_sec"] < c0["end_sec"] <= dur
    for field in ("topic", "category", "highlight_explanation", "opening_hook", "suggested_title", "context_summary"):
        assert len(c0["llm_analysis"][field]) >= 3
