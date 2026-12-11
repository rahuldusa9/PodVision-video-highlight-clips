"""Contextual podcast understanding, highlight discovery, validation & hybrid ML fusion."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from backend.llm.ollama_client import OllamaClient, load_llm_config
from engine.boundary_optimizer import optimize_clip_boundaries
from engine.media_probe import validate_clip_boundaries

logger = logging.getLogger(__name__)

VALID_HIGHLIGHT_CATEGORIES = (
    "general",
    "funny",
    "educational",
    "emotional",
    "motivational",
    "storytelling",
)

_CATEGORY_GUIDANCE = {
    "general": "high-value insights, funny moments, stories, revelations, strong opinions, and memorable Q&A exchanges",
    "funny": "humorous banter, witty comebacks, absurd anecdotes, laughter triggers, and comedic setups + punchlines",
    "educational": "clear mental models, actionable frameworks, surprising explanations, step-by-step advice, and 'aha' takeaways",
    "emotional": "vulnerable personal moments, heartfelt reflections, high empathy, passion, or emotional breakthroughs",
    "motivational": "inspiring mindset shifts, overcoming adversity, high-conviction advice, and empowering takeaways",
    "storytelling": "complete narrative arcs with clear setup, rising tension/turning point, and satisfying resolution",
}

_REQUIRED_TEXT_FIELDS = (
    "topic",
    "category",
    "highlight_explanation",
    "opening_hook",
    "suggested_title",
    "context_summary",
)


def _format_transcript_window(utterances: Sequence[dict[str, Any]]) -> str:
    lines = []
    for u in utterances:
        s = float(u.get("start", 0.0))
        e = float(u.get("end", 0.0))
        spk = str(u.get("speaker_id") or "SPEAKER_00")
        lang = str(u.get("language") or "en")
        txt = str(u.get("text") or "").strip()
        if txt:
            lines.append(f"[{s:.2f}-{e:.2f} | {spk} | {lang}] {txt}")
    return "\n".join(lines)


def _split_transcript_windows(
    utterances: Sequence[dict[str, Any]],
    window_sec: float = 180.0,
    stride_sec: float = 150.0,
) -> list[list[dict[str, Any]]]:
    if not utterances:
        return []
    max_t = max(float(u.get("end", 0.0)) for u in utterances)
    if max_t <= window_sec + 15.0:
        return [list(utterances)]

    windows: list[list[dict[str, Any]]] = []
    cur = 0.0
    while cur < max_t:
        end_t = cur + window_sec
        sub = [u for u in utterances if float(u.get("end", 0.0)) > cur and float(u.get("start", 0.0)) < end_t]
        if sub:
            windows.append(sub)
        if end_t >= max_t:
            break
        cur += stride_sec
    return windows


def _validate_single_candidate(
    raw: dict[str, Any],
    asr_segments: Sequence[dict[str, Any]],
    media_duration_sec: float,
    audio_rms: np.ndarray | None,
    rms_hop_sec: float,
    utterance_embeddings: np.ndarray | None,
    min_clip_sec: float,
    max_clip_sec: float,
    default_category: str,
) -> dict[str, Any] | None:
    """Validate LLM-selected timestamps programmatically against actual ASR utterances."""
    try:
        raw_start = float(raw["start_sec"])
        raw_end = float(raw["end_sec"])
    except (KeyError, TypeError, ValueError):
        return None

    if raw_end <= raw_start + 1.0 or raw_start >= media_duration_sec or raw_end <= 0.0:
        return None

    # Snap to actual ASR utterances overlapping [raw_start, raw_end] — never trust hallucinated bounds
    overlapping = [
        u for u in asr_segments
        if float(u.get("end", 0.0)) > (raw_start - 0.5) and float(u.get("start", 0.0)) < (raw_end + 0.5)
        and str(u.get("text", "")).strip()
    ]
    if not overlapping:
        return None

    snapped_s = min(float(u["start"]) for u in overlapping)
    snapped_e = max(float(u["end"]) for u in overlapping)

    opt = optimize_clip_boundaries(
        candidate_start=snapped_s,
        candidate_end=snapped_e,
        asr_segments=asr_segments,
        audio_rms=audio_rms,
        rms_hop_sec=rms_hop_sec,
        media_duration_sec=media_duration_sec,
        utterance_embeddings=utterance_embeddings,
        min_clip_sec=min_clip_sec,
        max_clip_sec=max_clip_sec,
    )
    s_valid, e_valid = validate_clip_boundaries(
        opt["start_sec"],
        opt["end_sec"],
        media_duration_sec=media_duration_sec,
        min_duration_sec=min_clip_sec,
        max_duration_sec=max_clip_sec,
    )

    covered = [
        u for u in asr_segments
        if float(u.get("end", 0.0)) > (s_valid + 0.1) and float(u.get("start", 0.0)) < (e_valid - 0.1)
        and str(u.get("text", "")).strip()
    ]
    if not covered:
        return None

    text = " ".join(str(u["text"]).strip() for u in covered)
    speakers = [str(u.get("speaker_id") or "SPEAKER_00") for u in covered]
    primary_spk = str(raw.get("primary_speaker") or "").strip()
    if primary_spk not in speakers:
        primary_spk = max(set(speakers), key=speakers.count)

    raw_imp = raw.get("importance_score", 0.7)
    try:
        imp = float(raw_imp)
    except (TypeError, ValueError):
        imp = 0.7
    if imp > 1.0:
        imp = imp / 10.0 if imp <= 10.0 else imp / 100.0
    imp = float(np.clip(imp, 0.05, 1.0))

    meta: dict[str, Any] = {}
    for k in _REQUIRED_TEXT_FIELDS:
        val = str(raw.get(k) or "").strip()
        if not val:
            if k == "category":
                val = default_category
            elif k == "topic":
                val = "Podcast Discussion"
            elif k == "suggested_title":
                val = f"{default_category.title()} Highlight"
            else:
                val = "Self-contained conversational highlight."
        meta[k] = val
    meta["primary_speaker"] = primary_spk

    return {
        "raw_llm_start_sec": round(raw_start, 3),
        "raw_llm_end_sec": round(raw_end, 3),
        "start_sec": s_valid,
        "end_sec": e_valid,
        "duration_sec": round(e_valid - s_valid, 3),
        "text": text,
        "speaker_id": primary_spk,
        "language": str(covered[0].get("language") or "en"),
        "is_code_switched": any(bool(u.get("is_code_switched", False)) for u in covered),
        "llm_score": round(imp, 4),
        "llm_analysis": meta,
        "boundary_adjustments": list(opt["adjustments"]) + ["llm_timestamp_grounded"],
    }


def _cache_key(
    utterances: Sequence[dict[str, Any]],
    model_name: str,
    category: str,
    top_k: int,
    min_clip_sec: float,
    max_clip_sec: float,
) -> str:
    txt_sig = "|".join(f"{u.get('start')}:{u.get('text','')[:40]}" for u in utterances[:80])
    raw = f"{len(utterances)}|{txt_sig}|{model_name}|{category}|{top_k}|{min_clip_sec:.1f}|{max_clip_sec:.1f}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def discover_llm_highlights(
    asr_segments: Sequence[dict[str, Any]],
    media_duration_sec: float,
    category: str = "general",
    top_k: int = 5,
    min_clip_sec: float = 15.0,
    max_clip_sec: float = 60.0,
    model_name: str | None = None,
    audio_rms: np.ndarray | None = None,
    rms_hop_sec: float = 0.032,
    utterance_embeddings: np.ndarray | None = None,
    cache_dir: str | Path | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    """Run local Ollama LLM over diarized transcript windows and validate selections programmatically."""
    cat = category.lower().strip() if category else "general"
    if cat not in VALID_HIGHLIGHT_CATEGORIES:
        cat = "general"

    cfg = load_llm_config()
    inf = cfg.get("inference") or {}
    llm_client = client or OllamaClient()
    chosen_model, _installed = llm_client.resolve_model(model_name)
    if not chosen_model:
        return {
            "llm_used": False,
            "model_used": None,
            "category": cat,
            "candidates": [],
            "error": "Local Ollama service unavailable or no model installed.",
        }

    # Check disk cache to avoid slow repeated LLM calls on re-renders or crop changes
    cache_path: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        key = _cache_key(asr_segments, chosen_model, cat, top_k, min_clip_sec, max_clip_sec)
        cache_path = cdir / f"llm_highlights_{key}.json"
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                logger.info("Loaded cached LLM highlights from %s", cache_path.name)
                return cached
            except Exception:
                pass

    windows = _split_transcript_windows(
        asr_segments,
        window_sec=float(inf.get("window_seconds", 180.0)),
        stride_sec=float(inf.get("window_stride_seconds", 150.0)),
    )
    if not windows:
        return {"llm_used": False, "model_used": chosen_model, "category": cat, "candidates": [], "error": "Empty transcript"}

    guidance = _CATEGORY_GUIDANCE[cat]
    system_prompt = (
        "You are an expert Podcast Producer & Story Editor. Analyze the timestamped multilingual podcast transcript "
        "carefully across utterances (questions, setups, answers, stories, punchlines, and context). "
        "NEVER select an incomplete sentence or a clip that drops its preceding setup/question. "
        "Preserve original transcript meaning and respond strictly with valid JSON matching the requested schema."
    )

    per_win = max(2, min(int(inf.get("max_candidates_per_window", 4)), top_k + 1))
    raw_items: list[dict[str, Any]] = []
    errors: list[str] = []

    for w_idx, win_utts in enumerate(windows):
        formatted = _format_transcript_window(win_utts)
        if not formatted:
            continue
        win_start = float(win_utts[0].get("start", 0.0))
        win_end = float(win_utts[-1].get("end", media_duration_sec))

        user_prompt = (
            f"Requested highlight category: '{cat}' ({guidance}).\n"
            f"Target clip duration: {min_clip_sec:.0f} to {max_clip_sec:.0f} seconds.\n"
            f"Transcript window {w_idx + 1}/{len(windows)} ({win_start:.1f}s to {win_end:.1f}s):\n\n"
            f"{formatted}\n\n"
            f"Return JSON object with key \"highlights\" containing up to {per_win} distinct, context-complete clips.\n"
            "Every highlight object MUST include exact keys:\n"
            "- start_sec (number, from transcript)\n"
            "- end_sec (number, from transcript, must cover full Q&A or complete story)\n"
            "- topic (string)\n"
            "- category (string)\n"
            "- highlight_explanation (string, concrete reason why viewers find this clip valuable)\n"
            "- opening_hook (string, concise first-second viewer hook)\n"
            "- importance_score (number between 0.0 and 1.0)\n"
            "- suggested_title (string, short compelling clip title)\n"
            "- context_summary (string, 1-2 sentence summary including setup + takeaway)\n"
            "- primary_speaker (string, e.g. SPEAKER_00)"
        )

        try:
            parsed, used_model = llm_client.chat_json(system_prompt, user_prompt, model=chosen_model)
            chosen_model = used_model
            items = parsed.get("highlights", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
            for it in items:
                if isinstance(it, dict):
                    raw_items.append(it)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM highlight window %d failed: %s", w_idx, exc)
            errors.append(str(exc))

    validated: list[dict[str, Any]] = []
    for raw in raw_items:
        item = _validate_single_candidate(
            raw=raw,
            asr_segments=asr_segments,
            media_duration_sec=media_duration_sec,
            audio_rms=audio_rms,
            rms_hop_sec=rms_hop_sec,
            utterance_embeddings=utterance_embeddings,
            min_clip_sec=min_clip_sec,
            max_clip_sec=max_clip_sec,
            default_category=cat,
        )
        if item is not None:
            item["llm_analysis"]["llm_model"] = chosen_model
            validated.append(item)

    result = {
        "llm_used": len(validated) > 0 or not errors,
        "model_used": chosen_model,
        "category": cat,
        "candidates": validated,
        "error": "; ".join(errors) if (errors and not validated) else None,
    }
    if cache_path is not None and validated:
        cache_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def combine_llm_and_ml_candidates(
    llm_result: dict[str, Any],
    ml_scored_segments: Sequence[dict[str, Any]],
    asr_segments: Sequence[dict[str, Any]],
    media_duration_sec: float,
    audio_rms: np.ndarray | None,
    rms_hop_sec: float,
    utterance_embeddings: np.ndarray | None,
    top_k: int = 5,
    min_clip_sec: float = 15.0,
    max_clip_sec: float = 60.0,
    max_overlap_ratio: float = 0.15,
) -> list[dict[str, Any]]:
    """Combine independent LLM contextual highlights and trained ML segment predictions explicitly.

    Keeps ML probability (`ml_score`) and LLM semantic score (`llm_score`) strictly separated,
    applying a transparent weighted composite when LLM candidates exist and pure ML fallback otherwise.
    """
    cfg = load_llm_config().get("ranking") or {}
    w_llm = float(cfg.get("llm_weight", 0.60))
    w_ml = float(cfg.get("ml_weight", 0.40))

    # Normalize raw ML scores within this episode cleanly for transparent blending
    raw_vals = [float(s.get("raw_model_score", s.get("highlight_score", 0.0))) for s in ml_scored_segments] or [0.0]
    ml_min, ml_max = min(raw_vals), max(raw_vals)
    ml_span = max(ml_max - ml_min, 1e-6)

    def _ml_overlap_score(s_t: float, e_t: float) -> tuple[float, float, dict[str, Any] | None]:
        best_seg = None
        best_ov = 0.0
        for seg in ml_scored_segments:
            ov = max(0.0, min(e_t, float(seg["end"])) - max(s_t, float(seg["start"])))
            if ov > best_ov:
                best_ov = ov
                best_seg = seg
        if best_seg is None:
            return 0.0, 0.0, None
        raw_s = float(best_seg.get("raw_model_score", best_seg.get("highlight_score", 0.0)))
        norm_s = float(np.clip((raw_s - ml_min) / ml_span, 0.0, 1.0)) if ml_span > 1e-4 else float(best_seg.get("highlight_score", 0.0))
        return float(best_seg.get("highlight_score", 0.0)), norm_s, best_seg

    pool: list[dict[str, Any]] = []
    llm_cands = llm_result.get("candidates") or []
    for cand in llm_cands:
        s_t, e_t = float(cand["start_sec"]), float(cand["end_sec"])
        cal_ml, norm_ml, best_ml_seg = _ml_overlap_score(s_t, e_t)
        llm_s = float(cand["llm_score"])
        combined = round(w_llm * llm_s + w_ml * norm_ml, 4)

        item = dict(cand)
        item.update(
            {
                "highlight_score": combined,
                "ml_score": round(cal_ml, 4),
                "ml_normalized_score": round(norm_ml, 4),
                "llm_score": round(llm_s, 4),
                "scoring_mode": "hybrid_llm_plus_ml",
                "model_used": (best_ml_seg or {}).get("model_used", "multimodal_fusion_net"),
                "llm_model_used": llm_result.get("model_used"),
                "explanation": (
                    f"[LLM: {cand['llm_analysis']['topic']}] {cand['llm_analysis']['highlight_explanation']} | "
                    f"[ML: {cal_ml:.3f} {(best_ml_seg or {}).get('explanation', '')}]"
                ).strip(),
                "emotional_intensity": (best_ml_seg or {}).get("emotional_intensity", 0.0),
                "modality_weights": (best_ml_seg or {}).get("modality_weights"),
            }
        )
        pool.append(item)

    # Also add ML-discovered segments (so if LLM missed slots or is offline, ML completes top_k seamlessly)
    from engine.boundary_optimizer import select_non_overlapping_top_clips

    ml_top = select_non_overlapping_top_clips(
        ml_scored_segments,
        asr_segments=asr_segments,
        media_duration_sec=media_duration_sec,
        audio_rms=audio_rms,
        rms_hop_sec=rms_hop_sec,
        utterance_embeddings=utterance_embeddings,
        top_k=max(top_k * 2, 8),
        min_clip_sec=min_clip_sec,
        max_clip_sec=max_clip_sec,
        max_overlap_ratio=max_overlap_ratio,
    )
    for seg in ml_top:
        raw_s = float(seg.get("raw_model_score", seg.get("highlight_score", 0.0)))
        norm_ml = float(np.clip((raw_s - ml_min) / ml_span, 0.0, 1.0)) if ml_span > 1e-4 else float(seg.get("highlight_score", 0.0))
        ml_cal = float(seg.get("highlight_score", 0.0))
        score_out = round(w_ml * norm_ml, 4) if llm_cands else ml_cal
        item = dict(seg)
        item.update(
            {
                "highlight_score": score_out,
                "ml_score": round(ml_cal, 4),
                "ml_normalized_score": round(norm_ml, 4),
                "llm_score": None,
                "scoring_mode": "ml_fallback_fill" if llm_cands else "ml_only_fallback",
                "llm_model_used": llm_result.get("model_used") if llm_cands else None,
                "llm_analysis": None,
            }
        )
        pool.append(item)

    pool.sort(key=lambda x: (float(x["highlight_score"]), float(x.get("ml_score", 0.0))), reverse=True)

    selected: list[dict[str, Any]] = []
    for cand in pool:
        s, e = float(cand["start_sec"]), float(cand["end_sec"])
        dur = max(0.1, e - s)
        overlaps = any(
            max(0.0, min(e, float(prev["end_sec"])) - max(s, float(prev["start_sec"]))) / min(dur, float(prev["duration_sec"]))
            > max_overlap_ratio
            for prev in selected
        )
        if overlaps:
            continue
        final_item = dict(cand)
        final_item["rank"] = len(selected) + 1
        selected.append(final_item)
        if len(selected) >= top_k:
            break
    return selected
