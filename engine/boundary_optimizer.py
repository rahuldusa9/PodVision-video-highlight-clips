"""Context-aware segmentation and boundary optimization for complete thoughts."""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np

from engine.media_probe import validate_clip_boundaries

_SENTENCE_END_CHARS = (".", "!", "?", "।")
_QUESTION_OPENERS = {
    "what", "why", "how", "when", "where", "who", "which", "whose",
    "do", "did", "does", "can", "could", "would", "will", "is", "are",
    "kya", "kyun", "kyon", "kaise", "kab", "kahan", "kaun",
    "enti", "enduku", "ela", "eppudu", "ekkada", "evaru",
}
_CONTINUATION_OPENERS = {
    "and", "so", "but", "because", "right", "well", "that", "that's",
    "thats", "this", "these", "those", "they", "them", "he", "she", "it",
    "it's", "its", "which", "therefore", "however", "actually", "basically",
    "then", "meanwhile", "still", "yet", "otherwise", "plus", "instead",
    "lekin", "kyunki", "toh", "matlab", "adi", "adhe", "anduke", "kani", "ante",
}


def _first_word(text: str) -> str:
    tokens = re.findall(r"[\w'\u0900-\u097F\u0C00-\u0C7F]+", (text or "").lower())
    return tokens[0] if tokens else ""


def _ends_sentence(text: str) -> bool:
    return (text or "").strip().endswith(_SENTENCE_END_CHARS)


def _is_question(text: str) -> bool:
    clean = (text or "").strip()
    if clean.endswith("?"):
        return True
    return _first_word(clean) in _QUESTION_OPENERS


def _starts_continuation(text: str) -> bool:
    return _first_word(text) in _CONTINUATION_OPENERS


def _cos_sim(vec_a: np.ndarray | None, vec_b: np.ndarray | None) -> float:
    if vec_a is None or vec_b is None:
        return 0.0
    na = float(np.linalg.norm(vec_a))
    nb = float(np.linalg.norm(vec_b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (na * nb))


def build_thought_segments(
    asr_segments: Sequence[dict[str, Any]],
    utterance_embeddings: np.ndarray | None = None,
    target_min_sec: float = 14.0,
    target_max_sec: float = 38.0,
    pause_split_sec: float = 1.25,
) -> list[dict[str, Any]]:
    """Group fine-grained ASR utterances into semantically & contextually complete candidate blocks."""
    if not asr_segments:
        return []

    has_emb = utterance_embeddings is not None and len(utterance_embeddings) == len(asr_segments)
    grouped: list[dict[str, Any]] = []
    buf: list[tuple[int, dict[str, Any]]] = []

    def _flush() -> None:
        if not buf:
            return
        first_utt = buf[0][1]
        last_utt = buf[-1][1]
        start = float(first_utt["start"])
        end = float(last_utt["end"])
        text = " ".join(str(x.get("text", "")).strip() for _, x in buf if str(x.get("text", "")).strip())
        words = []
        for _, x in buf:
            words.extend(x.get("words", []))
        speakers = [str(x.get("speaker_id", "SPEAKER_00")) for _, x in buf]
        primary_spk = max(set(speakers), key=speakers.count)
        langs = [str(x.get("language", "en")) for _, x in buf]
        primary_lang = max(set(langs), key=langs.count)
        cs_any = any(bool(x.get("is_code_switched", False)) for _, x in buf)
        cs_types = [str(x.get("code_switch_type", "none")) for _, x in buf if x.get("code_switch_type", "none") != "none"]

        grouped.append(
            {
                "segment_idx": len(grouped),
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(max(0.1, end - start), 3),
                "text": text,
                "speaker_id": primary_spk,
                "speakers_present": sorted(set(speakers)),
                "is_speaker_change": any(bool(x.get("is_speaker_change", False)) for _, x in buf),
                "pause_before_sec": float(first_utt.get("pause_before_sec", 0.0)),
                "language": primary_lang,
                "is_code_switched": cs_any,
                "code_switch_type": cs_types[0] if cs_types else "none",
                "words": words,
                "utterance_indices": [int(x.get("segment_idx", raw_i)) for raw_i, x in buf],
            }
        )
        buf.clear()

    for idx, utt in enumerate(asr_segments):
        if not buf:
            buf.append((idx, dict(utt)))
            continue

        cur_start = float(buf[0][1]["start"])
        cur_end = float(buf[-1][1]["end"])
        cur_dur = cur_end - cur_start
        next_end = float(utt["end"])
        gap = max(0.0, float(utt["start"]) - cur_end)

        prev_txt = str(buf[-1][1].get("text", "")).strip()
        next_txt = str(utt.get("text", "")).strip()
        ends_sent = _ends_sentence(prev_txt)
        prev_was_q = _is_question(prev_txt)
        next_is_cont = _starts_continuation(next_txt)

        sem_sim = 0.0
        if has_emb:
            buf_vecs = utterance_embeddings[[b_i for b_i, _ in buf]]
            centroid = np.mean(buf_vecs, axis=0)
            sem_sim = _cos_sim(centroid, utterance_embeddings[idx])

        # Hard cap at target_max_sec once past minimum block duration
        if (next_end - cur_start) > target_max_sec and cur_dur >= target_min_sec:
            _flush()
        elif cur_dur >= target_min_sec and ends_sent and not prev_was_q:
            # Never split mid-thought before a continuation or strong semantic link unless a major pause occurred
            topic_drop = has_emb and sem_sim < 0.36
            if gap >= pause_split_sec:
                _flush()
            elif not next_is_cont and (topic_drop or not has_emb):
                _flush()

        buf.append((idx, dict(utt)))

    _flush()
    return grouped


def optimize_clip_boundaries(
    candidate_start: float,
    candidate_end: float,
    asr_segments: Sequence[dict[str, Any]],
    audio_rms: np.ndarray | None,
    rms_hop_sec: float,
    media_duration_sec: float,
    utterance_embeddings: np.ndarray | None = None,
    min_clip_sec: float = 15.0,
    max_clip_sec: float = 60.0,
    search_pad_sec: float = 5.0,
    max_back_context_sec: float = 12.0,
    max_fwd_context_sec: float = 15.0,
) -> dict[str, Any]:
    """Refine predicted clip timestamps around full Q&A, semantic topic setup, and thought closure."""
    s_opt = float(candidate_start)
    e_opt = float(candidate_end)
    reasons: list[str] = []

    has_emb = utterance_embeddings is not None and len(utterance_embeddings) == len(asr_segments)
    s_anchor = s_opt
    e_anchor = e_opt

    if asr_segments:
        # 1. Identify utterances overlapping or bordering candidate window
        ov_indices = [
            i
            for i, seg in enumerate(asr_segments)
            if float(seg["end"]) > (candidate_start - 0.15) and float(seg["start"]) < (candidate_end + 0.15)
        ]
        if not ov_indices:
            # Nearest utterance fallback
            nearest = min(
                range(len(asr_segments)),
                key=lambda i: abs(0.5 * (float(asr_segments[i]["start"]) + float(asr_segments[i]["end"])) - 0.5 * (candidate_start + candidate_end)),
            )
            ov_indices = [nearest]

        lo_i = ov_indices[0]
        hi_i = ov_indices[-1]
        s_opt = min(s_opt, float(asr_segments[lo_i]["start"]))
        e_opt = max(e_opt, float(asr_segments[hi_i]["end"]))
        if float(asr_segments[lo_i]["start"]) < candidate_start - 0.05:
            reasons.append("snapped_start_to_utterance")
        if float(asr_segments[hi_i]["end"]) > candidate_end + 0.05:
            reasons.append("snapped_end_to_utterance")

        # 2. Backward Context Lock: include initiating question, referential anchor, or semantic setup
        anchor_vec = np.mean(utterance_embeddings[lo_i : hi_i + 1], axis=0) if has_emb else None
        back_steps = 0
        while lo_i > 0 and back_steps < 3:
            prev_seg = asr_segments[lo_i - 1]
            cur_seg = asr_segments[lo_i]
            prev_s, prev_e = float(prev_seg["start"]), float(prev_seg["end"])
            cur_s = float(cur_seg["start"])
            gap = max(0.0, cur_s - prev_e)
            new_dur = e_opt - prev_s
            back_added = s_opt - prev_s
            if new_dur > max_clip_sec or (candidate_start - prev_s) > max_back_context_sec or back_added > max_back_context_sec:
                break

            prev_txt = str(prev_seg.get("text", "")).strip()
            cur_txt = str(cur_seg.get("text", "")).strip()
            prev_is_q = _is_question(prev_txt)
            cur_starts_ref = _starts_continuation(cur_txt)
            sem_sim = _cos_sim(utterance_embeddings[lo_i - 1], anchor_vec) if has_emb else 0.0

            if prev_is_q and gap <= 2.2:
                lo_i -= 1
                s_opt = prev_s
                reasons.append("included_initiating_question")
            elif cur_starts_ref and gap <= 1.1:
                lo_i -= 1
                s_opt = prev_s
                reasons.append("anchored_referential_context")
            elif has_emb and sem_sim >= 0.52 and gap <= 1.0:
                lo_i -= 1
                s_opt = prev_s
                reasons.append("expanded_semantic_setup")
            else:
                break

            if has_emb:
                anchor_vec = np.mean(utterance_embeddings[lo_i : hi_i + 1], axis=0)
            back_steps += 1

        # 3. Forward Context Completion: finish unclosed sentences, continuations, and semantic thoughts
        fwd_steps = 0
        clip_vec = np.mean(utterance_embeddings[lo_i : hi_i + 1], axis=0) if has_emb else None
        while hi_i + 1 < len(asr_segments) and fwd_steps < 4:
            cur_seg = asr_segments[hi_i]
            nxt_seg = asr_segments[hi_i + 1]
            cur_e = float(cur_seg["end"])
            nxt_s, nxt_e = float(nxt_seg["start"]), float(nxt_seg["end"])
            gap = max(0.0, nxt_s - cur_e)
            new_dur = nxt_e - s_opt
            if new_dur > max_clip_sec or (nxt_e - candidate_end) > max_fwd_context_sec or gap > 1.8:
                break

            cur_txt = str(cur_seg.get("text", "")).strip()
            nxt_txt = str(nxt_seg.get("text", "")).strip()
            unclosed = not _ends_sentence(cur_txt)
            nxt_cont = _starts_continuation(nxt_txt)
            sem_sim = _cos_sim(utterance_embeddings[hi_i + 1], clip_vec) if has_emb else 0.0

            if unclosed and gap <= 1.2:
                hi_i += 1
                e_opt = nxt_e
                reasons.append("completed_closing_thought")
            elif nxt_cont and gap <= 1.2:
                hi_i += 1
                e_opt = nxt_e
                reasons.append("continued_discourse_payoff")
            elif has_emb and sem_sim >= 0.48 and gap <= 1.1 and (e_opt - s_opt) < 42.0:
                hi_i += 1
                e_opt = nxt_e
                reasons.append("extended_semantic_continuation")
            else:
                break

            if has_emb:
                clip_vec = np.mean(utterance_embeddings[lo_i : hi_i + 1], axis=0)
            fwd_steps += 1

        s_anchor = float(asr_segments[lo_i]["start"])
        e_anchor = float(asr_segments[hi_i]["end"])

    # 4. Word-safe silence valley refinement (searches outer padding so spoken words are never cut off)
    if audio_rms is not None and len(audio_rms) > 4 and rms_hop_sec > 0:
        s_lo = max(0, int((s_anchor - 0.50) / rms_hop_sec))
        s_hi = min(len(audio_rms), int((s_anchor + 0.05) / rms_hop_sec))
        if s_hi > s_lo + 1:
            s_val = (s_lo + int(np.argmin(audio_rms[s_lo:s_hi]))) * rms_hop_sec
            if s_val < e_opt - 2.0:
                s_opt = s_val

        e_lo = max(0, int((e_anchor - 0.05) / rms_hop_sec))
        e_hi = min(len(audio_rms), int((e_anchor + 0.55) / rms_hop_sec))
        if e_hi > e_lo + 1:
            e_val = (e_lo + int(np.argmin(audio_rms[e_lo:e_hi]))) * rms_hop_sec
            if e_val > s_opt + 2.0:
                e_opt = e_val
        reasons.append("silence_valley_refined")

    s_opt = max(0.0, s_opt - 0.12)
    e_opt = min(media_duration_sec, e_opt + 0.20)

    s_valid, e_valid = validate_clip_boundaries(
        s_opt,
        e_opt,
        media_duration_sec=media_duration_sec,
        min_duration_sec=min_clip_sec,
        max_duration_sec=max_clip_sec,
    )
    # Deduplicate reasons preserving order
    unique_reasons = list(dict.fromkeys(reasons))
    return {
        "start_sec": s_valid,
        "end_sec": e_valid,
        "duration_sec": round(e_valid - s_valid, 3),
        "adjustments": unique_reasons,
    }


def select_non_overlapping_top_clips(
    scored_segments: Sequence[dict[str, Any]],
    asr_segments: Sequence[dict[str, Any]],
    media_duration_sec: float,
    audio_rms: np.ndarray | None = None,
    rms_hop_sec: float = 0.032,
    utterance_embeddings: np.ndarray | None = None,
    top_k: int = 5,
    min_clip_sec: float = 15.0,
    max_clip_sec: float = 60.0,
    max_overlap_ratio: float = 0.15,
) -> list[dict[str, Any]]:
    """Rank candidate highlight segments (tie-breaking isotonic plateaus with raw ML score) and optimize context."""
    ranked = sorted(
        scored_segments,
        key=lambda x: (float(x.get("highlight_score", 0.0)), float(x.get("raw_model_score", 0.0))),
        reverse=True,
    )
    selected: list[dict[str, Any]] = []

    for cand in ranked:
        opt = optimize_clip_boundaries(
            candidate_start=float(cand["start"]),
            candidate_end=float(cand["end"]),
            asr_segments=asr_segments,
            audio_rms=audio_rms,
            rms_hop_sec=rms_hop_sec,
            media_duration_sec=media_duration_sec,
            utterance_embeddings=utterance_embeddings,
            min_clip_sec=min_clip_sec,
            max_clip_sec=max_clip_sec,
        )
        s, e = opt["start_sec"], opt["end_sec"]
        dur = max(e - s, 0.1)

        overlaps = False
        for prev in selected:
            inter = max(0.0, min(e, prev["end_sec"]) - max(s, prev["start_sec"]))
            if (inter / min(dur, prev["duration_sec"])) > max_overlap_ratio:
                overlaps = True
                break
        if overlaps:
            continue

        # Refresh clip text from all ASR utterances inside [s, e] so expanded context text is shown
        expanded_txt = " ".join(
            str(u.get("text", "")).strip()
            for u in asr_segments
            if float(u["end"]) > (s + 0.1) and float(u["start"]) < (e - 0.1) and str(u.get("text", "")).strip()
        ).strip()

        clip_item = dict(cand)
        if expanded_txt:
            clip_item["text"] = expanded_txt
        clip_item.update(
            {
                "rank": len(selected) + 1,
                "raw_start_sec": round(float(cand["start"]), 3),
                "raw_end_sec": round(float(cand["end"]), 3),
                "start_sec": s,
                "end_sec": e,
                "duration_sec": opt["duration_sec"],
                "boundary_adjustments": opt["adjustments"],
            }
        )
        selected.append(clip_item)
        if len(selected) >= top_k:
            break

    return selected
