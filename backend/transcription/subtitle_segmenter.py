"""Grapheme-safe phrase segmentation for synchronized multilingual subtitles."""

from __future__ import annotations

import re
from typing import Any, Sequence

from backend.transcription.language_detection import count_grapheme_clusters, split_words_preserve_graphemes

_CLAUSE_END_RE = re.compile(r"[.!?।,;:\-]+$")


def segment_subtitles(
    asr_segments: Sequence[dict[str, Any]],
    clip_start: float,
    clip_end: float,
    max_words_per_cue: int = 7,
    max_chars_per_cue: int = 46,
    min_cue_duration_sec: float = 0.70,
) -> list[dict[str, Any]]:
    """Build readable phrase-level cues aligned to [0, clip_end - clip_start].

    Guarantees whole-word/grapheme-cluster integrity (never splits Telugu aksharas or emits
    rapid single-character flashes) while staying synchronized with word or phrase timings.
    """
    clip_dur = max(0.1, float(clip_end) - float(clip_start))
    cues: list[dict[str, Any]] = []

    for seg in asr_segments:
        s = float(seg["start"])
        e = float(seg["end"])
        if e <= clip_start or s >= clip_end:
            continue

        lang = str(seg.get("language", "en"))
        words = seg.get("words") or []
        clean_words = [
            w for w in words
            if float(w["end"]) > clip_start and float(w["start"]) < clip_end and str(w.get("word", "")).strip()
        ]

        if clean_words and len(clean_words) >= 2:
            # Group into meaningful multi-word phrases respecting punctuation & width bounds
            phrases: list[list[dict[str, Any]]] = []
            buf: list[dict[str, Any]] = []
            cur_chars = 0
            for w in clean_words:
                tok = str(w["word"]).strip()
                buf.append(w)
                cur_chars += len(tok) + (1 if cur_chars else 0)
                w_dur = float(buf[-1]["end"]) - float(buf[0]["start"])
                at_boundary = bool(_CLAUSE_END_RE.search(tok)) and len(buf) >= 2
                over_limit = len(buf) >= max_words_per_cue or (cur_chars >= max_chars_per_cue and len(buf) >= 3)
                if over_limit or (at_boundary and w_dur >= min_cue_duration_sec):
                    phrases.append(buf)
                    buf = []
                    cur_chars = 0
            if buf:
                # Never leave a tiny 1-word or 1-syllable orphan trailing alone
                if phrases and (len(buf) == 1 or count_grapheme_clusters(str(buf[0]["word"])) <= 2):
                    phrases[-1].extend(buf)
                else:
                    phrases.append(buf)

            for ph in phrases:
                c_start = max(0.0, float(ph[0]["start"]) - clip_start)
                c_end = min(clip_dur, max(c_start + min_cue_duration_sec, float(ph[-1]["end"]) - clip_start))
                txt = " ".join(str(x["word"]).strip() for x in ph)
                cues.append({"start": round(c_start, 3), "end": round(c_end, 3), "text": txt, "language": lang})
        else:
            # Segment-level phrase splitting along natural whitespace boundaries
            raw_txt = str(seg.get("text", "")).strip()
            tokens = split_words_preserve_graphemes(raw_txt)
            if not tokens:
                continue
            seg_s = max(0.0, s - clip_start)
            seg_e = min(clip_dur, max(seg_s + min_cue_duration_sec, e - clip_start))
            chunks = [tokens[i : i + max_words_per_cue] for i in range(0, len(tokens), max_words_per_cue)]
            if len(chunks) >= 2 and len(chunks[-1]) == 1:
                chunks[-2].extend(chunks.pop())
            total_w = max(sum(len(c) for c in chunks), 1)
            cursor = seg_s
            span = max(0.1, seg_e - seg_s)
            for ch in chunks:
                dur = span * (len(ch) / total_w)
                nxt = min(seg_e, cursor + max(min_cue_duration_sec * 0.6, dur))
                cues.append(
                    {
                        "start": round(cursor, 3),
                        "end": round(min(clip_dur, max(cursor + 0.35, nxt)), 3),
                        "text": " ".join(ch),
                        "language": lang,
                    }
                )
                cursor = nxt

    # Guarantee strictly non-overlapping monotonic subtitle intervals
    for i in range(1, len(cues)):
        if cues[i]["start"] < cues[i - 1]["end"]:
            mid = round(0.5 * (cues[i]["start"] + cues[i - 1]["end"]), 3)
            cues[i - 1]["end"] = max(cues[i - 1]["start"] + 0.25, mid)
            cues[i]["start"] = cues[i - 1]["end"]
            if cues[i]["end"] <= cues[i]["start"]:
                cues[i]["end"] = min(clip_dur, round(cues[i]["start"] + 0.35, 3))

    return cues
