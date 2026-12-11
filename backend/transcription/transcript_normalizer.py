"""Unicode normalization and Telugu hallucination/fragmentation inspection."""

from __future__ import annotations

import re
from typing import Any

from backend.transcription.language_detection import (
    compute_script_ratios,
    count_grapheme_clusters,
    normalize_text_nfc,
    split_words_preserve_graphemes,
)

_CONTROL_TAG_RE = re.compile(r"<\|[^|]+\|>")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{4,}")


def inspect_and_normalize_transcript(
    text: str,
    expected_lang: str | None = None,
) -> dict[str, Any]:
    """Normalize Whisper text via NFC without stripping valid Telugu marks or inventing text.

    Flags repeated-character hallucinations, single-syllable fragmentation, replacement chars,
    and Devanagari cross-script drift on Telugu audio so upstream transcription can re-decode
    or flag segments rather than shipping corrupted subtitles.
    """
    raw = text or ""
    flags: list[str] = []

    if "\ufffd" in raw:
        flags.append("utf8_replacement_char")

    cleaned = _CONTROL_TAG_RE.sub("", raw).replace("\ufffd", "")
    # Remove stray zero-width non-joiner only if isolated around spaces; keep intra-word ZWJ
    cleaned = re.sub(r"\s+\u200c+|\u200c+\s+", " ", cleaned)
    cleaned = normalize_text_nfc(cleaned)

    if not cleaned:
        return {
            "text": "",
            "flags": flags + ["empty_after_normalization"],
            "needs_telugu_redecode": expected_lang == "te",
            "is_suspect_hallucination": False,
        }

    words = split_words_preserve_graphemes(cleaned)
    ratios = compute_script_ratios(cleaned)

    # Check 1: Single-syllable / Varnamala fragmentation (e.g. "లా రి కి")
    telugu_words = [w for w in words if any(0x0C00 <= ord(c) <= 0x0C7F for c in w)]
    if len(telugu_words) >= 3:
        single_cluster = sum(1 for w in telugu_words if count_grapheme_clusters(w) <= 1)
        if (single_cluster / len(telugu_words)) >= 0.55:
            flags.append("telugu_char_fragmentation")

    # Check 2: Repeated character / Varnamala loop (e.g. "కకకకక" or "లా లా లా లా")
    if _REPEATED_CHAR_RE.search(cleaned):
        flags.append("repeated_character_run")
    if len(words) >= 4:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.38:
            flags.append("repeated_token_loop")

    # Check 3: Whisper small Devanagari drift on Telugu speech (e.g. "रात्तिर एदे ते")
    if expected_lang == "te" and ratios["devanagari"] >= 0.25:
        flags.append("devanagari_drift_on_telugu")

    # Check 4: Excessive stray combining marks or trailing orphaned virama
    if re.search(r"(?:^|\s)[\u0C3E-\u0C4D\u0C01-\u0C03]", cleaned):
        flags.append("orphaned_telugu_diacritic")

    needs_telugu_redecode = bool(
        expected_lang == "te"
        and (
            "devanagari_drift_on_telugu" in flags
            or "telugu_char_fragmentation" in flags
            or "repeated_token_loop" in flags
            or "utf8_replacement_char" in flags
            or ratios["telugu"] > 0.15
        )
    )
    is_suspect = bool(
        "repeated_character_run" in flags
        or "repeated_token_loop" in flags
        or "telugu_char_fragmentation" in flags
        or "devanagari_drift_on_telugu" in flags
    )

    return {
        "text": cleaned,
        "flags": flags,
        "needs_telugu_redecode": needs_telugu_redecode,
        "is_suspect_hallucination": is_suspect,
    }
