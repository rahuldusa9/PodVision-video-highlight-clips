"""Unicode script, language, and code-switching detection for EN / HI / TE."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 42

_ROMANIZED_HI_MARKERS = {
    "kya", "hai", "hain", "nahi", "nhi", "matlab", "bhai", "yaar", "acha", "accha",
    "lekin", "kyunki", "kaise", "kaisa", "bahut", "samajh", "baat", "theek", "toh", "mein",
}
_ROMANIZED_TE_MARKERS = {
    "ante", "enti", "nenu", "meeru", "manam", "cheppu", "cheppandi", "ikkada", "akkada",
    "chala", "lekapothe", "kadu", "avunu", "ledhu", "ledu", "ela", "enduku", "bagundi", "oka",
    "asalu", "nijanga", "em", "kani", "anduke", "ippudu", "appudu",
}


def normalize_text_nfc(text: str) -> str:
    """Apply NFC Unicode normalization while preserving Indic scripts & combining marks."""
    cleaned = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_asr_text(text: str) -> str:
    """Normalize text for WER/CER evaluation while preserving Indic scripts and combining marks."""
    norm = normalize_text_nfc(text).lower()
    tokens = re.findall(r"[\w\u0900-\u097F\u0C00-\u0C7F]+", norm)
    return " ".join(tokens)


def split_words_preserve_graphemes(text: str) -> list[str]:
    """Split text strictly on whitespace so Telugu/Devanagari aksharas are never broken."""
    norm = normalize_text_nfc(text)
    return [tok for tok in norm.split(" ") if tok]


def count_grapheme_clusters(word: str) -> int:
    """Count visual akshara/grapheme clusters in a word (ignoring combining marks as separate chars)."""
    if not word:
        return 0
    count = 0
    prev_virama = False
    for ch in word:
        if ch == "\u0C4D" or ch == "\u094D":  # Telugu/Devanagari virama joins next consonant into conjunct
            prev_virama = True
            continue
        if unicodedata.category(ch).startswith("M"):  # Mn/Mc combining vowel signs & anusvara
            continue
        if prev_virama:
            prev_virama = False
            continue
        count += 1
        prev_virama = False
    return max(count, 1) if word else 0


def compute_script_ratios(text: str) -> dict[str, float]:
    """Compute fraction of alphabetic characters in Latin, Devanagari, and Telugu scripts."""
    counts = {"latin": 0, "devanagari": 0, "telugu": 0, "other": 0}
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        if 0x0C00 <= cp <= 0x0C7F:
            counts["telugu"] += 1
        elif 0x0900 <= cp <= 0x097F:
            counts["devanagari"] += 1
        elif (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F):
            counts["latin"] += 1
        else:
            counts["other"] += 1
    total = sum(counts.values())
    if total == 0:
        return {"latin": 0.0, "devanagari": 0.0, "telugu": 0.0, "other": 0.0}
    return {k: round(v / total, 4) for k, v in counts.items()}


def detect_language_and_codeswitch(text: str, whisper_lang: str | None = None) -> dict[str, Any]:
    """Detect primary language and native/romanized code-switching (te-en, hi-en)."""
    clean = normalize_text_nfc(text)
    ratios = compute_script_ratios(clean)
    tokens = set(re.findall(r"[a-zA-Z]+", clean.lower()))

    roman_hi_hits = len(tokens & _ROMANIZED_HI_MARKERS)
    roman_te_hits = len(tokens & _ROMANIZED_TE_MARKERS)
    active_scripts = [s for s in ("latin", "devanagari", "telugu") if ratios[s] >= 0.08]

    is_cs = False
    cs_type = "none"
    if "telugu" in active_scripts and "latin" in active_scripts:
        is_cs = True
        cs_type = "te-en"
    elif "devanagari" in active_scripts and "latin" in active_scripts:
        is_cs = True
        cs_type = "hi-en"
    elif ratios["latin"] >= 0.5 and roman_te_hits >= 1 and len(tokens) >= 2:
        is_cs = True
        cs_type = "te-en-romanized"
    elif ratios["latin"] >= 0.5 and roman_hi_hits >= 1 and len(tokens) >= 2:
        is_cs = True
        cs_type = "hi-en-romanized"

    if ratios["telugu"] >= 0.35 or (whisper_lang == "te" and ratios["telugu"] > 0.10):
        primary = "te"
    elif ratios["devanagari"] >= 0.35 or (whisper_lang == "hi" and ratios["devanagari"] > 0.10):
        primary = "hi"
    elif whisper_lang in {"en", "hi", "te"}:
        primary = whisper_lang
    else:
        try:
            detected = detect(clean) if len(clean) >= 12 else "en"
            primary = detected if detected in {"en", "hi", "te"} else "en"
        except LangDetectException:
            primary = "en"

    return {
        "primary_lang": primary,
        "is_code_switched": is_cs,
        "code_switch_type": cs_type,
        "script_ratios": ratios,
    }
