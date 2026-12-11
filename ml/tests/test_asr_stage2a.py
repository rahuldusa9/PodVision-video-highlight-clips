"""Stage 2A unit tests for multilingual language & code-switching detection."""

from __future__ import annotations

from engine.asr import detect_language_and_codeswitch, normalize_asr_text


def test_detect_english_monolingual() -> None:
    res = detect_language_and_codeswitch("Today we are discussing machine learning systems in podcasts.")
    assert res["primary_lang"] == "en"
    assert res["is_code_switched"] is False


def test_detect_hindi_and_telugu_native_scripts() -> None:
    hi = detect_language_and_codeswitch("आज हम पॉडकास्ट के बारे में बात कर रहे हैं।")
    te = detect_language_and_codeswitch("ఈ రోజు మనం పాడ్‌కాస్ట్ గురించి మాట్లాడుతున్నాము.")
    assert hi["primary_lang"] == "hi"
    assert hi["is_code_switched"] is False
    assert te["primary_lang"] == "te"
    assert te["is_code_switched"] is False


def test_detect_native_script_codeswitching() -> None:
    te_en = detect_language_and_codeswitch("ఈ podcast లో machine learning గురించి చాలా details ఉన్నాయి.")
    hi_en = detect_language_and_codeswitch("इस podcast episode में machine learning के बारे में बताया है।")
    assert te_en["is_code_switched"] is True
    assert te_en["code_switch_type"] == "te-en"
    assert hi_en["is_code_switched"] is True
    assert hi_en["code_switch_type"] == "hi-en"


def test_detect_romanized_codeswitching() -> None:
    te_rom = detect_language_and_codeswitch("Nenu podcast lo actually chala interesting topics discuss chesanu.")
    hi_rom = detect_language_and_codeswitch("Bhai ye podcast episode actually bahut interesting hai.")
    assert te_rom["is_code_switched"] is True
    assert te_rom["code_switch_type"] == "te-en-romanized"
    assert hi_rom["is_code_switched"] is True
    assert hi_rom["code_switch_type"] == "hi-en-romanized"


def test_normalize_preserves_indic_scripts() -> None:
    assert "పాడ్" in normalize_asr_text("పాడ్! కాస్ట్?")
    assert "पॉडकास्ट" in normalize_asr_text("पॉडकास्ट, 123!")
