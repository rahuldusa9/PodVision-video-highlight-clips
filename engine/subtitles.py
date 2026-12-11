"""Compatibility adapter delegating subtitle segmentation & rendering to backend.transcription."""

from __future__ import annotations

from typing import Any, Sequence

from backend.transcription.subtitle_renderer import (
    SubtitleStyle,
    default_telugu_compatible_font,
    get_fonts_dir,
    write_ass,
    write_srt,
)
from backend.transcription.subtitle_segmenter import segment_subtitles as build_clip_cues


def optionally_translate_cues(
    cues: Sequence[dict[str, Any]],
    target_lang: str = "eng_Latn",
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Optional offline NLLB translation only when explicitly requested by user."""
    if not cues:
        return []
    from transformers import pipeline

    translator = pipeline(
        "translation",
        model="facebook/nllb-200-distilled-600M",
        device=0 if device == "cuda" else -1,
    )
    src_map = {"hi": "hin_Deva", "te": "tel_Telu", "en": "eng_Latn"}
    out: list[dict[str, Any]] = []
    for cue in cues:
        src = src_map.get(str(cue.get("language", "en")), "eng_Latn")
        if src == target_lang:
            out.append(dict(cue))
            continue
        translated = translator(str(cue["text"]), src_lang=src, tgt_lang=target_lang, max_length=128)
        item = dict(cue)
        item["text"] = translated[0]["translation_text"]
        item["language"] = target_lang
        out.append(item)
    return out


__all__ = [
    "SubtitleStyle",
    "build_clip_cues",
    "default_telugu_compatible_font",
    "get_fonts_dir",
    "optionally_translate_cues",
    "write_ass",
    "write_srt",
]
