"""Compatibility adapter delegating to backend.transcription modules."""

from __future__ import annotations

from backend.transcription.language_detection import (
    compute_script_ratios,
    detect_language_and_codeswitch,
    normalize_asr_text,
    normalize_text_nfc as normalize_transcript,
)
from backend.transcription.whisper_transcriber import (
    TranscriptSegment,
    WhisperTranscriber as MultilingualASR,
    WordTimestamp,
)

__all__ = [
    "MultilingualASR",
    "TranscriptSegment",
    "WordTimestamp",
    "compute_script_ratios",
    "detect_language_and_codeswitch",
    "normalize_asr_text",
    "normalize_transcript",
]
