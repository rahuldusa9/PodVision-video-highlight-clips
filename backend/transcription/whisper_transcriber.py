"""Local multilingual Whisper transcriber with Telugu specialist fallback routing."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from faster_whisper import WhisperModel

from backend.transcription.language_detection import detect_language_and_codeswitch, split_words_preserve_graphemes
from backend.transcription.transcript_normalizer import inspect_and_normalize_transcript
from ml.config import load_features_config

logger = logging.getLogger(__name__)

_FAST_WHISPER_CACHE: dict[tuple[str, str, str], WhisperModel] = {}
_TELUGU_HF_CACHE: dict[str, tuple[Any, Any]] = {}


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float
    probability: float = 1.0


@dataclass
class TranscriptSegment:
    segment_idx: int
    start: float
    end: float
    text: str
    language: str
    language_probability: float
    is_code_switched: bool
    code_switch_type: str
    script_ratios: dict[str, float]
    words: list[WordTimestamp] = field(default_factory=list)
    quality_flags: list[str] = field(default_factory=list)
    is_suspect_hallucination: bool = False
    asr_backend: str = "faster_whisper"


def _load_telugu_specialist(device: str = "cpu") -> tuple[Any, Any] | None:
    """Load cached open-source vasista22/whisper-telugu-base if available locally or downloadable."""
    cache_key = device
    if cache_key in _TELUGU_HF_CACHE:
        return _TELUGU_HF_CACHE[cache_key]
    try:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        model_id = "vasista22/whisper-telugu-base"
        try:
            proc = WhisperProcessor.from_pretrained(model_id, local_files_only=True)
            model = WhisperForConditionalGeneration.from_pretrained(model_id, local_files_only=True)
        except Exception:
            proc = WhisperProcessor.from_pretrained(model_id)
            model = WhisperForConditionalGeneration.from_pretrained(model_id)
        model.eval()
        model.generation_config.forced_decoder_ids = None
        if device == "cuda" and torch.cuda.is_available():
            model = model.to("cuda")
        _TELUGU_HF_CACHE[cache_key] = (proc, model)
        return _TELUGU_HF_CACHE[cache_key]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Telugu specialist model unavailable (%s); continuing with faster-whisper.", exc)
        return None


def _synthesize_grapheme_safe_words(text: str, start_sec: float, end_sec: float, prob: float = 0.85) -> list[WordTimestamp]:
    """Allocate monotonic word timestamps strictly over whole whitespace words (never splitting aksharas)."""
    tokens = split_words_preserve_graphemes(text)
    if not tokens:
        return []
    dur = max(0.08, end_sec - start_sec)
    char_lens = [max(len(tok), 1) for tok in tokens]
    total_chars = max(sum(char_lens), 1)
    cursor = float(start_sec)
    words: list[WordTimestamp] = []
    for tok, clen in zip(tokens, char_lens):
        w_dur = dur * (clen / total_chars)
        nxt = min(float(end_sec), cursor + w_dur)
        words.append(WordTimestamp(word=tok, start=round(cursor, 3), end=round(max(cursor + 0.04, nxt), 3), probability=prob))
        cursor = nxt
    return words


class WhisperTranscriber:
    """CPU/GPU local Whisper wrapper preserving original scripts & fixing Telugu output."""

    def __init__(
        self,
        model_size: str | None = None,
        device: str = "cpu",
        compute_type: str | None = None,
        cpu_threads: int = 6,
    ) -> None:
        cfg = load_features_config()["asr"]
        if device == "cuda":
            self.model_size = model_size or cfg["gpu_model"]
            self.compute_type = compute_type or cfg["gpu_compute_type"]
        else:
            self.model_size = model_size or cfg["cpu_model"]
            self.compute_type = compute_type or cfg["cpu_compute_type"]
        self.device = device
        key = (self.model_size, self.device, self.compute_type)
        if key not in _FAST_WHISPER_CACHE:
            try:
                _FAST_WHISPER_CACHE[key] = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=cpu_threads if device == "cpu" else 0,
                    local_files_only=True,
                )
            except Exception:
                _FAST_WHISPER_CACHE[key] = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=cpu_threads if device == "cpu" else 0,
                )
        self.model = _FAST_WHISPER_CACHE[key]

    def _redecode_telugu_chunk(self, audio_slice: np.ndarray) -> str | None:
        if len(audio_slice) < 3200:
            return None
        pair = _load_telugu_specialist(device=self.device)
        if pair is None:
            return None
        import torch

        proc, model = pair
        inp = proc(audio_slice[: 16000 * 30], sampling_rate=16000, return_tensors="pt").input_features
        if self.device == "cuda" and torch.cuda.is_available():
            inp = inp.to("cuda")
        with torch.no_grad():
            ids = model.generate(inp, max_new_tokens=220, no_repeat_ngram_size=3)
        raw = proc.batch_decode(ids, skip_special_tokens=True)[0]
        return str(raw)

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        language: str | None = None,
        vad_filter: bool = True,
        beam_size: int = 1,
        progress_cb: Callable[[float, str], None] | None = None,
        enable_telugu_specialist: bool = True,
    ) -> dict[str, Any]:
        """Transcribe audio file or 16 kHz mono float32 waveform preserving original language."""
        if isinstance(audio, (str, Path)):
            from engine.diarization import load_mono_16k

            source = load_mono_16k(audio, sample_rate=16000)
        else:
            source = np.asarray(audio, dtype=np.float32)

        total_dur = max(float(len(source)) / 16000.0, 0.1)
        lang_hint = language.strip().lower() if isinstance(language, str) and language.strip() else None
        # Disable cross-attention DTW word timestamps for non-Latin CPU segments to prevent Indic stalling/splitting
        use_word_ts = self.device == "cuda" or lang_hint in (None, "en")
        vad_params = {"min_silence_duration_ms": 500, "max_speech_duration_s": 16.0} if vad_filter else None

        segments_iter, info = self.model.transcribe(
            source,
            language=lang_hint,
            task="transcribe",
            word_timestamps=use_word_ts,
            vad_filter=vad_filter,
            vad_parameters=vad_params,
            condition_on_previous_text=False,
            no_repeat_ngram_size=3,
            max_new_tokens=180,
            beam_size=beam_size,
        )

        det_lang = lang_hint or str(info.language)
        segments: list[TranscriptSegment] = []
        full_texts: list[str] = []

        for idx, seg in enumerate(segments_iter):
            if progress_cb is not None:
                frac = min(1.0, max(0.0, float(seg.end) / total_dur))
                progress_cb(frac, f"Transcribed {seg.end:.0f}s / {total_dur:.0f}s ({len(segments) + 1} segments)")

            raw_text = (seg.text or "").strip()
            if not raw_text:
                continue

            expected = lang_hint or ("te" if det_lang == "te" else None)
            norm = inspect_and_normalize_transcript(raw_text, expected_lang=expected)
            backend_used = f"faster_whisper_{self.model_size}"

            # Preserve crisp English segments even inside Telugu-English podcasts; route Telugu/corrupted chunks to specialist
            ratios = detect_language_and_codeswitch(norm["text"], whisper_lang=det_lang)["script_ratios"]
            pure_clean_english = ratios["latin"] >= 0.85 and not norm["is_suspect_hallucination"]
            if enable_telugu_specialist and expected == "te" and not pure_clean_english:
                s_idx = max(0, int(float(seg.start) * 16000))
                e_idx = min(len(source), int(float(seg.end) * 16000))
                te_raw = self._redecode_telugu_chunk(source[s_idx:e_idx])
                if te_raw:
                    te_norm = inspect_and_normalize_transcript(te_raw, expected_lang="te")
                    if te_norm["text"] and not te_norm["is_suspect_hallucination"]:
                        norm = te_norm
                        backend_used = "whisper_telugu_base"
                    elif norm["is_suspect_hallucination"] and te_norm["text"]:
                        # Prefer Telugu-script candidate over Devanagari/Varnamala hallucination, keeping flags intact
                        norm = te_norm
                        backend_used = "whisper_telugu_base"

            final_text = norm["text"]
            if not final_text:
                continue

            lid = detect_language_and_codeswitch(final_text, whisper_lang=det_lang)
            words: list[WordTimestamp] = []
            if backend_used.startswith("faster_whisper") and seg.words and lid["primary_lang"] == "en":
                words = [
                    WordTimestamp(
                        word=w.word.strip(),
                        start=float(w.start),
                        end=float(w.end),
                        probability=float(getattr(w, "probability", 1.0)),
                    )
                    for w in seg.words
                    if w.word.strip()
                ]
            if not words:
                words = _synthesize_grapheme_safe_words(final_text, float(seg.start), float(seg.end))

            segments.append(
                TranscriptSegment(
                    segment_idx=len(segments),
                    start=float(seg.start),
                    end=float(seg.end),
                    text=final_text,
                    language=lid["primary_lang"],
                    language_probability=float(info.language_probability),
                    is_code_switched=bool(lid["is_code_switched"]),
                    code_switch_type=str(lid["code_switch_type"]),
                    script_ratios=lid["script_ratios"],
                    words=words,
                    quality_flags=list(norm["flags"]),
                    is_suspect_hallucination=bool(norm["is_suspect_hallucination"]),
                    asr_backend=backend_used,
                )
            )
            full_texts.append(final_text)

        return {
            "detected_language": det_lang,
            "language_probability": float(info.language_probability),
            "full_text": " ".join(full_texts),
            "segments": [asdict(s) for s in segments],
        }
