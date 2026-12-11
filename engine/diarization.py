"""CPU-friendly speaker diarization and turn-transition feature computation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler, normalize

from ml.features.audio_dsp import (
    compute_delta,
    compute_mfcc,
    compute_stft_power,
    compute_zcr_frames,
    estimate_f0_autocorr,
    resample_audio,
)


@dataclass
class DiarizedSegment:
    """Speech segment annotated with inferred speaker and turn-transition cues."""

    segment_idx: int
    start: float
    end: float
    speaker_id: str
    is_speaker_change: bool
    pause_before_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_mono_16k(audio: str | Path | np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Load audio path or array into 16 kHz mono float32."""
    if isinstance(audio, (str, Path)):
        arr, sr = sf.read(str(audio), dtype="float32")
    else:
        arr = np.asarray(audio, dtype=np.float32)
        sr = sample_rate
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    if sr != sample_rate and len(arr) > 0:
        arr = resample_audio(arr, orig_sr=sr, target_sr=sample_rate)
    return np.asarray(arr, dtype=np.float32)


def extract_speaker_embedding(segment_audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Extract a 92-d CPU speaker descriptor (MFCC, delta-MFCC, F0, spectral shape)."""
    min_len = max(int(0.25 * sr), 2048)
    if len(segment_audio) < min_len:
        segment_audio = np.pad(segment_audio, (0, min_len - len(segment_audio)))

    mfcc = compute_mfcc(segment_audio, sr=sr, n_mfcc=20, n_fft=1024, hop_length=256)
    delta = compute_delta(mfcc)
    mfcc_stats = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])
    delta_stats = np.concatenate([np.mean(delta, axis=1), np.std(delta, axis=1)])

    voiced, voiced_ratio = estimate_f0_autocorr(segment_audio, sr=sr, fmin=65.0, fmax=420.0)
    if len(voiced) >= 3:
        f0_stats = np.array(
            [
                float(np.median(voiced)),
                float(np.std(voiced)),
                float(np.percentile(voiced, 75) - np.percentile(voiced, 25)),
                voiced_ratio,
            ],
            dtype=np.float32,
        )
    else:
        f0_stats = np.array([150.0, 0.0, 0.0, 0.0], dtype=np.float32)

    power, freqs = compute_stft_power(segment_audio, sr=sr, n_fft=1024, hop_length=256)
    mag = np.sqrt(power + 1e-12)
    mag_sum = np.sum(mag, axis=0) + 1e-8
    cent = (freqs[:, None] * mag).sum(axis=0) / mag_sum
    bw = np.sqrt(((freqs[:, None] - cent[None, :]) ** 2 * mag).sum(axis=0) / mag_sum)
    cum_p = np.cumsum(power, axis=0)
    roll_thresh = 0.85 * np.sum(power, axis=0)
    roll_idx = np.argmax(cum_p >= roll_thresh[None, :], axis=0)
    roll = freqs[roll_idx]
    zcr = compute_zcr_frames(segment_audio, frame_length=1024, hop_length=256)

    spec_stats = np.array(
        [
            float(np.mean(cent)), float(np.std(cent)),
            float(np.mean(bw)), float(np.std(bw)),
            float(np.mean(roll)), float(np.std(roll)),
            float(np.mean(zcr)), float(np.std(zcr)),
        ],
        dtype=np.float32,
    )
    vec = np.concatenate([mfcc_stats, delta_stats, f0_stats, spec_stats]).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


class SpeakerDiarizer:
    """Unsupervised agglomerative speaker diarizer over acoustic speaker descriptors."""

    def __init__(
        self,
        max_speakers: int = 6,
        min_cluster_distance: float = 0.28,
        sample_rate: int = 16000,
    ) -> None:
        self.max_speakers = max_speakers
        self.min_cluster_distance = min_cluster_distance
        self.sample_rate = sample_rate

    def diarize(
        self,
        audio: str | Path | np.ndarray,
        segments: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Assign SPEAKER_00..SPEAKER_XX labels and compute turn-transition stats."""
        if not segments:
            return {"segments": [], "num_speakers": 0, "speaker_counts": {}, "turn_changes": 0}

        wav = load_mono_16k(audio, sample_rate=self.sample_rate)
        embeddings: list[np.ndarray] = []

        for seg in segments:
            s_idx = max(0, int(float(seg["start"]) * self.sample_rate))
            e_idx = min(len(wav), int(float(seg["end"]) * self.sample_rate))
            if e_idx <= s_idx:
                chunk = np.zeros(int(0.5 * self.sample_rate), dtype=np.float32)
            else:
                chunk = wav[s_idx:e_idx]
            embeddings.append(extract_speaker_embedding(chunk, sr=self.sample_rate))

        mat = np.vstack(embeddings)
        n = len(mat)
        if n < 3:
            labels = np.zeros(n, dtype=int)
        else:
            scaled = StandardScaler().fit_transform(mat)
            normed = normalize(scaled, norm="l2")
            sim = normed @ normed.T
            cosine_dists = 1.0 - np.clip(sim, -1.0, 1.0)
            p90_dist = float(np.percentile(cosine_dists[np.triu_indices(n, k=1)], 90))

            if p90_dist < self.min_cluster_distance:
                labels = np.zeros(n, dtype=int)
            else:
                best_k = 1
                best_score = -1.0
                best_labels = np.zeros(n, dtype=int)
                max_k = min(self.max_speakers, n - 1)
                for k in range(2, max_k + 1):
                    clusterer = AgglomerativeClustering(
                        n_clusters=k,
                        metric="cosine",
                        linkage="average",
                    )
                    cand = clusterer.fit_predict(normed)
                    if len(set(cand)) < 2:
                        continue
                    score = float(silhouette_score(normed, cand, metric="cosine"))
                    if score > best_score:
                        best_score = score
                        best_k = k
                        best_labels = cand
                labels = best_labels if best_score > 0.08 and best_k >= 2 else np.zeros(n, dtype=int)

        remap: dict[int, str] = {}
        diarized: list[dict[str, Any]] = []
        speaker_counts: dict[str, int] = {}
        turn_changes = 0
        prev_spk: str | None = None
        prev_end = 0.0

        for pos, seg in enumerate(segments):
            raw_lbl = int(labels[pos])
            if raw_lbl not in remap:
                remap[raw_lbl] = f"SPEAKER_{len(remap):02d}"
            spk = remap[raw_lbl]
            is_change = prev_spk is not None and spk != prev_spk
            if is_change:
                turn_changes += 1
            pause_before = max(0.0, float(seg["start"]) - prev_end) if pos > 0 else 0.0

            speaker_counts[spk] = speaker_counts.get(spk, 0) + 1
            enriched = dict(seg)
            enriched["speaker_id"] = spk
            enriched["is_speaker_change"] = bool(is_change)
            enriched["pause_before_sec"] = round(pause_before, 3)
            diarized.append(enriched)

            prev_spk = spk
            prev_end = float(seg["end"])

        return {
            "segments": diarized,
            "num_speakers": len(remap),
            "speaker_counts": speaker_counts,
            "turn_changes": turn_changes,
        }
