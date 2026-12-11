"""CPU-friendly acoustic feature extraction (MFCC, RMS, pitch, speech rate, pauses)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ml.config import load_features_config
from ml.features.audio_dsp import (
    compute_mfcc,
    compute_rms_frames,
    compute_stft_power,
    estimate_f0_autocorr,
)

AUDIO_FEATURE_NAMES = (
    [f"mfcc_mean_{i}" for i in range(13)]
    + [f"mfcc_std_{i}" for i in range(13)]
    + [
        "rms_mean",
        "rms_std",
        "rms_max",
        "rms_dynamic_range",
        "f0_median",
        "f0_std",
        "f0_iqr",
        "voiced_ratio",
        "words_per_sec",
        "onset_rate_per_sec",
        "silence_ratio",
        "pause_density",
        "spectral_centroid_mean",
        "spectral_flux_mean",
    ]
)

AUDIO_REL_FEATURE_NAMES = ["rms_rel_episode", "f0_rel_episode", "onset_rel_episode"]


def extract_segment_audio_features(
    segment_audio: np.ndarray,
    sr: int = 16000,
    word_count: int = 0,
) -> np.ndarray:
    """Extract 40 acoustic features from a 16 kHz mono float32 audio segment."""
    cfg = load_features_config()["audio"]
    n_mfcc = int(cfg["n_mfcc"])
    hop = int(cfg["hop_length"])
    fmin = float(cfg["fmin_hz"])
    fmax = float(cfg["fmax_hz"])
    top_db = float(cfg["silence_top_db"])

    wav = np.asarray(segment_audio, dtype=np.float32)
    dur_sec = max(len(wav) / max(sr, 1), 0.1)
    min_len = max(int(0.25 * sr), 2048)
    if len(wav) < min_len:
        wav = np.pad(wav, (0, min_len - len(wav)))

    mfcc = compute_mfcc(wav, sr=sr, n_mfcc=n_mfcc, n_fft=1024, hop_length=hop)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    rms = compute_rms_frames(wav, frame_length=1024, hop_length=hop)
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))
    rms_max = float(np.max(rms))
    rms_range = float(np.percentile(rms, 95) - np.percentile(rms, 5))

    voiced, voiced_ratio = estimate_f0_autocorr(wav, sr=sr, fmin=fmin, fmax=fmax, frame_length=1024, hop_length=hop)
    if len(voiced) >= 3:
        f0_med = float(np.median(voiced))
        f0_std = float(np.std(voiced))
        f0_iqr = float(np.percentile(voiced, 75) - np.percentile(voiced, 25))
    else:
        f0_med, f0_std, f0_iqr = 0.0, 0.0, 0.0

    words_per_sec = float(word_count / dur_sec)

    power, freqs = compute_stft_power(wav, sr=sr, n_fft=1024, hop_length=hop)
    mag = np.sqrt(power + 1e-12)
    diff = np.maximum(0.0, mag[:, 1:] - mag[:, :-1])
    flux_env = np.mean(diff, axis=0) if diff.shape[1] > 0 else np.zeros(1, dtype=np.float32)
    flux_mean = float(np.mean(flux_env))
    peak_thresh = flux_mean + 1.0 * float(np.std(flux_env))
    onset_peaks = int(np.sum((flux_env[1:-1] > flux_env[:-2]) & (flux_env[1:-1] > flux_env[2:]) & (flux_env[1:-1] > peak_thresh))) if len(flux_env) >= 4 else 0
    onset_rate = float(onset_peaks / dur_sec)

    # Energy VAD silence ratio and pause transitions
    ref_rms = max(rms_max, 1e-6)
    db_rel = 20.0 * np.log10(np.maximum(rms, 1e-8) / ref_rms)
    active = db_rel > -top_db
    silence_ratio = float(1.0 - np.mean(active))
    transitions = int(np.sum((~active[:-1]) & active[1:])) if len(active) > 1 else 0
    pause_density = float(transitions / dur_sec)

    mag_sum = np.sum(mag, axis=0) + 1e-8
    centroid = float(np.mean((freqs[:, None] * mag).sum(axis=0) / mag_sum))

    vec = np.concatenate(
        [
            mfcc_mean,
            mfcc_std,
            np.array(
                [
                    rms_mean,
                    rms_std,
                    rms_max,
                    rms_range,
                    f0_med,
                    f0_std,
                    f0_iqr,
                    voiced_ratio,
                    words_per_sec,
                    onset_rate,
                    silence_ratio,
                    pause_density,
                    centroid,
                    flux_mean,
                ],
                dtype=np.float32,
            ),
        ]
    ).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def add_episode_relative_audio_features(
    audio_matrix: np.ndarray,
    episode_ids: Sequence[str],
) -> np.ndarray:
    """Compute episode-normalized z-scores for RMS, F0, and speech onset rate."""
    n = len(audio_matrix)
    if n == 0:
        return np.zeros((0, len(AUDIO_REL_FEATURE_NAMES)), dtype=np.float32)

    rms_idx = AUDIO_FEATURE_NAMES.index("rms_mean")
    f0_idx = AUDIO_FEATURE_NAMES.index("f0_median")
    onset_idx = AUDIO_FEATURE_NAMES.index("onset_rate_per_sec")
    target_cols = [rms_idx, f0_idx, onset_idx]

    rel = np.zeros((n, len(target_cols)), dtype=np.float32)
    by_ep: dict[str, list[int]] = {}
    for i, ep in enumerate(episode_ids):
        by_ep.setdefault(ep, []).append(i)

    for idxs in by_ep.values():
        sub = audio_matrix[idxs][:, target_cols]
        mu = np.mean(sub, axis=0)
        sd = np.std(sub, axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        rel[idxs] = (sub - mu) / sd
    return rel
