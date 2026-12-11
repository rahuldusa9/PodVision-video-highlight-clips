"""Fast NumPy/SciPy DSP primitives (MFCC, F0 pitch, spectral shape, VAD) for CPU audio."""

from __future__ import annotations

from functools import lru_cache
from math import gcd

import numpy as np
from scipy import fft, signal


def resample_audio(wav: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Resample 1D float32 audio cleanly using polyphase filtering."""
    if orig_sr == target_sr or len(wav) == 0:
        return np.asarray(wav, dtype=np.float32)
    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return np.asarray(signal.resample_poly(wav, up, down), dtype=np.float32)


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def mel_filterbank(sr: int = 16000, n_fft: int = 1024, n_mels: int = 40, fmin: float = 50.0, fmax: float = 7600.0) -> np.ndarray:
    """Construct triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    mel_min = _hz_to_mel(fmin)
    mel_max = _hz_to_mel(min(fmax, sr / 2.0))
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    n_freqs = n_fft // 2 + 1
    fbank = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            for k in range(max(0, left), min(n_freqs, center)):
                fbank[m - 1, k] = (k - left) / (center - left)
        if right > center:
            for k in range(max(0, center), min(n_freqs, right)):
                fbank[m - 1, k] = (right - k) / (right - center)
    return fbank


def compute_stft_power(
    wav: np.ndarray,
    sr: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (power_spec [n_freqs, n_frames], freqs_hz [n_freqs])."""
    noverlap = max(0, n_fft - hop_length)
    freqs, _t, zxx = signal.stft(
        wav,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    power = (np.abs(zxx) ** 2).astype(np.float32)
    return power, freqs.astype(np.float32)


def compute_mfcc(
    wav: np.ndarray,
    sr: int = 16000,
    n_mfcc: int = 20,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 40,
) -> np.ndarray:
    """Compute MFCC matrix of shape (n_mfcc, n_frames) via SciPy STFT + DCT-II."""
    power, _ = compute_stft_power(wav, sr=sr, n_fft=n_fft, hop_length=hop_length)
    fb = mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels)
    mel_spec = np.maximum(fb @ power, 1e-10)
    log_mel = np.log(mel_spec)
    mfcc = fft.dct(log_mel, type=2, axis=0, norm="ortho")[:n_mfcc]
    return np.asarray(mfcc, dtype=np.float32)


def compute_delta(feat: np.ndarray, width: int = 2) -> np.ndarray:
    """Compute finite-difference temporal delta along axis=1."""
    if feat.shape[1] < 2:
        return np.zeros_like(feat)
    padded = np.pad(feat, ((0, 0), (width, width)), mode="edge")
    denom = 2.0 * sum(n * n for n in range(1, width + 1))
    delta = np.zeros_like(feat, dtype=np.float32)
    for n in range(1, width + 1):
        delta += n * (padded[:, width + n : width + n + feat.shape[1]] - padded[:, width - n : width - n + feat.shape[1]])
    return delta / max(denom, 1.0)


def compute_rms_frames(wav: np.ndarray, frame_length: int = 1024, hop_length: int = 256) -> np.ndarray:
    """Compute frame-wise RMS energy."""
    if len(wav) < frame_length:
        wav = np.pad(wav, (0, frame_length - len(wav)))
    n_frames = 1 + (len(wav) - frame_length) // hop_length
    idx = np.arange(frame_length)[None, :] + np.arange(n_frames)[:, None] * hop_length
    frames = wav[idx]
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-12).astype(np.float32)


def compute_zcr_frames(wav: np.ndarray, frame_length: int = 1024, hop_length: int = 256) -> np.ndarray:
    """Compute frame-wise zero-crossing rate."""
    if len(wav) < frame_length:
        wav = np.pad(wav, (0, frame_length - len(wav)))
    n_frames = 1 + (len(wav) - frame_length) // hop_length
    idx = np.arange(frame_length)[None, :] + np.arange(n_frames)[:, None] * hop_length
    frames = wav[idx]
    signs = np.signbit(frames)
    crossings = np.sum(signs[:, 1:] != signs[:, :-1], axis=1)
    return (crossings / max(frame_length - 1, 1)).astype(np.float32)


def estimate_f0_autocorr(
    wav: np.ndarray,
    sr: int = 16000,
    fmin: float = 65.0,
    fmax: float = 420.0,
    frame_length: int = 1024,
    hop_length: int = 512,
) -> tuple[np.ndarray, float]:
    """Fast normalized autocorrelation pitch estimator returning (voiced_f0_hz, voiced_ratio)."""
    if len(wav) < frame_length:
        wav = np.pad(wav, (0, frame_length - len(wav)))
    n_frames = 1 + (len(wav) - frame_length) // hop_length
    min_lag = max(2, int(sr / fmax))
    max_lag = min(frame_length // 2, int(sr / fmin))
    if max_lag <= min_lag:
        return np.array([], dtype=np.float32), 0.0

    rms = compute_rms_frames(wav, frame_length=frame_length, hop_length=hop_length)
    energy_gate = max(float(np.max(rms)) * 0.12, 1e-4)

    voiced_vals: list[float] = []
    window = np.hanning(frame_length).astype(np.float32)
    for i in range(n_frames):
        if rms[i] < energy_gate:
            continue
        frame = wav[i * hop_length : i * hop_length + frame_length]
        frame = (frame - np.mean(frame)) * window
        ac = signal.correlate(frame, frame, mode="full")[frame_length - 1 :]
        if ac[0] <= 1e-8:
            continue
        ac_norm = ac / ac[0]
        seg = ac_norm[min_lag : max_lag + 1]
        best_rel = int(np.argmax(seg))
        if seg[best_rel] >= 0.35:
            lag = min_lag + best_rel
            voiced_vals.append(float(sr / lag))

    voiced_arr = np.asarray(voiced_vals, dtype=np.float32)
    voiced_ratio = float(len(voiced_arr) / max(n_frames, 1))
    return voiced_arr, voiced_ratio
