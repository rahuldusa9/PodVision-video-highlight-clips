"""Shared HuBERT acoustic SVD and timing-based prosody feature extractors."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

from ml.features.speaker_features import SPEAKER_FEATURE_NAMES, extract_speaker_features

PROSODY_TIMING_NAMES = [
    "words_per_sec",
    "voiced_ratio",
    "pause_ratio",
    "max_pause_sec",
    "utterance_density",
    "speech_rate_rel_episode",
    "pause_ratio_rel_episode",
]

HUBERT_SVD_DIM = 32
HUBERT_FEATURE_NAMES = [f"hubert_svd_{i}" for i in range(HUBERT_SVD_DIM)]
RHAPSODY_AUDIO_FEATURE_NAMES = PROSODY_TIMING_NAMES + SPEAKER_FEATURE_NAMES + HUBERT_FEATURE_NAMES

_HUBERT_CACHE: dict[str, tuple[Any, Any]] = {}


def get_hubert_model(device: str = "cpu") -> tuple[Any, Any]:
    """Load and cache open-source facebook/hubert-base-ls960 model and feature extractor."""
    if device not in _HUBERT_CACHE:
        from transformers import AutoFeatureExtractor, HubertModel

        fe = AutoFeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
        model = HubertModel.from_pretrained("facebook/hubert-base-ls960", output_hidden_states=True)
        model.eval()
        if device == "cuda" and torch.cuda.is_available():
            model = model.to("cuda")
        _HUBERT_CACHE[device] = (fe, model)
    return _HUBERT_CACHE[device]


def extract_live_hubert_mean(
    wav_chunks: Sequence[np.ndarray],
    sr: int = 16000,
    device: str = "cpu",
    max_chunk_sec: float = 30.0,
) -> np.ndarray:
    """Compute 768-d layer-averaged HuBERT acoustic embeddings matching RHAPSODY semantics."""
    if not wav_chunks:
        return np.zeros((0, 768), dtype=np.float32)

    fe, model = get_hubert_model(device=device)
    max_len = int(max_chunk_sec * sr)
    min_len = int(0.25 * sr)
    rows: list[np.ndarray] = []

    dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    for chunk in wav_chunks:
        arr = np.asarray(chunk, dtype=np.float32)
        if len(arr) > max_len:
            arr = arr[:max_len]
        if len(arr) < min_len:
            arr = np.pad(arr, (0, min_len - len(arr)))
        inp = fe(arr, sampling_rate=sr, return_tensors="pt")
        inp = {k: v.to(dev) for k, v in inp.items()}
        with torch.no_grad():
            out = model(**inp)
            # Average over all 13 hidden states and all time frames -> (768,)
            vec = torch.stack(out.hidden_states, dim=0).mean(dim=(0, 1, 2)).cpu().numpy()
        rows.append(np.nan_to_num(vec.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))

    return np.vstack(rows).astype(np.float32)


class HubertSvdExtractor:
    """Train-only StandardScaler + TruncatedSVD compressor for 768-d HuBERT vectors."""

    def __init__(self, n_components: int = HUBERT_SVD_DIM) -> None:
        self.n_components = int(n_components)
        self.scaler = StandardScaler()
        self.svd = TruncatedSVD(n_components=self.n_components, random_state=42)
        self._fitted = False

    def fit(self, train_hubert: np.ndarray) -> "HubertSvdExtractor":
        arr = np.nan_to_num(np.asarray(train_hubert, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        xs = self.scaler.fit_transform(arr)
        actual_k = min(self.n_components, max(1, xs.shape[1] - 1), max(1, xs.shape[0] - 1))
        if actual_k != self.n_components:
            self.svd = TruncatedSVD(n_components=actual_k, random_state=42)
        self.svd.fit(xs)
        self._fitted = True
        return self

    def transform(self, hubert_mat: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("HubertSvdExtractor must be fit on train split before transform().")
        arr = np.nan_to_num(np.asarray(hubert_mat, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        xs = self.scaler.transform(arr)
        proj = self.svd.transform(xs)
        if proj.shape[1] < self.n_components:
            pad = np.zeros((proj.shape[0], self.n_components - proj.shape[1]), dtype=np.float32)
            proj = np.hstack([proj, pad])
        return np.asarray(proj, dtype=np.float32)

    def fit_transform(self, train_hubert: np.ndarray) -> np.ndarray:
        self.fit(train_hubert)
        return self.transform(train_hubert)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "HubertSvdExtractor":
        return joblib.load(path)


def extract_prosody_timing_features(
    segments: Sequence[dict[str, Any]],
    episode_ids: Sequence[str] | None = None,
) -> np.ndarray:
    """Compute 7 timing/prosody features cleanly on both RHAPSODY transcripts and live ASR."""
    n = len(segments)
    if n == 0:
        return np.zeros((0, len(PROSODY_TIMING_NAMES)), dtype=np.float32)

    ep_ids = list(episode_ids) if episode_ids is not None else [str(s.get("episode_id", "ep0")) for s in segments]
    base_rows: list[list[float]] = []

    for s in segments:
        dur = max(float(s.get("duration") or (float(s.get("end", 0.0)) - float(s.get("start", 0.0)))), 0.1)
        wc = len(str(s.get("text", "")).split())
        wps = float(s["words_per_sec"]) if "words_per_sec" in s else float(wc / dur)
        voiced_r = float(s.get("voiced_ratio", min(1.0, max(0.1, wc / max(dur * 2.5, 1.0)))))
        pause_r = float(s.get("pause_ratio", max(0.0, 1.0 - voiced_r)))
        max_pause = float(s.get("max_pause_sec", pause_r * min(dur, 4.0)))
        utt_cnt = len(s.get("utterance_indices", [1]))
        utt_dens = float(s["utterance_density"]) if "utterance_density" in s else float(utt_cnt / dur)
        base_rows.append([wps, voiced_r, pause_r, max_pause, utt_dens])

    mat = np.asarray(base_rows, dtype=np.float32)
    rel = np.zeros((n, 2), dtype=np.float32)
    by_ep: dict[str, list[int]] = {}
    for idx, ep in enumerate(ep_ids):
        by_ep.setdefault(ep, []).append(idx)

    for idxs in by_ep.values():
        sub = mat[idxs][:, [0, 2]]  # words_per_sec and pause_ratio
        mu = np.mean(sub, axis=0)
        sd = np.std(sub, axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        rel[idxs] = (sub - mu) / sd

    return np.hstack([mat, rel]).astype(np.float32)


def assemble_rhapsody_audio_matrix(
    segments: Sequence[dict[str, Any]],
    hubert_svd_feats: np.ndarray,
    episode_ids: Sequence[str] | None = None,
) -> np.ndarray:
    """Concatenate Prosody (7) + Speaker (4) + HuBERT-SVD (32) into 43-d audio/speaker matrix."""
    ep_ids = list(episode_ids) if episode_ids is not None else [str(s.get("episode_id", "ep0")) for s in segments]
    pros = extract_prosody_timing_features(segments, episode_ids=ep_ids)
    spk = extract_speaker_features(segments, episode_ids=ep_ids)
    return np.hstack([pros, spk, np.asarray(hubert_svd_feats, dtype=np.float32)]).astype(np.float32)
