"""Heuristic & lexical highlight baselines (Random, Positional Frequency, BM25)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi


class RandomBaseline:
    """Deterministic random highlight probability scorer."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def predict_proba(self, n_samples: int) -> np.ndarray:
        return self.rng.uniform(0.0, 1.0, size=n_samples).astype(np.float32)


class PositionalFrequencyBaseline:
    """Learns highlight prior per relative timeline bin from train split only."""

    def __init__(self, n_bins: int = 20) -> None:
        self.n_bins = n_bins
        self.bin_probs = np.zeros(n_bins, dtype=np.float32)

    def fit(self, rel_positions: np.ndarray, y_train: np.ndarray) -> "PositionalFrequencyBaseline":
        bins = np.clip((rel_positions * self.n_bins).astype(int), 0, self.n_bins - 1)
        global_mean = float(np.mean(y_train)) if len(y_train) else 0.1
        for b in range(self.n_bins):
            mask = bins == b
            self.bin_probs[b] = float(np.mean(y_train[mask])) if np.any(mask) else global_mean
        return self

    def predict_proba(self, rel_positions: np.ndarray) -> np.ndarray:
        bins = np.clip((rel_positions * self.n_bins).astype(int), 0, self.n_bins - 1)
        return self.bin_probs[bins]


class BM25TitleBaseline:
    """Episode-local BM25 relevance of segment text against episode title/query."""

    @staticmethod
    def score_episodes(
        texts: Sequence[str],
        titles: Sequence[str],
        episode_ids: Sequence[str],
    ) -> np.ndarray:
        n = len(texts)
        scores = np.zeros(n, dtype=np.float32)
        by_ep: dict[str, list[int]] = {}
        for i, ep in enumerate(episode_ids):
            by_ep.setdefault(str(ep), []).append(i)

        for idxs in by_ep.values():
            corpus = [(texts[i] or "").lower().split() or ["empty"] for i in idxs]
            bm25 = BM25Okapi(corpus)
            query = (titles[idxs[0]] or "highlight").lower().split() or ["highlight"]
            raw = np.asarray(bm25.get_scores(query), dtype=np.float32)
            max_v = float(np.max(raw))
            min_v = float(np.min(raw))
            norm = (raw - min_v) / (max_v - min_v) if (max_v - min_v) > 1e-8 else np.zeros_like(raw)
            for local_pos, global_idx in enumerate(idxs):
                scores[global_idx] = float(norm[local_pos])
        return scores
