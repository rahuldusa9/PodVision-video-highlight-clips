"""Textual, linguistic, Q&A, storytelling, and TF-IDF/SVD feature extractors."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from ml.config import load_features_config

_INTERROGATIVES = {
    "what", "why", "how", "when", "where", "who", "which", "whose",
    "kya", "kyun", "kyon", "kaise", "kab", "kahan", "kaun",
    "enti", "enduku", "ela", "eppudu", "ekkada", "evaru",
}
_FIRST_PERSON = {"i", "me", "my", "mine", "we", "us", "our", "nenu", "naa", "manam", "mein", "hum", "mera"}
_SECOND_PERSON = {"you", "your", "yours", "meeru", "mee", "aap", "tum", "tera"}
_STORY_MARKERS = {
    "story", "remember", "happened", "suddenly", "realized", "secret", "truth",
    "mistake", "lesson", "actually", "honestly", "basically", "imagine", "never",
    "always", "biggest", "reason", "changed", "life", "because", "therefore",
    "asli", "sach", "kahani", "nijanga", "katha", "asalu",
}

LINGUISTIC_FEATURE_NAMES = [
    "word_count_log",
    "char_count_log",
    "avg_word_len",
    "lexical_diversity_ttr",
    "question_mark_count",
    "has_question",
    "exclamation_count",
    "interrogative_ratio",
    "first_person_ratio",
    "second_person_ratio",
    "story_marker_ratio",
    "numeric_token_ratio",
    "qa_adjacent_signal",
    "relative_position",
    "context_cosine_sim",
]


def extract_linguistic_features(
    texts: Sequence[str],
    embeddings: np.ndarray | None = None,
    episode_ids: Sequence[str] | None = None,
    segment_positions: Sequence[float] | None = None,
) -> np.ndarray:
    """Compute 15 language-aware linguistic, storytelling, Q&A, and positional features."""
    n = len(texts)
    if n == 0:
        return np.zeros((0, len(LINGUISTIC_FEATURE_NAMES)), dtype=np.float32)

    ep_ids = list(episode_ids) if episode_ids is not None else ["ep0"] * n

    # Precompute episode-centroid embedding for topic centrality without leakage across episodes
    ep_centroids: dict[str, np.ndarray] = {}
    if embeddings is not None and len(embeddings) == n:
        by_ep: dict[str, list[int]] = {}
        for idx, ep in enumerate(ep_ids):
            by_ep.setdefault(ep, []).append(idx)
        for ep, idxs in by_ep.items():
            mean_vec = np.mean(embeddings[idxs], axis=0)
            norm = np.linalg.norm(mean_vec)
            ep_centroids[ep] = (mean_vec / norm) if norm > 1e-8 else mean_vec

    # First pass to detect questions for adjacent Q->A transition signal
    has_q_flags: list[float] = []
    parsed_rows: list[list[float]] = []

    for i, raw in enumerate(texts):
        txt = raw or ""
        tokens = re.findall(r"[\w\u0900-\u097F\u0C00-\u0C7F]+", txt.lower())
        wc = len(tokens)
        denom = max(wc, 1)
        unique_ratio = len(set(tokens)) / denom if wc > 0 else 0.0
        avg_wlen = float(np.mean([len(t) for t in tokens])) if tokens else 0.0

        q_marks = float(txt.count("?"))
        exclam = float(txt.count("!"))
        interrog_hits = sum(1 for t in tokens if t in _INTERROGATIVES)
        has_q = 1.0 if (q_marks > 0 or interrog_hits > 0) else 0.0
        has_q_flags.append(has_q)

        fp_ratio = sum(1 for t in tokens if t in _FIRST_PERSON) / denom
        sp_ratio = sum(1 for t in tokens if t in _SECOND_PERSON) / denom
        story_ratio = sum(1 for t in tokens if t in _STORY_MARKERS) / denom
        num_ratio = sum(1 for t in tokens if any(c.isdigit() for c in t)) / denom

        rel_pos = float(segment_positions[i]) if segment_positions is not None else (i / max(n - 1, 1))
        ctx_sim = 0.0
        if embeddings is not None and ep_ids[i] in ep_centroids:
            ctx_sim = float(np.dot(embeddings[i], ep_centroids[ep_ids[i]]))

        parsed_rows.append(
            [
                float(np.log1p(wc)),
                float(np.log1p(len(txt))),
                avg_wlen,
                float(unique_ratio),
                q_marks,
                has_q,
                exclam,
                float(interrog_hits / denom),
                float(fp_ratio),
                float(sp_ratio),
                float(story_ratio),
                float(num_ratio),
                0.0,  # placeholder for qa_adjacent_signal
                rel_pos,
                ctx_sim,
            ]
        )

    # Second pass: Q->A signal (same episode, previous segment asked a question and current answers)
    for i in range(n):
        prev_same_ep = i > 0 and ep_ids[i] == ep_ids[i - 1]
        if prev_same_ep and has_q_flags[i - 1] > 0.5 and has_q_flags[i] < 0.5:
            parsed_rows[i][12] = 1.0
        elif has_q_flags[i] > 0.5:
            parsed_rows[i][12] = 0.5

    return np.asarray(parsed_rows, dtype=np.float32)


class TfidfSvdExtractor:
    """Train-only TF-IDF + TruncatedSVD semantic/lexical representation."""

    def __init__(self, max_features: int | None = None, n_components: int | None = None) -> None:
        cfg = load_features_config()["text"]
        self.max_features = int(max_features or cfg["tfidf_max_features"])
        self.n_components = int(n_components or cfg["tfidf_svd_components"])
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[\w\u0900-\u097F\u0C00-\u0C7F]+\b",
        )
        self.svd = TruncatedSVD(n_components=self.n_components, random_state=42)
        self._fitted = False

    def fit(self, train_texts: Sequence[str]) -> "TfidfSvdExtractor":
        cleaned = [t if isinstance(t, str) and t.strip() else "empty" for t in train_texts]
        tfidf = self.vectorizer.fit_transform(cleaned)
        actual_k = min(self.n_components, max(1, tfidf.shape[1] - 1), max(1, tfidf.shape[0] - 1))
        if actual_k != self.n_components:
            self.svd = TruncatedSVD(n_components=actual_k, random_state=42)
        self.svd.fit(tfidf)
        self._fitted = True
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfSvdExtractor must be fit on train split before transform().")
        cleaned = [t if isinstance(t, str) and t.strip() else "empty" for t in texts]
        tfidf = self.vectorizer.transform(cleaned)
        proj = self.svd.transform(tfidf)
        if proj.shape[1] < self.n_components:
            pad = np.zeros((proj.shape[0], self.n_components - proj.shape[1]), dtype=np.float32)
            proj = np.hstack([proj, pad])
        return np.asarray(proj, dtype=np.float32)

    def fit_transform(self, train_texts: Sequence[str]) -> np.ndarray:
        self.fit(train_texts)
        return self.transform(train_texts)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "TfidfSvdExtractor":
        return joblib.load(path)
