"""Auxiliary MELD-trained emotion & sentiment feature extractor (12 features per segment)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ml.config import PROJECT_ROOT, load_features_config
from ml.features.multilingual_embed import encode_texts_multilingual

EMOTION_LABELS = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
SENTIMENT_LABELS = ["neutral", "positive", "negative"]

EMOTION_FEATURE_NAMES = (
    [f"emo_{e}" for e in EMOTION_LABELS]
    + [f"sent_{s}" for s in SENTIMENT_LABELS]
    + ["emotional_intensity", "emotion_entropy"]
)


def _punctuation_cues(texts: Sequence[str]) -> np.ndarray:
    rows = []
    for t in texts:
        s = t or ""
        n_chars = max(len(s), 1)
        exclam = float(s.count("!"))
        quest = float(s.count("?"))
        upper_ratio = float(sum(1 for c in s if c.isupper())) / n_chars
        log_words = float(np.log1p(len(s.split())))
        rows.append([exclam, quest, upper_ratio, log_words])
    return np.asarray(rows, dtype=np.float32)


class MeldEmotionExtractor:
    """Trained MELD classifier exporting calibrated emotion/intensity probabilities."""

    def __init__(
        self,
        emotion_clf: LogisticRegression,
        sentiment_clf: LogisticRegression,
        scaler: StandardScaler,
    ) -> None:
        self.emotion_clf = emotion_clf
        self.sentiment_clf = sentiment_clf
        self.scaler = scaler

    @staticmethod
    def build_inputs(
        texts: Sequence[str],
        embeddings: np.ndarray | None = None,
        device: str = "cpu",
    ) -> np.ndarray:
        emb = embeddings if embeddings is not None else encode_texts_multilingual(texts, device=device)
        cues = _punctuation_cues(texts)
        return np.hstack([emb, cues]).astype(np.float32)

    def predict_features(
        self,
        texts: Sequence[str],
        embeddings: np.ndarray | None = None,
        device: str = "cpu",
    ) -> np.ndarray:
        """Return (N, 12) emotion/sentiment probabilities + intensity + entropy."""
        if not texts:
            return np.zeros((0, len(EMOTION_FEATURE_NAMES)), dtype=np.float32)
        x = self.build_inputs(texts, embeddings=embeddings, device=device)
        x_scaled = self.scaler.transform(x)

        emo_probs_raw = self.emotion_clf.predict_proba(x_scaled)
        emo_classes = list(self.emotion_clf.classes_)
        emo_probs = np.zeros((len(texts), len(EMOTION_LABELS)), dtype=np.float32)
        for i, lbl in enumerate(EMOTION_LABELS):
            if lbl in emo_classes:
                emo_probs[:, i] = emo_probs_raw[:, emo_classes.index(lbl)]

        sent_probs_raw = self.sentiment_clf.predict_proba(x_scaled)
        sent_classes = list(self.sentiment_clf.classes_)
        sent_probs = np.zeros((len(texts), len(SENTIMENT_LABELS)), dtype=np.float32)
        for i, lbl in enumerate(SENTIMENT_LABELS):
            if lbl in sent_classes:
                sent_probs[:, i] = sent_probs_raw[:, sent_classes.index(lbl)]

        neutral_idx = EMOTION_LABELS.index("neutral")
        intensity = (1.0 - emo_probs[:, neutral_idx]).reshape(-1, 1)
        clipped = np.clip(emo_probs, 1e-7, 1.0)
        entropy = (-np.sum(clipped * np.log(clipped), axis=1) / np.log(len(EMOTION_LABELS))).reshape(-1, 1)
        return np.hstack([emo_probs, sent_probs, intensity, entropy]).astype(np.float32)

    def save(self, artifact_path: Path | None = None) -> Path:
        path = artifact_path or default_emotion_model_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "emotion_clf": self.emotion_clf,
                "sentiment_clf": self.sentiment_clf,
                "scaler": self.scaler,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, artifact_path: Path | None = None) -> "MeldEmotionExtractor":
        path = artifact_path or default_emotion_model_path()
        payload = joblib.load(path)
        return cls(
            emotion_clf=payload["emotion_clf"],
            sentiment_clf=payload["sentiment_clf"],
            scaler=payload["scaler"],
        )


def default_emotion_model_path() -> Path:
    cfg = load_features_config()["emotion"]
    return PROJECT_ROOT / cfg["artifact_dir"] / "emotion_model.joblib"
