"""Stage 2C unit tests for MeldEmotionExtractor output shape and probability invariants."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ml.features.emotion_extractor import (
    EMOTION_FEATURE_NAMES,
    EMOTION_LABELS,
    SENTIMENT_LABELS,
    MeldEmotionExtractor,
)


def test_emotion_extractor_output_contract() -> None:
    rng = np.random.default_rng(42)
    n_train = 60
    fake_emb = rng.normal(size=(n_train, 384)).astype(np.float32)
    texts = ["Wow! That was incredible!" if i % 2 == 0 else "Okay, let us move on." for i in range(n_train)]
    x_train = MeldEmotionExtractor.build_inputs(texts, embeddings=fake_emb)

    scaler = StandardScaler().fit(x_train)
    x_s = scaler.transform(x_train)
    y_emo = [EMOTION_LABELS[i % len(EMOTION_LABELS)] for i in range(n_train)]
    y_sent = [SENTIMENT_LABELS[i % len(SENTIMENT_LABELS)] for i in range(n_train)]

    emo_clf = LogisticRegression(max_iter=200).fit(x_s, y_emo)
    sent_clf = LogisticRegression(max_iter=200).fit(x_s, y_sent)
    extractor = MeldEmotionExtractor(emo_clf, sent_clf, scaler)

    feats = extractor.predict_features(texts[:4], embeddings=fake_emb[:4])
    assert feats.shape == (4, len(EMOTION_FEATURE_NAMES))
    assert np.all(feats >= 0.0)
    assert np.allclose(np.sum(feats[:, :7], axis=1), 1.0, atol=1e-4)
    assert np.allclose(np.sum(feats[:, 7:10], axis=1), 1.0, atol=1e-4)
