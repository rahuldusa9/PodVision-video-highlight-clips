"""Stage 3 unit tests for features, anti-leakage TF-IDF, FusionNet, and ranking metrics."""

from __future__ import annotations

import numpy as np
import pytest

from ml.features.audio_features import AUDIO_FEATURE_NAMES, extract_segment_audio_features
from ml.features.hubert_features import HubertSvdExtractor, RHAPSODY_AUDIO_FEATURE_NAMES, assemble_rhapsody_audio_matrix
from ml.features.text_features import LINGUISTIC_FEATURE_NAMES, TfidfSvdExtractor, extract_linguistic_features
from ml.models.evaluate import evaluate_ranking_and_classification, ndcg_at_k
from ml.models.fusion_net import FusionHighlightModel


def test_tfidf_svd_requires_fit_before_transform() -> None:
    ext = TfidfSvdExtractor(max_features=64, n_components=8)
    with pytest.raises(RuntimeError, match="fit on train"):
        ext.transform(["hello podcast"])
    mat = ext.fit_transform(["podcast highlight machine learning", "another episode about ai", "storytelling tip"])
    assert mat.shape == (3, 8)


def test_linguistic_and_audio_feature_shapes() -> None:
    texts = ["Why did that happen?", "Because we made a huge mistake in production!"]
    emb = np.ones((2, 384), dtype=np.float32) / np.sqrt(384.0)
    ling = extract_linguistic_features(texts, embeddings=emb, episode_ids=["ep1", "ep1"], segment_positions=[0.1, 0.2])
    assert ling.shape == (2, len(LINGUISTIC_FEATURE_NAMES))
    assert ling[1, 12] == 1.0  # Q->A signal on segment following a question

    wav = 0.2 * np.sin(2 * np.pi * 150.0 * np.linspace(0, 2.0, 32000, endpoint=False)).astype(np.float32)
    af = extract_segment_audio_features(wav, sr=16000, word_count=10)
    assert af.shape == (len(AUDIO_FEATURE_NAMES),)
    assert np.all(np.isfinite(af))

    hub_ext = HubertSvdExtractor(n_components=32)
    with pytest.raises(RuntimeError, match="fit on train"):
        hub_ext.transform(np.zeros((2, 768), dtype=np.float32))
    hub_proj = hub_ext.fit_transform(np.random.default_rng(1).normal(size=(40, 768)).astype(np.float32))
    aud_mat = assemble_rhapsody_audio_matrix(
        [{"episode_id": "ep1", "start": 0.0, "end": 15.0, "text": "hello world", "speaker_id": "SPEAKER_00"} for _ in range(40)],
        hub_proj,
    )
    assert aud_mat.shape == (40, len(RHAPSODY_AUDIO_FEATURE_NAMES))


def test_ranking_metrics_and_fusion_net_smoke() -> None:
    y_true = np.array([1, 0, 0, 1, 0, 0, 1, 0])
    y_prob = np.array([0.9, 0.2, 0.1, 0.8, 0.3, 0.4, 0.7, 0.05])
    ep_ids = ["e1", "e1", "e1", "e1", "e2", "e2", "e2", "e2"]
    metrics = evaluate_ranking_and_classification(y_true, y_prob, ep_ids, k_values=(2,))
    assert metrics["pr_auc"] == 1.0
    assert metrics["precision_at_2"] == 0.75
    assert ndcg_at_k(np.array([1.0, 0.0, 0.0]), np.array([0.9, 0.2, 0.1]), 2) == 1.0

    rng = np.random.default_rng(7)
    x_tr = rng.normal(size=(40, 20)).astype(np.float32)
    y_tr = np.array([1 if i % 5 == 0 else 0 for i in range(40)], dtype=np.int32)
    x_va = rng.normal(size=(16, 20)).astype(np.float32)
    y_va = np.array([1 if i % 4 == 0 else 0 for i in range(16)], dtype=np.int32)
    model = FusionHighlightModel(text_dim=10, audio_dim=6, emotion_dim=4, cfg={"epochs": 3, "hidden_dim": 16})
    model.fit(x_tr, y_tr, x_va, y_va)
    preds = model.predict_proba(x_va)
    assert preds.shape == (16,)
    assert np.all((preds >= 0.0) & (preds <= 1.0))
