"""Shared multilingual sentence-embedding extractor for CPU and T4 GPU."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from ml.config import load_features_config

_MODEL_CACHE: dict[tuple[str, str], SentenceTransformer] = {}


def get_multilingual_encoder(
    model_name: str | None = None,
    device: str = "cpu",
) -> SentenceTransformer:
    """Return a cached multilingual SentenceTransformer instance."""
    cfg = load_features_config()["text"]
    name = model_name or cfg["multilingual_encoder"]
    key = (name, device)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = SentenceTransformer(name, device=device)
    return _MODEL_CACHE[key]


def encode_texts_multilingual(
    texts: Sequence[str],
    device: str = "cpu",
    batch_size: int | None = None,
    model_name: str | None = None,
) -> np.ndarray:
    """Encode texts into L2-normalized float32 multilingual embeddings (N x 384)."""
    if not texts:
        dim = int(load_features_config()["text"]["embedding_dim"])
        return np.zeros((0, dim), dtype=np.float32)

    cfg = load_features_config()["text"]
    bs = batch_size or (cfg["batch_size_gpu"] if device == "cuda" else cfg["batch_size_cpu"])
    encoder = get_multilingual_encoder(model_name=model_name, device=device)
    cleaned = [t.strip() if isinstance(t, str) and t.strip() else "[silence]" for t in texts]
    emb = encoder.encode(
        cleaned,
        batch_size=int(bs),
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(emb, dtype=np.float32)
