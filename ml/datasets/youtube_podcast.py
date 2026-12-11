"""YouTube Podcast Emotion Dynamics adapter (anshulraj10/youtube-podcast-data, MIT)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from ml.config import PROJECT_ROOT, load_datasets_config
from ml.datasets.base import DatasetStatus


def _raw_ypd_dir() -> Path:
    cfg = load_datasets_config()
    path = PROJECT_ROOT / cfg["cache_dir"] / "youtube_podcast_emotion"
    path.mkdir(parents=True, exist_ok=True)
    return path


def inspect_youtube_podcast_emotion() -> DatasetStatus:
    """Download lightweight emotion change-points CSV (1.2 MB) from anshulraj10/youtube-podcast-data (MIT)."""
    cfg = load_datasets_config()["datasets"]["youtube_podcast_emotion"]
    hf_id = cfg["hf_id"]
    local_dir = _raw_ypd_dir()
    csv_path = hf_hub_download(
        repo_id=hf_id,
        filename="processed/emotion_change_points.csv",
        repo_type="dataset",
        local_dir=str(local_dir),
    )
    df = pd.read_csv(csv_path)
    return DatasetStatus(
        name="yt_podcast_emo",
        hf_id=hf_id,
        role=cfg["role"],
        gated=False,
        accessible_without_token=True,
        license_info=cfg["license"],
        splits_checked=["processed/emotion_change_points.csv"],
        sample_count=int(len(df)),
        schema_columns=list(df.columns),
        notes="MIT-licensed podcast emotion change-points (1.2 MB; full dataset.csv is 1.49 GB).",
    )
