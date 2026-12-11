"""FLEURS multilingual ASR benchmark adapter (google/fleurs, CC-BY-4.0)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import hf_hub_download

from ml.config import PROJECT_ROOT, load_datasets_config
from ml.datasets.base import DatasetStatus


def _raw_fleurs_dir() -> Path:
    cfg = load_datasets_config()
    path = PROJECT_ROOT / cfg["cache_dir"] / "fleurs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_fleurs_tsv(lang_code: str, split: str = "test") -> pd.DataFrame:
    """Download FLEURS metadata TSV for a given language config (en_us, hi_in, te_in)."""
    cfg = load_datasets_config()["datasets"]["fleurs"]
    hf_id = cfg["hf_id"]
    local_dir = _raw_fleurs_dir()
    tsv_rel = f"data/{lang_code}/{split}.tsv"
    tsv_path = hf_hub_download(
        repo_id=hf_id,
        filename=tsv_rel,
        repo_type="dataset",
        local_dir=str(local_dir),
    )
    cols = ["id", "file_name", "raw_transcription", "transcription", "phonemes", "num_samples", "gender"]
    df = pd.read_csv(tsv_path, sep="\t", header=None, names=cols)
    return df


def inspect_fleurs() -> DatasetStatus:
    """Verify FLEURS English, Hindi, and Telugu test TSV metadata directly from Hugging Face."""
    cfg = load_datasets_config()["datasets"]["fleurs"]
    lang_map: dict[str, str] = cfg["languages"]
    counts: dict[str, int] = {}
    sample_cols: list[str] = []
    for short_lang, fleurs_cfg in lang_map.items():
        df = load_fleurs_tsv(fleurs_cfg, split="test")
        counts[f"{short_lang}({fleurs_cfg})"] = len(df)
        sample_cols = list(df.columns)

    return DatasetStatus(
        name="fleurs",
        hf_id=cfg["hf_id"],
        role=cfg["role"],
        gated=False,
        accessible_without_token=True,
        license_info=cfg["license"],
        splits_checked=["test"],
        sample_count=sum(counts.values()),
        schema_columns=sample_cols,
        notes="Test split utterances: " + ", ".join(f"{k}={v}" for k, v in counts.items()),
    )


def stream_fleurs_audio_samples(lang_code: str, split: str = "test", max_samples: int = 25) -> list[dict[str, Any]]:
    """Stream bounded FLEURS audio samples using datasets + soundfile (no torchcodec)."""
    from datasets import Audio, load_dataset
    from ml.datasets.ami import decode_audio_entry

    ds = load_dataset("google/fleurs", lang_code, split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if idx >= max_samples:
            break
        arr, sr = decode_audio_entry(row["audio"])
        out.append(
            {
                "id": row.get("id", idx),
                "transcription": row.get("transcription", ""),
                "raw_transcription": row.get("raw_transcription", ""),
                "audio": {"array": arr, "sampling_rate": sr},
            }
        )
    return out
