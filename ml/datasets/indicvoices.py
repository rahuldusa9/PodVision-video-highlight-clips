"""IndicVoices dataset adapter (ai4bharat/IndicVoices, CC-BY-4.0, gated)."""

from __future__ import annotations

from typing import Any

import numpy as np
from datasets import Audio, load_dataset
from huggingface_hub import HfApi

from ml.config import load_datasets_config
from ml.datasets.ami import decode_audio_entry
from ml.datasets.base import DatasetStatus, prefer_saved_hf_token


def probe_indicvoices_status() -> DatasetStatus:
    """Check whether ai4bharat/IndicVoices is accessible in the current environment."""
    prefer_saved_hf_token()
    cfg = load_datasets_config()["datasets"]["indicvoices"]
    hf_id = cfg["hf_id"]
    api = HfApi()
    try:
        info = api.dataset_info(hf_id)
        gated = bool(getattr(info, "gated", False))
        accessible = False
        cols: list[str] = []
        notes = "Gated dataset; requires Hugging Face authentication and accepted terms."
        try:
            ds = load_dataset(hf_id, "hindi", split="valid", streaming=True)
            for col in ("audio_filepath", "audio"):
                if col in ds.features:
                    ds = ds.cast_column(col, Audio(decode=False))
            row = next(iter(ds))
            accessible = True
            cols = list(row.keys())
            notes = f"Authenticated streaming verified (sample lang={row.get('lang', 'hi')})."
        except Exception as exc:  # noqa: BLE001
            notes = f"Streaming blocked or failed ({type(exc).__name__}: {exc})."
        return DatasetStatus(
            name="indicvoices",
            hf_id=hf_id,
            role=cfg["role"],
            gated=gated,
            accessible_without_token=accessible,
            license_info=cfg["license"],
            splits_checked=["valid"] if accessible else [],
            schema_columns=cols,
            notes=notes,
        )
    except Exception as exc:  # noqa: BLE001
        return DatasetStatus(
            name="indicvoices",
            hf_id=hf_id,
            role=cfg["role"],
            gated=True,
            accessible_without_token=False,
            license_info=cfg["license"],
            notes=f"Probe failed: {exc}",
        )


def sample_indicvoices_asr(
    language: str = "hindi",
    split: str = "valid",
    max_samples: int = 8,
) -> list[dict[str, Any]]:
    """Stream up to max_samples spontaneous Indian speech samples decoded to 16 kHz mono."""
    prefer_saved_hf_token()
    cfg = load_datasets_config()["datasets"]["indicvoices"]
    ds = load_dataset(cfg["hf_id"], language, split=split, streaming=True)
    audio_col = "audio_filepath" if "audio_filepath" in ds.features else "audio"
    ds = ds.cast_column(audio_col, Audio(decode=False))

    items: list[dict[str, Any]] = []
    for row in ds:
        wav, sr = decode_audio_entry(row[audio_col], target_sr=16000)
        ref = str(row.get("normalized") or row.get("text") or "").strip()
        if not ref or len(wav) < 4000:
            continue
        items.append(
            {
                "audio": np.asarray(wav, dtype=np.float32),
                "sr": sr,
                "reference": ref,
                "language": language,
                "scenario": str(row.get("scenario", "")),
            }
        )
        if len(items) >= max_samples:
            break
    return items
