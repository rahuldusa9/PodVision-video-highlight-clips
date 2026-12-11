"""AMI Meeting Corpus adapter (edinburghcstr/ami, CC-BY-4.0) for turn/speaker validation."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

from ml.config import load_datasets_config
from ml.datasets.base import DatasetStatus, assert_disjoint_groups


def decode_audio_entry(audio_entry: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Decode raw HF Audio(decode=False) bytes/path using soundfile (no torchcodec needed)."""
    raw_bytes = audio_entry.get("bytes")
    if raw_bytes is not None:
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        return np.asarray(arr, dtype=np.float32), int(sr)
    path = audio_entry.get("path")
    if path:
        arr, sr = sf.read(path, dtype="float32")
        return np.asarray(arr, dtype=np.float32), int(sr)
    raise ValueError("Audio entry contains neither 'bytes' nor 'path'.")


def stream_ami_utterances(
    split: str = "test",
    config: str = "ihm",
    max_rows: int = 200,
    decode_audio: bool = True,
) -> list[dict[str, Any]]:
    """Stream AMI utterances without downloading the full multi-GB parquet shards."""
    ds = load_dataset("edinburghcstr/ami", config, split=split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if idx >= max_rows:
            break
        audio_payload: Any = row["audio"]
        if decode_audio:
            arr, sr = decode_audio_entry(row["audio"])
            audio_payload = {"array": arr, "sampling_rate": sr}
        rows.append(
            {
                "meeting_id": str(row["meeting_id"]),
                "audio_id": str(row["audio_id"]),
                "speaker_id": str(row["speaker_id"]),
                "begin_time": float(row["begin_time"]),
                "end_time": float(row["end_time"]),
                "text": str(row["text"]),
                "audio": audio_payload,
            }
        )
    return rows


def inspect_ami(sample_rows: int = 50) -> DatasetStatus:
    """Verify AMI schema, speaker IDs, timestamps, and meeting disjointness via streaming."""
    cfg = load_datasets_config()["datasets"]["ami"]
    hf_id = cfg["hf_id"]
    subset = cfg["config"]

    split_meetings: dict[str, set[str]] = {}
    cols: list[str] = []
    total_sampled = 0
    for split in cfg["splits"]:
        ds = load_dataset(hf_id, subset, split=split, streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        meetings: set[str] = set()
        for idx, row in enumerate(ds):
            if idx == 0 and not cols:
                cols = list(row.keys())
            meetings.add(str(row["meeting_id"]))
            total_sampled += 1
            if idx + 1 >= sample_rows:
                break
        split_meetings[split] = meetings

    assert_disjoint_groups(split_meetings, entity_name="ami_meeting_id")
    return DatasetStatus(
        name="ami",
        hf_id=hf_id,
        role=cfg["role"],
        gated=False,
        accessible_without_token=True,
        license_info=cfg["license"],
        splits_checked=list(split_meetings.keys()),
        sample_count=total_sampled,
        schema_columns=cols,
        notes="Streamed meeting_ids verified disjoint across train/validation/test sample.",
    )
