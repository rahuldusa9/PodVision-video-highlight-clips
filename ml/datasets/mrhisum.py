"""Mr. HiSum open highlight dataset adapter (hminjeong/TripleSumm-Mr.HiSum, CC-BY-4.0)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from ml.config import PROJECT_ROOT, load_datasets_config
from ml.datasets.base import DatasetStatus, assert_disjoint_groups


def _raw_mrhisum_dir() -> Path:
    cfg = load_datasets_config()
    path = PROJECT_ROOT / cfg["cache_dir"] / "mrhisum"
    path.mkdir(parents=True, exist_ok=True)
    return path


def download_mrhisum_core(include_heavy_features: bool = False) -> dict[str, Path]:
    """Download open Mr. HiSum metadata, split map, and ground-truth HDF5 (zero token needed).

    Note: The pre-extracted feature HDF5s (AST/RoBERTa/InceptionV3) are ~19-25 GB each,
    so they are skipped by default for 16 GB RAM CPU environments.
    """
    cfg = load_datasets_config()["datasets"]["mrhisum"]
    hf_id = cfg["hf_id"]
    local_dir = _raw_mrhisum_dir()

    keys_to_fetch = ["metadata", "splits", "gt"]
    if include_heavy_features:
        keys_to_fetch.extend(["feat_audio_ast", "feat_text_roberta"])

    paths: dict[str, Path] = {}
    for key in keys_to_fetch:
        filename = cfg["files"][key]
        downloaded = hf_hub_download(
            repo_id=hf_id,
            filename=filename,
            repo_type="dataset",
            local_dir=str(local_dir),
        )
        paths[key] = Path(downloaded)
    return paths


def load_mrhisum_metadata_and_splits(paths: dict[str, Path] | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Load Mr. HiSum metadata CSV and official split JSON, verifying split disjointness."""
    if paths is None:
        paths = download_mrhisum_core(include_heavy_features=False)
    meta_df = pd.read_csv(paths["metadata"])
    with paths["splits"].open("r", encoding="utf-8") as fh:
        splits = json.load(fh)

    split_sets = {split_name: set(map(str, ids)) for split_name, ids in splits.items()}
    assert_disjoint_groups(split_sets, entity_name="mrhisum_video_id")
    return meta_df, splits


def build_mrhisum_segments_from_gt(
    gt_h5_path: Path,
    video_ids: list[str],
    segment_seconds: int = 15,
    top_pct: float = 0.15,
) -> pd.DataFrame:
    """Slice 1-Hz Mr. HiSum gt_score timelines into fixed-duration segments cleanly."""
    rows: list[dict[str, Any]] = []
    with h5py.File(gt_h5_path, "r") as h5:
        for vid in video_ids:
            if vid not in h5:
                continue
            grp = h5[vid]
            gt_score = np.asarray(grp["gt_score"][:], dtype=np.float32)
            gt_summary = np.asarray(grp["gt_summary"][:], dtype=np.int32)
            n_sec = len(gt_score)
            if n_sec == 0:
                continue

            seg_scores: list[float] = []
            seg_rows: list[dict[str, Any]] = []
            for start in range(0, n_sec, segment_seconds):
                end = min(start + segment_seconds, n_sec)
                if end - start < 3:
                    continue
                score_slice = gt_score[start:end]
                summary_slice = gt_summary[start:end]
                mean_score = float(np.mean(score_slice))
                seg_scores.append(mean_score)
                seg_rows.append(
                    {
                        "video_id": vid,
                        "start_sec": float(start),
                        "end_sec": float(end),
                        "mean_gt_score": mean_score,
                        "max_gt_score": float(np.max(score_slice)),
                        "summary_ratio": float(np.mean(summary_slice)),
                    }
                )
            if not seg_rows:
                continue
            cutoff = float(np.quantile(seg_scores, max(0.0, 1.0 - top_pct)))
            for r in seg_rows:
                r["is_highlight"] = int(r["mean_gt_score"] >= cutoff and r["mean_gt_score"] > 0.0)
                rows.append(r)
    return pd.DataFrame(rows)


def inspect_mrhisum(max_gt_videos: int = 200) -> DatasetStatus:
    """Download core Mr. HiSum metadata/splits/GT and verify schema + split integrity."""
    cfg = load_datasets_config()["datasets"]["mrhisum"]
    paths = download_mrhisum_core(include_heavy_features=False)
    meta_df, splits = load_mrhisum_metadata_and_splits(paths)

    sample_ids = [str(v) for v in splits.get("train_keys", splits.get("train", []))[:max_gt_videos]]
    seg_df = build_mrhisum_segments_from_gt(paths["gt"], sample_ids)
    pos_rate = float(seg_df["is_highlight"].mean()) if len(seg_df) > 0 else 0.0

    return DatasetStatus(
        name="mrhisum",
        hf_id=cfg["hf_id"],
        role=cfg["role"],
        gated=False,
        accessible_without_token=True,
        license_info=cfg["license"],
        splits_checked=list(splits.keys()),
        sample_count=int(len(meta_df)),
        schema_columns=list(meta_df.columns),
        notes=(
            f"Split counts: "
            + ", ".join(f"{k}={len(v)}" for k, v in splits.items())
            + f"; sampled {len(seg_df)} segments ({pos_rate:.1%} highlight) from {len(sample_ids)} GT videos."
        ),
    )
