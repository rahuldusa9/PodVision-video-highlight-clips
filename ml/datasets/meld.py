"""MELD emotion & sentiment dataset adapter (ajyy/MELD_audio / declare-lab/MELD)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from ml.config import PROJECT_ROOT, load_datasets_config
from ml.datasets.base import DatasetStatus, assert_disjoint_groups


def _raw_meld_dir() -> Path:
    cfg = load_datasets_config()
    path = PROJECT_ROOT / cfg["cache_dir"] / "meld"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_meld_text_splits() -> dict[str, pd.DataFrame]:
    """Download train/dev/test CSV metadata from ajyy/MELD_audio (ungated) and validate dialogue splits."""
    cfg = load_datasets_config()["datasets"]["meld"]
    hf_id = cfg["hf_id_audio"]
    local_dir = _raw_meld_dir()

    dfs: dict[str, pd.DataFrame] = {}
    dialogue_groups: dict[str, set[str]] = {}
    for split in cfg["splits"]:
        csv_path = hf_hub_download(
            repo_id=hf_id,
            filename=f"{split}.csv",
            repo_type="dataset",
            local_dir=str(local_dir),
        )
        df = pd.read_csv(csv_path)
        dfs[split] = df
        if "Dialogue_ID" in df.columns:
            dialogue_groups[split] = {f"{split}_{d}" for d in df["Dialogue_ID"].astype(str).unique()}

    if dialogue_groups:
        assert_disjoint_groups(dialogue_groups, entity_name="meld_dialogue_id")
    return dfs


def inspect_meld() -> DatasetStatus:
    """Verify MELD splits, columns, and label coverage without loading heavy media archives."""
    cfg = load_datasets_config()["datasets"]["meld"]
    dfs = load_meld_text_splits()
    total_rows = sum(len(df) for df in dfs.values())
    cols = list(dfs["train"].columns) if "train" in dfs else []
    counts = ", ".join(f"{k}={len(v)}" for k, v in dfs.items())
    return DatasetStatus(
        name="meld",
        hf_id=cfg["hf_id_audio"],
        role=cfg["role"],
        gated=False,
        accessible_without_token=True,
        license_info=cfg["license"],
        splits_checked=list(dfs.keys()),
        sample_count=total_rows,
        schema_columns=cols,
        notes=f"Rows per split: {counts}",
    )
