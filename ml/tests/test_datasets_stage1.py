"""Stage 1 unit tests for dataset adapters, config loading, and leakage guards."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from ml.config import load_datasets_config, load_features_config, load_train_config
from ml.datasets.base import assert_disjoint_groups
from ml.datasets.mrhisum import build_mrhisum_segments_from_gt
from ml.datasets.rhapsody import graph_to_highlight_indices


def test_configs_load_cleanly() -> None:
    ds_cfg = load_datasets_config()
    feat_cfg = load_features_config()
    cpu_cfg = load_train_config("cpu")
    t4_cfg = load_train_config("t4")

    assert "rhapsody" in ds_cfg["datasets"]
    assert "mrhisum" in ds_cfg["datasets"]
    assert feat_cfg["asr"]["cpu_compute_type"] == "int8"
    assert cpu_cfg["runtime"]["device"] == "cpu"
    assert t4_cfg["runtime"]["device"] == "cuda"


def test_assert_disjoint_groups_detects_leakage() -> None:
    clean = {"train": {"ep1", "ep2"}, "val": {"ep3"}, "test": {"ep4"}}
    assert_disjoint_groups(clean, entity_name="episode_id")

    leaky = {"train": {"ep1", "ep2"}, "test": {"ep2", "ep4"}}
    with pytest.raises(AssertionError, match="Data leakage detected"):
        assert_disjoint_groups(leaky, entity_name="episode_id")


def test_rhapsody_intro_bias_correction() -> None:
    graph = np.zeros(100, dtype=np.float32)
    graph[0] = 0.99  # artificial intro spike
    graph[1] = 0.05
    graph[42] = 0.85
    graph[77] = 0.65

    fixed = graph_to_highlight_indices(graph, max_n_gt=20, threshold=0.5, apply_intro_bias_fix=True)
    assert fixed == [42, 77]
    assert 0 not in fixed

    unfixed = graph_to_highlight_indices(graph, max_n_gt=20, threshold=0.5, apply_intro_bias_fix=False)
    assert unfixed[0] == 0


def test_mrhisum_segment_builder_offline(tmp_path: Path) -> None:
    h5_path = tmp_path / "synthetic_gt.h5"
    with h5py.File(h5_path, "w") as h5:
        grp = h5.create_group("vid_001")
        scores = np.zeros(60, dtype=np.float32)
        scores[15:30] = 0.9
        summary = np.zeros(60, dtype=np.int32)
        summary[15:30] = 1
        grp.create_dataset("gt_score", data=scores)
        grp.create_dataset("gt_summary", data=summary)

    df = build_mrhisum_segments_from_gt(h5_path, ["vid_001"], segment_seconds=15, top_pct=0.25)
    assert len(df) == 4
    assert df.loc[df["start_sec"] == 15.0, "is_highlight"].iloc[0] == 1
    assert df["is_highlight"].sum() == 1
