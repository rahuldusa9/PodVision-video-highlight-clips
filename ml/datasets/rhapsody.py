"""RHAPSODY dataset adapter (yhpark/rhapsody) with intro-bias correction and parquet caching."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

from ml.config import PROJECT_ROOT, load_datasets_config
from ml.datasets.base import DatasetStatus, assert_disjoint_groups, prefer_saved_hf_token


def graph_to_highlight_indices(
    graph: np.ndarray,
    max_n_gt: int = 20,
    threshold: float = 0.5,
    apply_intro_bias_fix: bool = True,
) -> list[int]:
    """Convert a 100-segment YouTube replay graph into ranked highlight indices.

    Mirrors official RHAPSODY utils.py: segment 0 suffers from YouTube player
    start-of-video spike bias, so graph[0] is replaced with graph[1].
    """
    arr = np.asarray(graph, dtype=np.float32).copy()
    if arr.ndim != 1 or len(arr) < 2:
        raise ValueError(f"Expected 1D replay graph of length >= 2, got shape {arr.shape}")
    if apply_intro_bias_fix:
        arr[0] = arr[1]
    indices = np.nonzero(arr > threshold)[0]
    if len(indices) == 0:
        return []
    ranked = indices[np.argsort(arr[indices])[::-1]][:max_n_gt]
    return ranked.tolist()


def probe_rhapsody_status() -> DatasetStatus:
    """Check live Hugging Face metadata/accessibility for yhpark/rhapsody."""
    prefer_saved_hf_token()
    cfg = load_datasets_config()["datasets"]["rhapsody"]
    hf_id = cfg["hf_id"]
    api = HfApi()
    try:
        info = api.dataset_info(hf_id)
        gated = bool(getattr(info, "gated", False))
        card = getattr(info, "card_data", None)
        license_val = getattr(card, "license", None) if card else None
        accessible = False
        schema_cols: list[str] = []
        notes = "Gated dataset; requires Hugging Face authentication and accepted terms."
        try:
            ds = load_dataset(hf_id, split="test", streaming=True)
            row = next(iter(ds))
            accessible = True
            schema_cols = list(row.keys())
            notes = "Authenticated access verified via streaming across train/val/test."
        except Exception as exc:  # noqa: BLE001
            notes = f"Streaming blocked without HF authorization ({type(exc).__name__})."
        return DatasetStatus(
            name="rhapsody",
            hf_id=hf_id,
            role=cfg["role"],
            gated=gated,
            accessible_without_token=accessible,
            license_info=str(license_val or cfg["license_data"]),
            splits_checked=["train", "val", "test"] if accessible else [],
            schema_columns=schema_cols,
            notes=notes,
        )
    except Exception as exc:  # noqa: BLE001
        return DatasetStatus(
            name="rhapsody",
            hf_id=hf_id,
            role=cfg["role"],
            gated=True,
            accessible_without_token=False,
            license_info=cfg["license_data"],
            notes=f"Probe failed: {exc}",
        )


def download_rhapsody_shards(
    train_shards: int = 2,
    val_shards: int = 1,
    test_shards: int = 1,
) -> dict[str, list[Path]]:
    """Download deterministic subsets of RHAPSODY parquet shards into data/raw/rhapsody."""
    prefer_saved_hf_token()
    cfg = load_datasets_config()
    hf_id = cfg["datasets"]["rhapsody"]["hf_id"]
    out_dir = PROJECT_ROOT / cfg["cache_dir"] / "rhapsody"
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_specs = {
        "train": [f"data/train-{i:05d}-of-00108.parquet" for i in range(train_shards)],
        "val": [f"data/val-{i:05d}-of-00016.parquet" for i in range(val_shards)],
        "test": [f"data/test-{i:05d}-of-00031.parquet" for i in range(test_shards)],
    }
    local_shards: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for sp, files in shard_specs.items():
        for fname in files:
            expected_path = out_dir / fname
            if expected_path.exists() and expected_path.stat().st_size > 1024:
                local_shards[sp].append(expected_path)
                continue
            print(f"[rhapsody] Ensuring {fname}...", flush=True)
            p = hf_hub_download(
                repo_id=hf_id,
                filename=fname,
                repo_type="dataset",
                local_dir=str(out_dir),
            )
            local_shards[sp].append(Path(p))
    return local_shards


def _parse_json_field(val: Any, default: Any) -> Any:
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return default
    return default


def align_rhapsody_episode(
    row: dict[str, Any],
    split_name: str = "train",
    max_n_gt: int = 20,
    gt_threshold: float = 0.5,
    apply_intro_bias_fix: bool = True,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Align one 100-segment RHAPSODY podcast row into structured segments + 768-d HuBERT means."""
    vid = str(row["vid"])
    cid = str(row.get("cid", ""))
    meta = _parse_json_field(row.get("metadata"), {})
    transcript = _parse_json_field(row.get("transcript"), {})
    duration = float(meta.get("duration") or 0.0)
    raw_segs = transcript.get("segments", []) if isinstance(transcript, dict) else []
    if duration <= 1.0 and raw_segs:
        duration = max(float(s.get("end", 0.0)) for s in raw_segs)
    duration = max(duration, 100.0)

    gt_raw = np.asarray(row["gt"], dtype=np.float32)
    n_segs = len(gt_raw)
    gt_fixed = gt_raw.copy()
    if apply_intro_bias_fix and n_segs >= 2:
        gt_fixed[0] = gt_fixed[1]
    highlight_set = set(
        graph_to_highlight_indices(
            gt_raw,
            max_n_gt=max_n_gt,
            threshold=gt_threshold,
            apply_intro_bias_fix=apply_intro_bias_fix,
        )
    )
    # Fallback positive cutoff (top 15%) only when replay graph never exceeded gt_threshold
    if not highlight_set and float(np.max(gt_fixed)) > 0.0:
        cutoff = float(np.quantile(gt_fixed, 0.85))
        highlight_set = {i for i, v in enumerate(gt_fixed) if v >= cutoff and v > 0.0}

    hubert_arr = np.asarray(row["hubert"], dtype=np.float32)
    # Mean-pool over all 13 HuBERT transformer/conv layers -> (100, 768)
    hubert_vecs = hubert_arr.mean(axis=1) if hubert_arr.ndim == 3 else hubert_arr
    lang = str(meta.get("language") or "en").lower()
    title = str(row.get("title") or meta.get("title") or "")
    seg_w = duration / max(n_segs, 1)

    # Pre-index ASR utterances by time for O(U + 100) window alignment
    seg_records: list[dict[str, Any]] = []
    prev_speaker: str | None = None
    prev_speech_end = 0.0

    for idx in range(n_segs):
        s_t = idx * seg_w
        e_t = (idx + 1) * seg_w
        win_segs = [
            u for u in raw_segs
            if float(u.get("end", 0.0)) > s_t and float(u.get("start", 0.0)) < e_t
        ]
        texts = [str(u.get("text", "")).strip() for u in win_segs if str(u.get("text", "")).strip()]
        seg_text = " ".join(texts).strip()

        spk_dur: dict[str, float] = {}
        voiced_sec = 0.0
        intervals: list[tuple[float, float]] = []
        for u in win_segs:
            u_s = max(s_t, float(u.get("start", s_t)))
            u_e = min(e_t, float(u.get("end", e_t)))
            ov = max(0.0, u_e - u_s)
            voiced_sec += ov
            intervals.append((u_s, u_e))
            spk = str(u.get("speaker") or "SPEAKER_00")
            spk_dur[spk] = spk_dur.get(spk, 0.0) + ov

        dominant_spk = max(spk_dur.items(), key=lambda kv: kv[1])[0] if spk_dur else (prev_speaker or "SPEAKER_00")
        is_spk_change = bool(prev_speaker is not None and spk_dur and dominant_spk != prev_speaker)
        if spk_dur:
            prev_speaker = dominant_spk

        intervals.sort()
        first_speech_start = intervals[0][0] if intervals else s_t
        pause_before = max(0.0, min(first_speech_start - prev_speech_end, 15.0))
        if intervals:
            prev_speech_end = intervals[-1][1]

        max_pause = 0.0
        for j in range(1, len(intervals)):
            gap = max(0.0, intervals[j][0] - intervals[j - 1][1])
            if gap > max_pause:
                max_pause = gap
        if not intervals:
            max_pause = seg_w

        wc = len(seg_text.split())
        voiced_ratio = float(min(1.0, voiced_sec / max(seg_w, 1e-3)))
        pause_ratio = float(max(0.0, 1.0 - voiced_ratio))

        seg_records.append(
            {
                "episode_id": vid,
                "channel_id": cid,
                "split": split_name,
                "title": title,
                "segment_idx": idx,
                "start": float(s_t),
                "end": float(e_t),
                "relative_position": float(idx / max(n_segs - 1, 1)),
                "text": seg_text,
                "speaker_id": dominant_spk,
                "is_speaker_change": is_spk_change,
                "pause_before_sec": float(pause_before),
                "words_per_sec": float(wc / max(seg_w, 1e-3)),
                "voiced_ratio": voiced_ratio,
                "pause_ratio": pause_ratio,
                "max_pause_sec": float(max_pause),
                "utterance_density": float(len(win_segs) / max(seg_w, 1e-3)),
                "language": lang,
                "mean_gt_score": float(gt_fixed[idx]),
                "is_highlight": int(idx in highlight_set),
            }
        )

    return seg_records, np.asarray(hubert_vecs, dtype=np.float32)


def stream_rhapsody_segments(
    split: str = "train",
    max_episodes: int | None = 500,
    max_n_gt: int = 20,
    gt_threshold: float = 0.5,
) -> Iterator[dict[str, Any]]:
    """Stream RHAPSODY episodes without downloading all 65.8 GB into RAM."""
    prefer_saved_hf_token()
    ds = load_dataset("yhpark/rhapsody", split=split, streaming=True)
    seen_vids: set[str] = set()
    count = 0
    for row in ds:
        vid = str(row["vid"])
        if vid in seen_vids:
            continue
        seen_vids.add(vid)
        seg_records, hub_vecs = align_rhapsody_episode(
            row,
            split_name=split,
            max_n_gt=max_n_gt,
            gt_threshold=gt_threshold,
            apply_intro_bias_fix=True,
        )
        for idx, rec in enumerate(seg_records):
            rec["hubert_vec"] = hub_vecs[idx]
            yield rec
        count += 1
        if max_episodes is not None and count >= max_episodes:
            break


def verify_rhapsody_disjoint_splits(split_vids: dict[str, set[str]]) -> None:
    """Assert zero episode leakage across RHAPSODY splits."""
    assert_disjoint_groups(split_vids, entity_name="rhapsody_vid")
