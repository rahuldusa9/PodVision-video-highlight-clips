"""Stage 3A: Build leak-free multimodal feature matrices from RHAPSODY (default) or Mr. HiSum."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from engine.asr import detect_language_and_codeswitch
from engine.diarization import SpeakerDiarizer, load_mono_16k
from ml.config import PROJECT_ROOT, load_datasets_config
from ml.datasets.base import assert_disjoint_groups
from ml.datasets.mrhisum import (
    build_mrhisum_segments_from_gt,
    download_mrhisum_core,
    load_mrhisum_metadata_and_splits,
)
from ml.datasets.rhapsody import align_rhapsody_episode, download_rhapsody_shards
from ml.features.audio_features import (
    AUDIO_FEATURE_NAMES,
    AUDIO_REL_FEATURE_NAMES,
    add_episode_relative_audio_features,
    extract_segment_audio_features,
)
from ml.features.emotion_extractor import (
    EMOTION_FEATURE_NAMES,
    MeldEmotionExtractor,
    default_emotion_model_path,
)
from ml.features.hubert_features import (
    HUBERT_SVD_DIM,
    RHAPSODY_AUDIO_FEATURE_NAMES,
    HubertSvdExtractor,
    assemble_rhapsody_audio_matrix,
)
from ml.features.multilingual_embed import encode_texts_multilingual
from ml.features.speaker_features import SPEAKER_FEATURE_NAMES, extract_speaker_features
from ml.features.text_features import (
    LINGUISTIC_FEATURE_NAMES,
    TfidfSvdExtractor,
    extract_linguistic_features,
)


def build_rhapsody_multimodal_dataset(
    train_shards: int = 2,
    val_shards: int = 1,
    test_shards: int = 1,
    max_train_episodes: int = 120,
    max_val_episodes: int = 50,
    max_test_episodes: int = 60,
    device: str = "cpu",
) -> Path:
    """Build leak-free train/val/test multimodal feature store from cached RHAPSODY parquet shards."""
    t0 = time.perf_counter()
    cfg = load_datasets_config()
    rh_cfg = cfg["datasets"]["rhapsody"]
    out_dir = PROJECT_ROOT / cfg["processed_dir"] / "rhapsody_multimodal"
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_paths = download_rhapsody_shards(
        train_shards=train_shards,
        val_shards=val_shards,
        test_shards=test_shards,
    )
    split_limits = {"train": max_train_episodes, "val": max_val_episodes, "test": max_test_episodes}
    split_dfs: dict[str, pd.DataFrame] = {}
    split_hubert: dict[str, np.ndarray] = {}
    seen_vids: set[str] = set()

    for sp_name, paths in shard_paths.items():
        lim = split_limits[sp_name]
        rows: list[dict[str, Any]] = []
        hub_list: list[np.ndarray] = []
        ep_cnt = 0

        for sp_file in paths:
            if ep_cnt >= lim:
                break
            pf = pq.ParquetFile(sp_file)
            for batch in pf.iter_batches(batch_size=16, columns=["vid", "cid", "gt", "title", "metadata", "transcript", "hubert"]):
                for pq_row in batch.to_pylist():
                    if ep_cnt >= lim:
                        break
                    vid = str(pq_row["vid"])
                    if vid in seen_vids:
                        continue
                    seen_vids.add(vid)
                    segs, hub_vecs = align_rhapsody_episode(
                        pq_row,
                        split_name=sp_name,
                        max_n_gt=int(rh_cfg["max_n_gt"]),
                        gt_threshold=float(rh_cfg["gt_threshold"]),
                        apply_intro_bias_fix=bool(rh_cfg["apply_intro_bias_fix"]),
                    )
                    # Keep episodes with usable ASR text coverage (>= 20 non-empty segments)
                    non_empty = sum(1 for s in segs if len(str(s["text"]).strip()) > 3)
                    if non_empty < 20:
                        continue
                    rows.extend(segs)
                    hub_list.append(hub_vecs)
                    ep_cnt += 1
                if ep_cnt >= lim:
                    break

        split_dfs[sp_name] = pd.DataFrame(rows)
        split_hubert[sp_name] = np.vstack(hub_list).astype(np.float32) if hub_list else np.zeros((0, 768), dtype=np.float32)
        pos_rate = float(split_dfs[sp_name]["is_highlight"].mean()) if rows else 0.0
        print(
            f"[build-features] RHAPSODY {sp_name}: {ep_cnt} podcasts, {len(rows)} segments, "
            f"positive rate={pos_rate:.2%}",
            flush=True,
        )

    assert_disjoint_groups(
        {k: set(v["episode_id"].astype(str)) for k, v in split_dfs.items()},
        entity_name="rhapsody_episode_id",
    )
    train_cids = set(split_dfs["train"]["channel_id"].astype(str))
    val_cid_overlap = len(train_cids.intersection(set(split_dfs["val"]["channel_id"].astype(str))))
    test_cid_overlap = len(train_cids.intersection(set(split_dfs["test"]["channel_id"].astype(str))))
    print(f"[build-features] RHAPSODY channel overlap vs train: val={val_cid_overlap}, test={test_cid_overlap}", flush=True)

    emo_path = default_emotion_model_path()
    if not emo_path.exists():
        raise FileNotFoundError(f"MELD emotion artifact missing at {emo_path}. Run Stage 2C first.")
    emo_extractor = MeldEmotionExtractor.load(emo_path)

    # Fit TF-IDF SVD and HuBERT SVD strictly on training split
    train_texts = split_dfs["train"]["text"].fillna("").astype(str).tolist()
    tfidf_svd = TfidfSvdExtractor()
    tfidf_svd.fit(train_texts)
    tfidf_svd.save(out_dir / "tfidf_svd.joblib")

    hubert_svd = HubertSvdExtractor(n_components=HUBERT_SVD_DIM)
    hubert_svd.fit(split_hubert["train"])
    hubert_svd.save(out_dir / "hubert_svd.joblib")

    text_names = (
        [f"emb_{i}" for i in range(384)]
        + [f"tfidf_svd_{i}" for i in range(tfidf_svd.n_components)]
        + LINGUISTIC_FEATURE_NAMES
    )
    audio_names = RHAPSODY_AUDIO_FEATURE_NAMES
    emotion_names = EMOTION_FEATURE_NAMES

    for sp_name, df in split_dfs.items():
        if len(df) == 0:
            raise RuntimeError(f"Split '{sp_name}' has 0 segments.")
        print(f"[build-features] Encoding {sp_name} ({len(df)} segments)...", flush=True)
        texts = df["text"].fillna("").astype(str).tolist()
        ep_ids = df["episode_id"].astype(str).tolist()
        rel_pos = df["relative_position"].astype(float).tolist()

        emb_chunks: list[np.ndarray] = []
        bs_chunk = 1000
        for st in range(0, len(texts), bs_chunk):
            emb_chunks.append(encode_texts_multilingual(texts[st : st + bs_chunk], device=device, batch_size=64))
            print(f"[build-features]   encoded {min(st + bs_chunk, len(texts))}/{len(texts)} {sp_name} segments", flush=True)
        emb = np.vstack(emb_chunks).astype(np.float32)
        svd_feats = tfidf_svd.transform(texts)
        ling_feats = extract_linguistic_features(texts, embeddings=emb, episode_ids=ep_ids, segment_positions=rel_pos)
        x_text = np.hstack([emb, svd_feats, ling_feats]).astype(np.float32)

        hub_proj = hubert_svd.transform(split_hubert[sp_name])
        x_audio = assemble_rhapsody_audio_matrix(df.to_dict("records"), hub_proj, episode_ids=ep_ids)
        x_emo = emo_extractor.predict_features(texts, embeddings=emb, device=device)

        df_save = df.copy()
        df_save.to_parquet(out_dir / f"{sp_name}_meta.parquet", index=False)
        np.savez_compressed(
            out_dir / f"{sp_name}_features.npz",
            x_text=x_text,
            x_audio=x_audio,
            x_emo=x_emo,
            y_bin=df["is_highlight"].to_numpy(dtype=np.int32),
            y_score=df["mean_gt_score"].to_numpy(dtype=np.float32),
        )

    schema = {
        "feature_source": "rhapsody",
        "audio_backend": "hubert_prosody",
        "text_dim": len(text_names),
        "audio_dim": len(audio_names),
        "emotion_dim": len(emotion_names),
        "text_feature_names": text_names,
        "audio_feature_names": audio_names,
        "emotion_feature_names": emotion_names,
        "all_feature_names": text_names + audio_names + emotion_names,
        "build_seconds": round(time.perf_counter() - t0, 2),
        "channel_overlap_with_train": {"val": val_cid_overlap, "test": test_cid_overlap},
        "split_counts": {k: {"segments": int(len(v)), "episodes": int(v["episode_id"].nunique())} for k, v in split_dfs.items()},
    }
    (out_dir / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print(f"[build-features] Saved RHAPSODY multimodal feature store to {out_dir} in {schema['build_seconds']}s", flush=True)
    return out_dir


def _parse_vtt_cues(vtt_path: Path) -> list[dict[str, Any]]:
    text = vtt_path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\r?\n\r?\n", text)
    cues: list[dict[str, Any]] = []
    ts_pat = re.compile(r"(\d{2}:)?(\d{2}):(\d{2})\.(\d{3})\s+-->\s+(\d{2}:)?(\d{2}):(\d{2})\.(\d{3})")

    def _to_sec(h: str | None, m: str, s: str, ms: str) -> float:
        hrs = int(h[:-1]) if h else 0
        return hrs * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

    last_txt = ""
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines:
            continue
        match = None
        txt_start = 0
        for idx, ln in enumerate(lines):
            m = ts_pat.search(ln)
            if m:
                match = m
                txt_start = idx + 1
                break
        if not match:
            continue
        start = _to_sec(match.group(1), match.group(2), match.group(3), match.group(4))
        end = _to_sec(match.group(5), match.group(6), match.group(7), match.group(8))
        raw_txt = " ".join(lines[txt_start:])
        clean = re.sub(r"<[^>]+>", "", raw_txt)
        clean = re.sub(r"\s+", " ", clean).strip()
        if clean and clean != last_txt:
            cues.append({"start": start, "end": end, "text": clean})
            last_txt = clean
    return cues


def build_mrhisum_multimodal_dataset(
    max_train_videos: int = 40,
    max_val_videos: int = 12,
    max_test_videos: int = 16,
    device: str = "cpu",
    use_asr_fallback: bool = False,
) -> Path:
    """Optional cross-domain Mr. HiSum feature builder via temporary audio+VTT extraction."""
    t0 = time.perf_counter()
    cfg = load_datasets_config()
    out_dir = PROJECT_ROOT / cfg["processed_dir"] / "mrhisum_multimodal"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = download_mrhisum_core(include_heavy_features=False)
    meta_df, splits = load_mrhisum_metadata_and_splits(paths)
    meta_df = meta_df.sort_values(["duration", "views"], ascending=[False, False])
    meta_map = {str(r["video_id"]): r.to_dict() for _, r in meta_df.iterrows()}
    rank_order = {str(v): idx for idx, v in enumerate(meta_df["video_id"].astype(str))}
    split_targets = {
        "train": sorted([str(k) for k in splits["train_keys"] if str(k) in rank_order], key=lambda k: rank_order[k])[: max_train_videos * 4],
        "val": sorted([str(k) for k in splits["val_keys"] if str(k) in rank_order], key=lambda k: rank_order[k])[: max_val_videos * 4],
        "test": sorted([str(k) for k in splits["test_keys"] if str(k) in rank_order], key=lambda k: rank_order[k])[: max_test_videos * 4],
    }
    split_limits = {"train": max_train_videos, "val": max_val_videos, "test": max_test_videos}
    diarizer = SpeakerDiarizer(max_speakers=4)
    asr_model = None
    if use_asr_fallback:
        from engine.asr import MultilingualASR
        asr_model = MultilingualASR(model_size="base", device=device)

    split_dfs: dict[str, pd.DataFrame] = {}
    split_audio_raw: dict[str, np.ndarray] = {}

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        for sp_name, candidates in split_targets.items():
            lim = split_limits[sp_name]
            rows, aud_rows = [], []
            eps = 0
            for vid in candidates:
                if eps >= lim:
                    break
                info = meta_map.get(vid)
                if not info:
                    continue
                yt_id = str(info["youtube_id"])
                cmd = [
                    "yt-dlp", "--js-runtimes", "node", "--no-playlist", "--quiet", "--no-warnings",
                    "--ignore-errors", "--socket-timeout", "12", "--retries", "1",
                    "--write-sub", "--write-auto-sub", "--sub-langs", "en.*,hi.*,te.*,en,hi,te",
                    "--sub-format", "vtt", "-f", "ba/b", "--extract-audio", "--audio-format", "wav",
                    "--postprocessor-args", "ffmpeg:-ac 1 -ar 16000", "--print", "after_move:%(title)s",
                    "-o", str(work_dir / f"{yt_id}.%(ext)s"), f"https://www.youtube.com/watch?v={yt_id}",
                ]
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
                except subprocess.TimeoutExpired:
                    proc = None
                wav_path = work_dir / f"{yt_id}.wav"
                vtt_files = sorted(work_dir.glob(f"{yt_id}*.vtt"))
                cues = _parse_vtt_cues(vtt_files[0]) if vtt_files else []
                if not cues and wav_path.exists() and asr_model is not None:
                    res = asr_model.transcribe(wav_path, language=None, vad_filter=True, beam_size=1)
                    cues = [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in res["segments"]]
                if wav_path.exists() and cues:
                    seg_df = build_mrhisum_segments_from_gt(
                        paths["gt"], [vid],
                        segment_seconds=int(cfg["datasets"]["mrhisum"]["segment_seconds"]),
                        top_pct=float(cfg["datasets"]["mrhisum"]["highlight_top_pct"]),
                    )
                    if len(seg_df) > 0:
                        wav = load_mono_16k(wav_path, sample_rate=16000)
                        title = (proc.stdout.strip().splitlines() or [""])[-1].strip() if proc else ""
                        seg_dicts = []
                        for _, r in seg_df.iterrows():
                            s_t, e_t = float(r["start_sec"]), float(r["end_sec"])
                            seg_txt = " ".join(c["text"] for c in cues if float(c["end"]) > s_t and float(c["start"]) < e_t).strip()
                            seg_dicts.append({
                                "episode_id": vid, "youtube_id": yt_id, "split": sp_name, "title": title,
                                "segment_idx": len(seg_dicts), "start": s_t, "end": e_t,
                                "relative_position": float(s_t / max(float(info["duration"]), 1.0)),
                                "text": seg_txt, "mean_gt_score": float(r["mean_gt_score"]), "is_highlight": int(r["is_highlight"]),
                            })
                        for s_obj in diarizer.diarize(wav, seg_dicts)["segments"]:
                            s_idx, e_idx = max(0, int(float(s_obj["start"]) * 16000)), min(len(wav), int(float(s_obj["end"]) * 16000))
                            chunk = wav[s_idx:e_idx] if e_idx > s_idx else np.zeros(4000, dtype=np.float32)
                            af = extract_segment_audio_features(chunk, sr=16000, word_count=len(str(s_obj["text"]).split()))
                            lid = detect_language_and_codeswitch(str(s_obj["text"]))
                            s_obj["language"] = lid["primary_lang"]
                            s_obj["is_code_switched"] = bool(lid["is_code_switched"])
                            rows.append(s_obj)
                            aud_rows.append(af)
                        eps += 1
                for p in work_dir.glob(f"{yt_id}*"):
                    p.unlink(missing_ok=True)
            split_dfs[sp_name] = pd.DataFrame(rows)
            split_audio_raw[sp_name] = np.vstack(aud_rows).astype(np.float32) if aud_rows else np.zeros((0, len(AUDIO_FEATURE_NAMES)), dtype=np.float32)

    assert_disjoint_groups({k: set(v["episode_id"].astype(str)) for k, v in split_dfs.items()}, entity_name="mrhisum_episode_id")
    emo_extractor = MeldEmotionExtractor.load(default_emotion_model_path())
    tfidf_svd = TfidfSvdExtractor().fit(split_dfs["train"]["text"].fillna("").astype(str).tolist())
    tfidf_svd.save(out_dir / "tfidf_svd.joblib")
    text_names = [f"emb_{i}" for i in range(384)] + [f"tfidf_svd_{i}" for i in range(tfidf_svd.n_components)] + LINGUISTIC_FEATURE_NAMES
    audio_names = AUDIO_FEATURE_NAMES + AUDIO_REL_FEATURE_NAMES + SPEAKER_FEATURE_NAMES
    for sp_name, df in split_dfs.items():
        texts = df["text"].fillna("").astype(str).tolist()
        ep_ids = df["episode_id"].astype(str).tolist()
        emb = encode_texts_multilingual(texts, device=device)
        x_text = np.hstack([emb, tfidf_svd.transform(texts), extract_linguistic_features(texts, embeddings=emb, episode_ids=ep_ids, segment_positions=df["relative_position"].astype(float).tolist())]).astype(np.float32)
        aud_raw = split_audio_raw[sp_name]
        x_audio = np.hstack([aud_raw, add_episode_relative_audio_features(aud_raw, ep_ids), extract_speaker_features(df.to_dict("records"), episode_ids=ep_ids)]).astype(np.float32)
        x_emo = emo_extractor.predict_features(texts, embeddings=emb, device=device)
        df.to_parquet(out_dir / f"{sp_name}_meta.parquet", index=False)
        np.savez_compressed(out_dir / f"{sp_name}_features.npz", x_text=x_text, x_audio=x_audio, x_emo=x_emo, y_bin=df["is_highlight"].to_numpy(dtype=np.int32), y_score=df["mean_gt_score"].to_numpy(dtype=np.float32))
    schema = {"feature_source": "mrhisum", "audio_backend": "dsp_audio", "text_dim": len(text_names), "audio_dim": len(audio_names), "emotion_dim": len(EMOTION_FEATURE_NAMES), "text_feature_names": text_names, "audio_feature_names": audio_names, "emotion_feature_names": EMOTION_FEATURE_NAMES, "all_feature_names": text_names + audio_names + EMOTION_FEATURE_NAMES, "build_seconds": round(time.perf_counter() - t0, 2)}
    (out_dir / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multimodal highlight feature store.")
    parser.add_argument("--source", type=str, default="rhapsody", choices=["rhapsody", "mrhisum"])
    parser.add_argument("--train-shards", type=int, default=2)
    parser.add_argument("--val-shards", type=int, default=1)
    parser.add_argument("--test-shards", type=int, default=1)
    parser.add_argument("--max-train-eps", type=int, default=120)
    parser.add_argument("--max-val-eps", type=int, default=50)
    parser.add_argument("--max-test-eps", type=int, default=60)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--asr-fallback", action="store_true")
    args = parser.parse_args()

    if args.source == "rhapsody":
        build_rhapsody_multimodal_dataset(
            train_shards=args.train_shards,
            val_shards=args.val_shards,
            test_shards=args.test_shards,
            max_train_episodes=args.max_train_eps,
            max_val_episodes=args.max_val_eps,
            max_test_episodes=args.max_test_eps,
            device=args.device,
        )
    else:
        build_mrhisum_multimodal_dataset(
            max_train_videos=args.max_train_eps,
            max_val_videos=args.max_val_eps,
            max_test_videos=args.max_test_eps,
            device=args.device,
            use_asr_fallback=args.asr_fallback,
        )


if __name__ == "__main__":
    main()
