"""Dynamic face-aware reframing pipeline with trajectory caching and live crop previews."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from backend.video.crop_optimizer import (
    CropFrame,
    VALID_REFRAMING_MODES,
    compute_crop_dimensions,
    select_target_subject,
    smooth_crop_trajectory,
)
from backend.video.face_detector import YuNetFaceDetector
from backend.video.face_tracker import MultiFaceTracker
from backend.video.video_reader import VideoReader

logger = logging.getLogger(__name__)


def _cache_key(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    aspect_ratio: str,
    reframing_mode: str,
    sample_interval_sec: float,
) -> str:
    st = video_path.stat()
    raw = f"{video_path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{start_sec:.2f}|{end_sec:.2f}|{aspect_ratio}|{reframing_mode}|{sample_interval_sec:.2f}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _establish_reliable_speaker_face_binding(
    sampled_records: Sequence[dict[str, Any]],
    diar_segments: Sequence[dict[str, Any]] | None,
) -> dict[str, int]:
    """Only map diarization speaker_id -> face track_id when strong spatial-motion evidence exists."""
    if not diar_segments or not sampled_records:
        return {}

    votes: dict[str, dict[int, float]] = {}
    for rec in sampled_records:
        tracks = rec.get("tracks") or []
        if len(tracks) < 2:
            continue
        by_motion = sorted(tracks, key=lambda t: float(t.get("mouth_motion", 0.0)), reverse=True)
        if float(by_motion[0].get("mouth_motion", 0.0)) < 1.8:
            continue
        if float(by_motion[0].get("mouth_motion", 0.0)) <= float(by_motion[1].get("mouth_motion", 0.0)) * 1.35:
            continue

        t = float(rec["t"])
        active_spk = next(
            (str(u["speaker_id"]) for u in diar_segments if float(u["start"]) <= t <= float(u["end"]) and u.get("speaker_id")),
            None,
        )
        if active_spk:
            tid = int(by_motion[0]["track_id"])
            votes.setdefault(active_spk, {})
            votes[active_spk][tid] = votes[active_spk].get(tid, 0.0) + 1.0

    mapping: dict[str, int] = {}
    for spk, counts in votes.items():
        total = sum(counts.values())
        best_tid, best_cnt = max(counts.items(), key=lambda kv: kv[1])
        # Require at least 3 consistent motion samples and >= 70% agreement
        if best_cnt >= 3.0 and (best_cnt / max(total, 1.0)) >= 0.70:
            mapping[spk] = best_tid
    return mapping


def compute_or_load_crop_trajectory(
    video_path: str | Path,
    start_sec: float,
    end_sec: float,
    aspect_ratio: str = "9:16",
    reframing_mode: str = "smart_face",
    sample_interval_sec: float = 0.5,
    diar_segments: Sequence[dict[str, Any]] | None = None,
    cache_dir: str | Path | None = None,
    detector: YuNetFaceDetector | None = None,
) -> dict[str, Any]:
    """Compute (or return cached) smooth face-tracked crop trajectory for [start_sec, end_sec]."""
    if reframing_mode not in VALID_REFRAMING_MODES:
        raise ValueError(f"Unsupported reframing_mode '{reframing_mode}'; choose from {VALID_REFRAMING_MODES}")

    src = Path(video_path)
    reader = VideoReader(src)
    src_w, src_h, fps = reader.meta.width, reader.meta.height, reader.meta.fps
    crop_w, crop_h = compute_crop_dimensions(src_w, src_h, aspect_ratio)

    cache_path: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        key = _cache_key(src, start_sec, end_sec, aspect_ratio, reframing_mode, sample_interval_sec)
        cache_path = cdir / f"reframe_{key}.json"
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                logger.info("Loaded cached reframing trajectory from %s", cache_path.name)
                return cached
            except Exception:
                pass

    # Center mode needs zero face inference
    if reframing_mode == "center" or crop_w == src_w:
        x0 = max(0, (src_w - crop_w) // 2)
        y0 = max(0, (src_h - crop_h) // 2)
        payload = {
            "source_width": src_w,
            "source_height": src_h,
            "fps": round(fps, 4),
            "crop_width": crop_w,
            "crop_height": crop_h,
            "aspect_ratio": aspect_ratio,
            "reframing_mode": reframing_mode,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "speaker_face_binding": {},
            "samples": [
                {"t": round(start_sec, 3), "tracks": []},
            ],
            "trajectory": [
                CropFrame(start_sec, x0, y0, crop_w, crop_h, "center", 0, None, 0.0).to_dict(),
                CropFrame(end_sec, x0, y0, crop_w, crop_h, "center", 0, None, 0.0).to_dict(),
            ],
        }
        if cache_path is not None:
            cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    face_det = detector or YuNetFaceDetector()
    tracker = MultiFaceTracker(use_csrt=True, max_missed_detects=3)

    detect_every_frames = max(1, int(round(sample_interval_sec * fps)))
    # Track smoothly between detections (~6 updates/sec minimum without touching every 60fps frame)
    track_stride = max(1, int(round(fps / 6.0)))

    sampled_records: list[dict[str, Any]] = []
    force_redetect = False

    for rel_idx, ts, frame in reader.iter_frames(start_sec=start_sec, end_sec=end_sec, stride=track_stride):
        is_detect_step = (rel_idx % detect_every_frames) < track_stride or force_redetect or len(sampled_records) == 0
        if is_detect_step:
            dets = face_det.detect(frame)
            tracks = tracker.update_with_detections(frame, dets)
            force_redetect = False
        else:
            tracks, need_redet = tracker.step_trackers(frame)
            force_redetect = need_redet

        sampled_records.append({"t": ts, "tracks": tracks})

    binding = (
        _establish_reliable_speaker_face_binding(sampled_records, diar_segments)
        if reframing_mode == "active_speaker"
        else {}
    )

    raw_targets: list[dict[str, Any]] = []
    prev_tid: int | None = None
    for rec in sampled_records:
        t = float(rec["t"])
        active_spk = None
        if diar_segments:
            active_spk = next(
                (str(u["speaker_id"]) for u in diar_segments if float(u["start"]) <= t <= float(u["end"]) and u.get("speaker_id")),
                None,
            )
        cx, cy, used_mode, chosen_tid, conf = select_target_subject(
            rec["tracks"],
            mode=reframing_mode,
            src_w=src_w,
            src_h=src_h,
            crop_w=crop_w,
            crop_h=crop_h,
            prev_track_id=prev_tid,
            active_diar_speaker=active_spk,
            speaker_to_track_map=binding,
        )
        if chosen_tid is not None:
            prev_tid = chosen_tid
        raw_targets.append(
            {
                "t": t,
                "target_cx": cx,
                "target_cy": cy,
                "mode_used": used_mode,
                "num_faces": len(rec["tracks"]),
                "chosen_track_id": chosen_tid,
                "confidence": conf,
            }
        )

    smooth_frames = smooth_crop_trajectory(raw_targets, src_w, src_h, crop_w, crop_h, fps=fps)
    payload = {
        "source_width": src_w,
        "source_height": src_h,
        "fps": round(fps, 4),
        "crop_width": crop_w,
        "crop_height": crop_h,
        "aspect_ratio": aspect_ratio,
        "reframing_mode": reframing_mode,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "speaker_face_binding": {str(k): int(v) for k, v in binding.items()},
        "samples": sampled_records,
        "trajectory": [f.to_dict() for f in smooth_frames],
    }
    if cache_path is not None:
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def interpolate_crop_at(trajectory: Sequence[dict[str, Any]], timestamp_sec: float) -> tuple[int, int, int, int]:
    """Linearly interpolate crop (x, y, w, h) at any frame timestamp."""
    if not trajectory:
        return 0, 0, 1080, 1920
    if timestamp_sec <= float(trajectory[0]["t"]):
        f = trajectory[0]
        return int(f["x"]), int(f["y"]), int(f["width"]), int(f["height"])
    if timestamp_sec >= float(trajectory[-1]["t"]):
        f = trajectory[-1]
        return int(f["x"]), int(f["y"]), int(f["width"]), int(f["height"])

    # Binary search adjacent trajectory keyframes
    lo, hi = 0, len(trajectory) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if float(trajectory[mid]["t"]) <= timestamp_sec:
            lo = mid
        else:
            hi = mid
    a, b = trajectory[lo], trajectory[hi]
    span = max(1e-5, float(b["t"]) - float(a["t"]))
    alpha = (timestamp_sec - float(a["t"])) / span
    x = int(round(a["x"] + alpha * (b["x"] - a["x"])))
    y = int(round(a["y"] + alpha * (b["y"] - a["y"])))
    return x, y, int(a["width"]), int(a["height"])


def render_annotated_preview_images(
    video_path: str | Path,
    trajectory_data: dict[str, Any],
    timestamp_sec: float,
) -> tuple[bytes, bytes, dict[str, Any]]:
    """Generate annotated source frame (face boxes + crop window) and vertical output JPEG bytes."""
    reader = VideoReader(video_path)
    frame = reader.read_frame_at(timestamp_sec)
    if frame is None:
        raise RuntimeError(f"Could not read frame at {timestamp_sec}s from {video_path}")

    src_h, src_w = frame.shape[:2]
    traj = trajectory_data.get("trajectory") or []
    cx, cy, cw, ch = interpolate_crop_at(traj, timestamp_sec)
    cx = max(0, min(cx, max(0, src_w - cw)))
    cy = max(0, min(cy, max(0, src_h - ch)))

    # Vertical cropped preview first (clean without overlays)
    crop_patch = frame[cy : cy + ch, cx : cx + cw]
    out_w, out_h = (540, 960) if trajectory_data.get("aspect_ratio") == "9:16" else ((540, 540) if trajectory_data.get("aspect_ratio") == "1:1" else (960, 540))
    vertical_preview = cv2.resize(crop_patch, (out_w, out_h), interpolation=cv2.INTER_AREA)

    # Nearest tracked sample for face overlays on horizontal preview
    samples = trajectory_data.get("samples") or []
    nearest_sample = min(samples, key=lambda s: abs(float(s["t"]) - timestamp_sec)) if samples else {"tracks": []}
    annotated = frame.copy()

    nearest_traj = min(traj, key=lambda f: abs(float(f["t"]) - timestamp_sec)) if traj else {}
    chosen_tid = nearest_traj.get("chosen_track_id")

    for tr in nearest_sample.get("tracks", []):
        bx, by, bw, bh = [int(v) for v in tr["bbox"]]
        is_active = chosen_tid is not None and int(tr["track_id"]) == int(chosen_tid)
        color = (52, 211, 153) if is_active else (56, 189, 248)  # green for active, cyan for secondary
        cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), color, 3 if is_active else 2)
        lbl = f"Face #{tr['track_id']} ({tr['confidence']:.2f})"
        cv2.putText(annotated, lbl, (bx, max(22, by - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    # Amber dynamic crop rectangle on horizontal frame
    cv2.rectangle(annotated, (cx, cy), (cx + cw, cy + ch), (36, 191, 251), 4)
    cv2.putText(
        annotated,
        f"Crop [{cx},{cy} {cw}x{ch}] {nearest_traj.get('mode_used', '')}",
        (cx + 8, max(28, cy + 28)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (36, 191, 251),
        2,
        cv2.LINE_AA,
    )

    ok1, buf_horiz = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    ok2, buf_vert = cv2.imencode(".jpg", vertical_preview, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok1 or not ok2:
        raise RuntimeError("Failed to encode JPEG preview frames.")

    meta = {
        "timestamp_sec": round(timestamp_sec, 3),
        "crop": {"x": cx, "y": cy, "width": cw, "height": ch},
        "mode_used": nearest_traj.get("mode_used", trajectory_data.get("reframing_mode")),
        "faces": nearest_sample.get("tracks", []),
    }
    return buf_horiz.tobytes(), buf_vert.tobytes(), meta
