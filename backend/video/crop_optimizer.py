"""Dynamic vertical/square crop trajectory calculation, headroom rules, and smoothing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

VALID_REFRAMING_MODES = ("smart_face", "active_speaker", "group", "center")


@dataclass(frozen=True)
class CropFrame:
    timestamp_sec: float
    x: int
    y: int
    width: int
    height: int
    mode_used: str
    num_faces: int
    chosen_track_id: int | None
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": round(self.timestamp_sec, 3),
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "mode_used": self.mode_used,
            "num_faces": self.num_faces,
            "chosen_track_id": self.chosen_track_id,
            "confidence": round(self.confidence, 3),
        }


def compute_crop_dimensions(src_w: int, src_h: int, aspect_ratio: str) -> tuple[int, int]:
    """Compute even-dimension crop size strictly inside source frame."""
    if aspect_ratio == "9:16":
        target_ar = 9.0 / 16.0
    elif aspect_ratio == "1:1":
        target_ar = 1.0
    else:
        target_ar = 16.0 / 9.0

    src_ar = src_w / max(src_h, 1)
    if src_ar >= target_ar:
        crop_h = src_h - (src_h % 2)
        crop_w = int(round(crop_h * target_ar))
        crop_w -= crop_w % 2
        crop_w = min(crop_w, src_w - (src_w % 2))
    else:
        crop_w = src_w - (src_w % 2)
        crop_h = int(round(crop_w / target_ar))
        crop_h -= crop_h % 2
        crop_h = min(crop_h, src_h - (src_h % 2))
    return max(16, crop_w), max(16, crop_h)


def _clamp_origin(cx: float, cy: float, crop_w: int, crop_h: int, src_w: int, src_h: int) -> tuple[int, int]:
    max_x = max(0, src_w - crop_w)
    max_y = max(0, src_h - crop_h)
    x0 = int(np.clip(round(cx - crop_w * 0.5), 0, max_x))
    y0 = int(np.clip(round(cy - crop_h * 0.5), 0, max_y))
    return x0, y0


def select_target_subject(
    tracks: Sequence[dict[str, Any]],
    mode: str,
    src_w: int,
    src_h: int,
    crop_w: int,
    crop_h: int,
    prev_track_id: int | None = None,
    active_diar_speaker: str | None = None,
    speaker_to_track_map: dict[str, int] | None = None,
) -> tuple[float, float, str, int | None, float]:
    """Choose raw target (cx, cy) with headroom & multi-speaker safeguards."""
    reliable = [t for t in tracks if float(t.get("confidence", 0.0)) >= 0.30]
    if mode == "center" or not reliable:
        used = "center" if mode == "center" else "fallback_center"
        return src_w * 0.5, src_h * 0.5, used, None, 0.0

    def _headroom_target(tr: dict[str, Any]) -> tuple[float, float]:
        bx, by, bw, bh = tr["bbox"]
        # Bias center slightly above upper torso/chin and ensure head top stays >= 10% below top edge
        cx = bx + bw * 0.5
        desired_cy = by + bh * 0.42
        # Prevent cutting off head top (by - 0.35*bh headroom margin)
        min_cy_to_show_head = (by - 0.35 * bh) + crop_h * 0.5
        cy = min(desired_cy, min_cy_to_show_head) if crop_h >= bh * 1.4 else (by + bh * 0.35)
        # Keep within reasonable vertical center bounds
        cy = float(np.clip(cy, crop_h * 0.5, max(crop_h * 0.5, src_h - crop_h * 0.5)))
        return float(cx), cy

    if mode == "group" and len(reliable) >= 2:
        xs1 = [t["bbox"][0] for t in reliable]
        ys1 = [t["bbox"][1] for t in reliable]
        xs2 = [t["bbox"][0] + t["bbox"][2] for t in reliable]
        ys2 = [t["bbox"][1] + t["bbox"][3] for t in reliable]
        union_w = max(xs2) - min(xs1)
        if union_w <= crop_w * 0.88:
            mid_x = 0.5 * (min(xs1) + max(xs2))
            mid_y = 0.5 * (min(ys1) + max(ys2))
            avg_conf = float(np.mean([t["confidence"] for t in reliable]))
            return mid_x, mid_y, "group_union", None, avg_conf
        # Faces wider than crop_w: track visually speaking face cleanly without splitting frame empty
        by_motion = sorted(reliable, key=lambda t: (float(t.get("mouth_motion", 0.0)), t["area"]), reverse=True)
        cx, cy = _headroom_target(by_motion[0])
        return cx, cy, "group_speaker_pan", int(by_motion[0]["track_id"]), float(by_motion[0]["confidence"])

    if mode == "active_speaker" and len(reliable) >= 2:
        # Option 1: Reliably established diarization-to-track correspondence
        if active_diar_speaker and speaker_to_track_map and active_diar_speaker in speaker_to_track_map:
            target_tid = speaker_to_track_map[active_diar_speaker]
            matched = next((t for t in reliable if int(t["track_id"]) == target_tid), None)
            if matched is not None:
                cx, cy = _headroom_target(matched)
                return cx, cy, "active_speaker_matched", int(matched["track_id"]), float(matched["confidence"])

        # Option 2: Objective visual mouth-motion dominance (must beat second speaker clearly & exceed noise)
        by_motion = sorted(reliable, key=lambda t: float(t.get("mouth_motion", 0.0)), reverse=True)
        top_m = float(by_motion[0].get("mouth_motion", 0.0))
        sec_m = float(by_motion[1].get("mouth_motion", 0.0))
        if top_m >= 1.8 and top_m > sec_m * 1.35:
            cx, cy = _headroom_target(by_motion[0])
            return cx, cy, "active_speaker_visual", int(by_motion[0]["track_id"]), float(by_motion[0]["confidence"])

        # Explicit honest fallback when speaker matching is inconclusive
        fallback = next((t for t in reliable if int(t["track_id"]) == prev_track_id), reliable[0])
        cx, cy = _headroom_target(fallback)
        return cx, cy, "active_speaker_fallback_dominant", int(fallback["track_id"]), float(fallback["confidence"])

    # smart_face (or single face in active_speaker/group): score by area + continuity bias to prevent ping-ponging
    def _rank_score(t: dict[str, Any]) -> float:
        bonus = 1.25 if prev_track_id is not None and int(t["track_id"]) == prev_track_id else 1.0
        return float(t["area"]) * float(t["confidence"]) * bonus

    best = max(reliable, key=_rank_score)
    cx, cy = _headroom_target(best)
    return cx, cy, "smart_face", int(best["track_id"]), float(best["confidence"])


def smooth_crop_trajectory(
    raw_samples: Sequence[dict[str, Any]],
    src_w: int,
    src_h: int,
    crop_w: int,
    crop_h: int,
    fps: float = 30.0,
    max_speed_px_per_sec: float = 280.0,
    ema_alpha: float = 0.20,
    deadzone_ratio: float = 0.018,
) -> list[CropFrame]:
    """Apply deadzone hysteresis, EMA smoothing, velocity clamping, and strict frame bounds."""
    if not raw_samples:
        x0, y0 = _clamp_origin(src_w * 0.5, src_h * 0.5, crop_w, crop_h, src_w, src_h)
        return [CropFrame(0.0, x0, y0, crop_w, crop_h, "fallback_center", 0, None, 0.0)]

    deadzone_px = max(4.0, src_w * deadzone_ratio)
    smooth_cx = float(raw_samples[0]["target_cx"])
    smooth_cy = float(raw_samples[0]["target_cy"])
    prev_t = float(raw_samples[0]["t"])

    out: list[CropFrame] = []
    for sample in raw_samples:
        t = float(sample["t"])
        dt = max(1.0 / max(fps, 1.0), t - prev_t)
        prev_t = t

        raw_cx = float(sample["target_cx"])
        raw_cy = float(sample["target_cy"])

        # Deadzone eliminates micro jitter from tiny head movements
        if abs(raw_cx - smooth_cx) < deadzone_px:
            raw_cx = smooth_cx
        if abs(raw_cy - smooth_cy) < deadzone_px:
            raw_cy = smooth_cy

        # Exponential smoothing + max panning velocity cap
        cand_cx = smooth_cx + ema_alpha * (raw_cx - smooth_cx)
        cand_cy = smooth_cy + ema_alpha * (raw_cy - smooth_cy)
        max_step = max_speed_px_per_sec * dt
        dx = float(np.clip(cand_cx - smooth_cx, -max_step, max_step))
        dy = float(np.clip(cand_cy - smooth_cy, -max_step, max_step))
        smooth_cx += dx
        smooth_cy += dy

        x0, y0 = _clamp_origin(smooth_cx, smooth_cy, crop_w, crop_h, src_w, src_h)
        out.append(
            CropFrame(
                timestamp_sec=t,
                x=x0,
                y=y0,
                width=crop_w,
                height=crop_h,
                mode_used=str(sample["mode_used"]),
                num_faces=int(sample["num_faces"]),
                chosen_track_id=sample.get("chosen_track_id"),
                confidence=float(sample.get("confidence", 0.0)),
            )
        )
    return out
