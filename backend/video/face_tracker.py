"""Hybrid YuNet + CSRT / Lucas-Kanade optical flow multi-face tracker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from backend.video.face_detector import FaceDetection


def _create_csrt_tracker() -> Any | None:
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    legacy = getattr(cv2, "legacy", None)
    if legacy is not None and hasattr(legacy, "TrackerCSRT_create"):
        return legacy.TrackerCSRT_create()
    return None


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / max(union, 1))


def _clamp_bbox(bbox: tuple[float, float, float, float], w: int, h: int) -> tuple[int, int, int, int]:
    bx, by, bw, bh = bbox
    bw_i = max(12, min(int(round(bw)), w))
    bh_i = max(12, min(int(round(bh)), h))
    bx_i = max(0, min(int(round(bx)), max(0, w - bw_i)))
    by_i = max(0, min(int(round(by)), max(0, h - bh_i)))
    return bx_i, by_i, bw_i, bh_i


def _compute_mouth_motion(prev_gray: np.ndarray | None, cur_gray: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """Measure normalized frame-to-frame pixel energy inside lower-face/mouth ROI."""
    if prev_gray is None or prev_gray.shape != cur_gray.shape:
        return 0.0
    x, y, w, h = bbox
    my1 = max(0, y + int(0.55 * h))
    my2 = min(cur_gray.shape[0], y + int(0.95 * h))
    mx1 = max(0, x + int(0.20 * w))
    mx2 = min(cur_gray.shape[1], x + int(0.80 * w))
    if my2 <= my1 + 4 or mx2 <= mx1 + 4:
        return 0.0
    diff = np.abs(cur_gray[my1:my2, mx1:mx2].astype(np.float32) - prev_gray[my1:my2, mx1:mx2].astype(np.float32))
    return float(np.mean(diff))


@dataclass
class _TrackSlot:
    track_id: int
    bbox: tuple[int, int, int, int]
    confidence: float
    tracker: Any | None = None
    lk_points: np.ndarray | None = None
    missed_detects: int = 0
    mouth_motion_ema: float = 0.0
    age_frames: int = 0
    history: list[tuple[int, int, int, int]] = field(default_factory=list)


class MultiFaceTracker:
    """Tracks multiple faces between periodic YuNet detections using CSRT + LK optical flow."""

    def __init__(
        self,
        use_csrt: bool = True,
        max_missed_detects: int = 3,
        max_track_width: int = 640,
    ) -> None:
        self.use_csrt = use_csrt
        self.max_missed_detects = int(max_missed_detects)
        self.max_track_width = int(max_track_width)
        self._next_id = 1
        self._tracks: dict[int, _TrackSlot] = {}
        self._prev_gray: np.ndarray | None = None

    def _downscale_for_track(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = frame_bgr.shape[:2]
        if w <= self.max_track_width:
            return frame_bgr, 1.0
        scale = self.max_track_width / float(w)
        small = cv2.resize(frame_bgr, (self.max_track_width, max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        return small, scale

    def _init_slot_tracker(self, small_bgr: np.ndarray, small_gray: np.ndarray, bbox_src: tuple[int, int, int, int], scale: float) -> tuple[Any | None, np.ndarray | None]:
        sx, sy, sw, sh = [int(round(v * scale)) for v in bbox_src]
        sh_img, sw_img = small_bgr.shape[:2]
        sb = _clamp_bbox((sx, sy, sw, sh), sw_img, sh_img)

        tracker = _create_csrt_tracker() if self.use_csrt else None
        if tracker is not None:
            try:
                tracker.init(small_bgr, sb)
            except Exception:
                tracker = None

        roi = small_gray[sb[1] : sb[1] + sb[3], sb[0] : sb[0] + sb[2]]
        pts = cv2.goodFeaturesToTrack(roi, maxCorners=16, qualityLevel=0.05, minDistance=4) if roi.size > 0 else None
        if pts is not None:
            pts[:, 0, 0] += sb[0]
            pts[:, 0, 1] += sb[1]
        return tracker, pts

    def update_with_detections(
        self,
        frame_bgr: np.ndarray,
        detections: list[FaceDetection],
    ) -> list[dict[str, Any]]:
        """Associate fresh YuNet detections with active tracks, fixing drift & handling entry/exit."""
        src_h, src_w = frame_bgr.shape[:2]
        small_bgr, scale = self._downscale_for_track(frame_bgr)
        cur_gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cur_gray_small = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        # Greedy best-score matching combining IoU and normalized center proximity
        pairs: list[tuple[float, int, int]] = []
        for tid, slot in self._tracks.items():
            tx, ty, tw, th = slot.bbox
            tcx, tcy = tx + tw * 0.5, ty + th * 0.5
            for di, det in enumerate(detections):
                iou = _bbox_iou(slot.bbox, det.bbox)
                dist = float(np.hypot(tcx - det.center_x, tcy - det.center_y)) / max(src_w, 1)
                if iou >= 0.15 or dist <= 0.14:
                    score = iou + max(0.0, 0.35 - dist)
                    pairs.append((score, tid, di))
        pairs.sort(reverse=True)

        for _score, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(di)
            det = detections[di]
            slot = self._tracks[tid]
            slot.bbox = _clamp_bbox(det.bbox, src_w, src_h)
            slot.confidence = det.confidence
            slot.missed_detects = 0
            slot.age_frames += 1
            motion = _compute_mouth_motion(self._prev_gray, cur_gray_full, slot.bbox)
            slot.mouth_motion_ema = 0.65 * slot.mouth_motion_ema + 0.35 * motion
            # Reinitialize tracker periodically on crisp YuNet box to eliminate drift
            slot.tracker, slot.lk_points = self._init_slot_tracker(small_bgr, cur_gray_small, slot.bbox, scale)

        # Hold unmatched tracks briefly during brief occlusion, decaying confidence
        to_delete: list[int] = []
        for tid, slot in self._tracks.items():
            if tid not in matched_tracks:
                slot.missed_detects += 1
                slot.confidence *= 0.72
                if slot.missed_detects > self.max_missed_detects or slot.confidence < 0.20:
                    to_delete.append(tid)
        for tid in to_delete:
            del self._tracks[tid]

        # Spawn new tracks for newly entered faces
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            tracker, pts = self._init_slot_tracker(small_bgr, cur_gray_small, det.bbox, scale)
            self._tracks[tid] = _TrackSlot(
                track_id=tid,
                bbox=_clamp_bbox(det.bbox, src_w, src_h),
                confidence=det.confidence,
                tracker=tracker,
                lk_points=pts,
                missed_detects=0,
            )

        self._prev_gray = cur_gray_full
        return self.export_state()

    def step_trackers(self, frame_bgr: np.ndarray) -> tuple[list[dict[str, Any]], bool]:
        """Update tracked boxes between detection intervals; returns (tracks, needs_redetect)."""
        if not self._tracks:
            self._prev_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            return [], False

        src_h, src_w = frame_bgr.shape[:2]
        small_bgr, scale = self._downscale_for_track(frame_bgr)
        inv = 1.0 / scale
        cur_gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cur_gray_small = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        prev_gray_small = (
            cv2.resize(self._prev_gray, (small_bgr.shape[1], small_bgr.shape[0]), interpolation=cv2.INTER_AREA)
            if self._prev_gray is not None
            else cur_gray_small
        )

        needs_redetect = False
        for slot in self._tracks.values():
            updated = False
            if slot.tracker is not None:
                try:
                    ok, box = slot.tracker.update(small_bgr)
                    if ok:
                        bx, by, bw, bh = [float(v) * inv for v in box]
                        if bw >= 12 and bh >= 12:
                            slot.bbox = _clamp_bbox((bx, by, bw, bh), src_w, src_h)
                            slot.confidence = max(0.25, slot.confidence * 0.985)
                            updated = True
                except Exception:
                    updated = False

            # Fallback to pyramidal Lucas-Kanade optical flow if CSRT missed or absent
            if not updated and slot.lk_points is not None and len(slot.lk_points) >= 3:
                lk_in = slot.lk_points.reshape(-1, 1, 2).astype(np.float32)
                nxt_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray_small, cur_gray_small, lk_in, None)
                if nxt_pts is not None and status is not None:
                    mask = status.reshape(-1) == 1
                    good_new = nxt_pts.reshape(-1, 2)[mask]
                    good_old = lk_in.reshape(-1, 2)[mask]
                    if len(good_new) >= 3:
                        dx = float(np.median(good_new[:, 0] - good_old[:, 0])) * inv
                        dy = float(np.median(good_new[:, 1] - good_old[:, 1])) * inv
                        x, y, w, h = slot.bbox
                        slot.bbox = _clamp_bbox((x + dx, y + dy, w, h), src_w, src_h)
                        slot.lk_points = good_new.reshape(-1, 1, 2)
                        updated = True

            if not updated:
                slot.confidence *= 0.75
                needs_redetect = True
            motion = _compute_mouth_motion(self._prev_gray, cur_gray_full, slot.bbox)
            slot.mouth_motion_ema = 0.70 * slot.mouth_motion_ema + 0.30 * motion
            slot.age_frames += 1

        self._prev_gray = cur_gray_full
        return self.export_state(), needs_redetect

    def export_state(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for slot in self._tracks.values():
            x, y, w, h = slot.bbox
            out.append(
                {
                    "track_id": slot.track_id,
                    "bbox": [x, y, w, h],
                    "center_x": round(x + w * 0.5, 2),
                    "center_y": round(y + h * 0.5, 2),
                    "area": int(w * h),
                    "confidence": round(slot.confidence, 4),
                    "mouth_motion": round(slot.mouth_motion_ema, 3),
                    "occluded": slot.missed_detects > 0,
                }
            )
        out.sort(key=lambda t: t["area"], reverse=True)
        return out
