"""Streaming OpenCV video frame reader with low-memory batched iteration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float


class VideoReader:
    """Memory-safe OpenCV reader that streams frames over [start_sec, end_sec]."""

    def __init__(self, video_path: str | Path) -> None:
        self.path = Path(video_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Video file not found: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video: {self.path}")
        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 1.0 or fps > 240.0:
                fps = 30.0
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            dur = (n_frames / fps) if n_frames > 0 else 0.0
            self.meta = VideoMetadata(
                path=self.path,
                width=w,
                height=h,
                fps=fps,
                frame_count=n_frames,
                duration_sec=dur,
            )
        finally:
            cap.release()

    def iter_frames(
        self,
        start_sec: float = 0.0,
        end_sec: float | None = None,
        stride: int = 1,
    ) -> Iterator[tuple[int, float, np.ndarray]]:
        """Yield (relative_frame_idx, timestamp_sec, bgr_frame) sequentially."""
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video: {self.path}")
        try:
            fps = self.meta.fps
            start_frame = max(0, int(round(start_sec * fps)))
            max_end = end_sec if end_sec is not None else self.meta.duration_sec
            end_frame = max(start_frame + 1, int(round(max_end * fps))) if max_end > 0 else None
            if start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            rel_idx = 0
            while True:
                if end_frame is not None and (start_frame + rel_idx) >= end_frame:
                    break
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if rel_idx % max(stride, 1) == 0:
                    ts = (start_frame + rel_idx) / fps
                    yield rel_idx, round(ts, 4), frame
                rel_idx += 1
        finally:
            cap.release()

    def read_frame_at(self, timestamp_sec: float) -> np.ndarray | None:
        """Seek directly to timestamp_sec and return a single BGR frame."""
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            return None
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(timestamp_sec)) * 1000.0)
            ok, frame = cap.read()
            return frame if ok and frame is not None else None
        finally:
            cap.release()
