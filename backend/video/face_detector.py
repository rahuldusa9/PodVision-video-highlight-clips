"""Local OpenCV DNN YuNet face detector with explicit weight verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ml.config import PROJECT_ROOT

DEFAULT_YUNET_PATH = PROJECT_ROOT / "artifacts" / "models" / "face_detection_yunet_2023mar.onnx"


@dataclass(frozen=True)
class FaceDetection:
    bbox: tuple[int, int, int, int]  # (x, y, w, h) in pixel coordinates
    center_x: float
    center_y: float
    confidence: float
    landmarks: list[tuple[float, float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "center_x": round(self.center_x, 2),
            "center_y": round(self.center_y, 2),
            "confidence": round(self.confidence, 4),
        }


class YuNetFaceDetector:
    """Wrapper over OpenCV FaceDetectorYN (YuNet) running 100% locally."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        score_threshold: float = 0.55,
        nms_threshold: float = 0.30,
        top_k: int = 20,
        max_detect_width: int = 960,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_YUNET_PATH
        if not self.model_path.exists() or self.model_path.stat().st_size < 10_000:
            raise FileNotFoundError(
                f"YuNet ONNX weights not found at '{self.model_path}'. "
                "Download 'face_detection_yunet_2023mar.onnx' from OpenCV Zoo into artifacts/models/."
            )
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("Installed OpenCV build lacks cv2.FaceDetectorYN. Upgrade to opencv-python>=4.8.")

        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        self.max_detect_width = int(max_detect_width)
        self._detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            (320, 320),
            self.score_threshold,
            self.nms_threshold,
            self.top_k,
        )

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        """Detect all visible faces in frame_bgr returning pixel coords in source frame space."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        src_h, src_w = frame_bgr.shape[:2]
        scale = 1.0
        inp = frame_bgr
        if src_w > self.max_detect_width:
            scale = self.max_detect_width / float(src_w)
            det_w = self.max_detect_width
            det_h = max(32, int(round(src_h * scale)))
            inp = cv2.resize(frame_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            det_w, det_h = src_w, src_h

        self._detector.setInputSize((det_w, det_h))
        _, raw_faces = self._detector.detect(inp)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        inv = 1.0 / scale
        detections: list[FaceDetection] = []
        for row in raw_faces:
            # YuNet output: [x, y, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rcm, y_rcm, x_lcm, y_lcm, score]
            x = max(0, int(round(float(row[0]) * inv)))
            y = max(0, int(round(float(row[1]) * inv)))
            w = max(4, int(round(float(row[2]) * inv)))
            h = max(4, int(round(float(row[3]) * inv)))
            x = min(x, max(0, src_w - 4))
            y = min(y, max(0, src_h - 4))
            w = min(w, src_w - x)
            h = min(h, src_h - y)
            conf = float(row[14])
            if w < 16 or h < 16:
                continue
            landmarks = [
                (float(row[4 + 2 * i]) * inv, float(row[5 + 2 * i]) * inv)
                for i in range(5)
            ]
            detections.append(
                FaceDetection(
                    bbox=(x, y, w, h),
                    center_x=x + w * 0.5,
                    center_y=y + h * 0.5,
                    confidence=conf,
                    landmarks=landmarks,
                )
            )

        detections.sort(key=lambda d: d.bbox[2] * d.bbox[3], reverse=True)
        return detections
