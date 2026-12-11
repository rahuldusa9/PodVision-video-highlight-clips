"""Download required local YuNet ONNX weights and Noto Sans Telugu/Devanagari fonts."""

from __future__ import annotations

import urllib.request
from pathlib import Path

from ml.config import PROJECT_ROOT

ASSETS = [
    (
        PROJECT_ROOT / "artifacts" / "models" / "face_detection_yunet_2023mar.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ),
    (
        PROJECT_ROOT / "artifacts" / "fonts" / "NotoSansTelugu.ttf",
        "https://github.com/google/fonts/raw/main/ofl/notosanstelugu/NotoSansTelugu%5Bwdth%2Cwght%5D.ttf",
    ),
    (
        PROJECT_ROOT / "artifacts" / "fonts" / "NotoSansDevanagari.ttf",
        "https://github.com/google/fonts/raw/main/ofl/notosansdevanagari/NotoSansDevanagari%5Bwdth%2Cwght%5D.ttf",
    ),
]


def main() -> None:
    for dst, url in ASSETS:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_size > 10_000:
            print(f"[assets] Already present: {dst} ({dst.stat().st_size} bytes)")
            continue
        print(f"[assets] Downloading {dst.name}...")
        urllib.request.urlretrieve(url, dst)
        print(f"[assets] Saved {dst} ({dst.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
