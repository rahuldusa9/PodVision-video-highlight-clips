"""Speaker turn and conversational transition features per segment."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

SPEAKER_FEATURE_NAMES = [
    "is_speaker_change",
    "pause_before_sec",
    "local_turn_density",
    "speaker_dominance_ratio",
]


def extract_speaker_features(
    segments: Sequence[dict[str, Any]],
    episode_ids: Sequence[str] | None = None,
) -> np.ndarray:
    """Build 4 speaker/turn-transition features aligned with each segment."""
    n = len(segments)
    if n == 0:
        return np.zeros((0, len(SPEAKER_FEATURE_NAMES)), dtype=np.float32)

    ep_ids = list(episode_ids) if episode_ids is not None else [str(s.get("episode_id", "ep0")) for s in segments]

    # Count speaker dominance within each episode
    ep_spk_counts: dict[str, dict[str, int]] = {}
    ep_totals: dict[str, int] = {}
    for s, ep in zip(segments, ep_ids):
        spk = str(s.get("speaker_id", "SPEAKER_00"))
        ep_spk_counts.setdefault(ep, {})
        ep_spk_counts[ep][spk] = ep_spk_counts[ep].get(spk, 0) + 1
        ep_totals[ep] = ep_totals.get(ep, 0) + 1

    changes = [1.0 if bool(s.get("is_speaker_change", False)) else 0.0 for s in segments]
    rows: list[list[float]] = []
    for i, (s, ep) in enumerate(zip(segments, ep_ids)):
        pause_before = float(s.get("pause_before_sec", 0.0))
        win = [
            changes[j]
            for j in range(max(0, i - 1), min(n, i + 2))
            if ep_ids[j] == ep
        ]
        turn_density = float(np.mean(win)) if win else 0.0
        spk = str(s.get("speaker_id", "SPEAKER_00"))
        dom = ep_spk_counts[ep].get(spk, 1) / max(ep_totals[ep], 1)
        rows.append([changes[i], pause_before, turn_density, float(dom)])

    return np.asarray(rows, dtype=np.float32)
