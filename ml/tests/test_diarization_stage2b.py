"""Stage 2B offline unit tests for speaker diarization on synthetic distinct voices."""

from __future__ import annotations

import numpy as np

from engine.diarization import SpeakerDiarizer


def _synth_voice(freq_hz: float, duration: float = 1.5, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    sig = 0.4 * np.sin(2 * np.pi * freq_hz * t) + 0.25 * np.sin(2 * np.pi * 2 * freq_hz * t)
    sig += 0.08 * np.sin(2 * np.pi * 3 * freq_hz * t)
    return sig.astype(np.float32)


def test_diarizer_separates_two_distinct_synthetic_speakers() -> None:
    sr = 16000
    sp_a = _synth_voice(115.0, 1.5, sr)
    sp_b = _synth_voice(235.0, 1.5, sr)
    wav = np.concatenate([sp_a, sp_b, sp_a, sp_b, sp_a, sp_b])
    segs = [
        {"segment_idx": i, "start": i * 1.5, "end": (i + 1) * 1.5, "text": f"turn {i}"}
        for i in range(6)
    ]

    diarizer = SpeakerDiarizer(max_speakers=4)
    res = diarizer.diarize(wav, segs)
    assert res["num_speakers"] == 2
    labels = [s["speaker_id"] for s in res["segments"]]
    assert labels[0] == labels[2] == labels[4]
    assert labels[1] == labels[3] == labels[5]
    assert labels[0] != labels[1]
    assert res["turn_changes"] == 5
