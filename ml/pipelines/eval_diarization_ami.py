"""Stage 2B validation: Evaluate CPU speaker diarization on AMI Meeting Corpus."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from engine.diarization import SpeakerDiarizer
from ml.config import PROJECT_ROOT, load_train_config
from ml.datasets.ami import stream_ami_utterances


def evaluate_ami_meetings(max_rows: int = 180, min_turns_per_meeting: int = 8) -> dict[str, Any]:
    """Group streamed AMI test utterances by meeting_id and evaluate diarizer clustering & turn changes."""
    rows = stream_ami_utterances(split="test", config="ihm", max_rows=max_rows, decode_audio=True)
    by_meeting: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_meeting[row["meeting_id"]].append(row)

    diarizer = SpeakerDiarizer(max_speakers=6)
    meeting_reports: list[dict[str, Any]] = []

    for meeting_id, utts in by_meeting.items():
        utts = sorted(utts, key=lambda x: x["begin_time"])
        if len(utts) < min_turns_per_meeting:
            continue
        true_speakers = [u["speaker_id"] for u in utts]
        if len(set(true_speakers)) < 2:
            continue

        # Concatenate meeting utterances sequentially with brief realistic silence gaps
        gap = np.zeros(int(0.2 * 16000), dtype=np.float32)
        audio_chunks: list[np.ndarray] = []
        segments: list[dict[str, Any]] = []
        cursor = 0.0
        for idx, u in enumerate(utts):
            arr = np.asarray(u["audio"]["array"], dtype=np.float32)
            dur = len(arr) / 16000.0
            audio_chunks.append(arr)
            segments.append({"segment_idx": idx, "start": cursor, "end": cursor + dur, "text": u["text"]})
            audio_chunks.append(gap)
            cursor += dur + 0.2

        full_wav = np.concatenate(audio_chunks)
        t0 = time.perf_counter()
        out = diarizer.diarize(full_wav, segments)
        elapsed = time.perf_counter() - t0

        pred_speakers = [s["speaker_id"] for s in out["segments"]]
        ari = float(adjusted_rand_score(true_speakers, pred_speakers))
        nmi = float(normalized_mutual_info_score(true_speakers, pred_speakers))

        true_changes = [true_speakers[i] != true_speakers[i - 1] for i in range(1, len(true_speakers))]
        pred_changes = [bool(out["segments"][i]["is_speaker_change"]) for i in range(1, len(out["segments"]))]
        tp = sum(t and p for t, p in zip(true_changes, pred_changes))
        fp = sum((not t) and p for t, p in zip(true_changes, pred_changes))
        fn = sum(t and (not p) for t, p in zip(true_changes, pred_changes))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        meeting_reports.append(
            {
                "meeting_id": meeting_id,
                "num_utterances": len(utts),
                "true_num_speakers": len(set(true_speakers)),
                "pred_num_speakers": out["num_speakers"],
                "ari": round(ari, 4),
                "nmi": round(nmi, 4),
                "turn_change_f1": round(f1, 4),
                "latency_sec": round(elapsed, 3),
            }
        )

    avg_ari = float(np.mean([m["ari"] for m in meeting_reports])) if meeting_reports else 0.0
    avg_nmi = float(np.mean([m["nmi"] for m in meeting_reports])) if meeting_reports else 0.0
    avg_f1 = float(np.mean([m["turn_change_f1"] for m in meeting_reports])) if meeting_reports else 0.0
    return {
        "num_meetings_evaluated": len(meeting_reports),
        "avg_ari": round(avg_ari, 4),
        "avg_nmi": round(avg_nmi, 4),
        "avg_turn_change_f1": round(avg_f1, 4),
        "meetings": meeting_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate speaker diarizer on AMI test meetings.")
    parser.add_argument("--max-rows", type=int, default=180)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs" / "diarization_ami_eval.json",
    )
    args = parser.parse_args()

    train_cfg = load_train_config("cpu")
    mlflow.set_tracking_uri(train_cfg["experiment"]["mlflow_tracking_uri"])
    mlflow.set_experiment("podcast-diarization-ami")

    report = evaluate_ami_meetings(max_rows=args.max_rows)
    with mlflow.start_run(run_name="ami_agglomerative_diarizer"):
        mlflow.log_params({"max_rows": args.max_rows})
        mlflow.log_metrics(
            {
                "avg_ari": report["avg_ari"],
                "avg_nmi": report["avg_nmi"],
                "avg_turn_change_f1": report["avg_turn_change_f1"],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[ami-eval] Meetings={report['num_meetings_evaluated']}, "
        f"ARI={report['avg_ari']:.3f}, NMI={report['avg_nmi']:.3f}, "
        f"TurnChangeF1={report['avg_turn_change_f1']:.3f}"
    )


if __name__ == "__main__":
    main()
