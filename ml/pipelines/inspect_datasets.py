"""Stage 1 dataset audit and open-dataset ingestion pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.config import PROJECT_ROOT
from ml.datasets.ami import inspect_ami
from ml.datasets.base import DatasetStatus
from ml.datasets.fleurs import inspect_fleurs
from ml.datasets.indicvoices import probe_indicvoices_status
from ml.datasets.meld import inspect_meld
from ml.datasets.mrhisum import inspect_mrhisum
from ml.datasets.rhapsody import probe_rhapsody_status
from ml.datasets.youtube_podcast import inspect_youtube_podcast_emotion


def run_audit(include_gated_probes: bool = True) -> list[DatasetStatus]:
    """Run independent verification checks across all configured datasets."""
    checks = [
        ("mrhisum", lambda: inspect_mrhisum(max_gt_videos=200)),
        ("meld", inspect_meld),
        ("fleurs", inspect_fleurs),
        ("ami", lambda: inspect_ami(sample_rows=30)),
        ("yt_podcast_emo", inspect_youtube_podcast_emotion),
    ]
    if include_gated_probes:
        checks.extend(
            [
                ("rhapsody", probe_rhapsody_status),
                ("indicvoices", probe_indicvoices_status),
            ]
        )

    results: list[DatasetStatus] = []
    for label, fn in checks:
        print(f"[audit] Checking {label}...", flush=True)
        status = fn()
        print(f"[audit] Done {label}: open={status.accessible_without_token}, samples={status.sample_count}", flush=True)
        results.append(status)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and verify configured datasets.")
    parser.add_argument(
        "--skip-gated",
        action="store_true",
        help="Skip probing gated Hugging Face datasets (rhapsody, indicvoices).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs" / "dataset_audit.json",
        help="Output JSON report path.",
    )
    args = parser.parse_args()

    statuses = run_audit(include_gated_probes=not args.skip_gated)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = [s.to_dict() for s in statuses]
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"{'Dataset':<14} {'Open':<6} {'Samples':<10} {'License':<18} Notes")
    print("-" * 92)
    for s in statuses:
        open_flag = "YES" if s.accessible_without_token else "NO"
        print(f"{s.name:<14} {open_flag:<6} {s.sample_count:<10} {s.license_info:<18} {s.notes}")
    print(f"\nSaved dataset audit report to: {args.output}")


if __name__ == "__main__":
    main()
