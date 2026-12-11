"""Optional Kaggle T4 GPU training runner (runs full-scale Mr. HiSum or RHAPSODY sweeps)."""

from __future__ import annotations

from pathlib import Path

from ml.config import PROJECT_ROOT
from ml.pipelines.build_features import build_rhapsody_multimodal_dataset
from ml.pipelines.train_highlights import run_experiments
from ml.pipelines.train_meld_emotion import train_and_evaluate as train_meld


def main() -> None:
    print("[kaggle-t4] Step 1/3: Training auxiliary MELD emotion extractor on CUDA...")
    train_meld(device="cuda")

    print("[kaggle-t4] Step 2/3: Building larger multimodal RHAPSODY feature store on CUDA...")
    data_dir = build_rhapsody_multimodal_dataset(
        train_shards=10,
        val_shards=3,
        test_shards=4,
        max_train_episodes=800,
        max_val_episodes=200,
        max_test_episodes=250,
        device="cuda",
    )

    print("[kaggle-t4] Step 3/3: Training all 5 ML models & ablations with MLflow...")
    results = run_experiments(data_dir=Path(data_dir), profile="t4")
    out = PROJECT_ROOT / "docs" / "highlight_experiments_t4.json"
    import json

    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[kaggle-t4] Done. Winner={results['winner_model']}, report={out}")


if __name__ == "__main__":
    main()
