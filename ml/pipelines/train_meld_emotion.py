"""Stage 2C: Train and evaluate auxiliary MELD emotion & sentiment extractor."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from ml.config import PROJECT_ROOT, load_train_config
from ml.datasets.meld import load_meld_text_splits
from ml.features.emotion_extractor import MeldEmotionExtractor, default_emotion_model_path
from ml.features.multilingual_embed import encode_texts_multilingual


def train_and_evaluate(device: str = "cpu", c_grid: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0)) -> dict[str, Any]:
    t0 = time.perf_counter()
    splits = load_meld_text_splits()

    train_df = splits["train"].dropna(subset=["Utterance", "Emotion", "Sentiment"]).reset_index(drop=True)
    dev_df = splits["dev"].dropna(subset=["Utterance", "Emotion", "Sentiment"]).reset_index(drop=True)
    test_df = splits["test"].dropna(subset=["Utterance", "Emotion", "Sentiment"]).reset_index(drop=True)

    print(
        f"[meld-train] Encoding MELD splits (train={len(train_df)}, dev={len(dev_df)}, test={len(test_df)})...",
        flush=True,
    )
    emb_train = encode_texts_multilingual(train_df["Utterance"].astype(str).tolist(), device=device)
    emb_dev = encode_texts_multilingual(dev_df["Utterance"].astype(str).tolist(), device=device)
    emb_test = encode_texts_multilingual(test_df["Utterance"].astype(str).tolist(), device=device)

    x_train = MeldEmotionExtractor.build_inputs(train_df["Utterance"].astype(str).tolist(), emb_train, device=device)
    x_dev = MeldEmotionExtractor.build_inputs(dev_df["Utterance"].astype(str).tolist(), emb_dev, device=device)
    x_test = MeldEmotionExtractor.build_inputs(test_df["Utterance"].astype(str).tolist(), emb_test, device=device)

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_dev_s = scaler.transform(x_dev)
    x_test_s = scaler.transform(x_test)

    y_emo_train = train_df["Emotion"].astype(str).str.lower().values
    y_emo_dev = dev_df["Emotion"].astype(str).str.lower().values
    y_emo_test = test_df["Emotion"].astype(str).str.lower().values

    y_sent_train = train_df["Sentiment"].astype(str).str.lower().values
    y_sent_dev = dev_df["Sentiment"].astype(str).str.lower().values
    y_sent_test = test_df["Sentiment"].astype(str).str.lower().values

    best_emo_clf = None
    best_emo_c = 1.0
    best_emo_dev_f1 = -1.0
    for c_val in c_grid:
        clf = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(x_train_s, y_emo_train)
        pred_dev = clf.predict(x_dev_s)
        macro_f1 = float(f1_score(y_emo_dev, pred_dev, average="macro"))
        if macro_f1 > best_emo_dev_f1:
            best_emo_dev_f1 = macro_f1
            best_emo_c = c_val
            best_emo_clf = clf

    best_sent_clf = None
    best_sent_c = 1.0
    best_sent_dev_f1 = -1.0
    for c_val in c_grid:
        clf = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(x_train_s, y_sent_train)
        pred_dev = clf.predict(x_dev_s)
        macro_f1 = float(f1_score(y_sent_dev, pred_dev, average="macro"))
        if macro_f1 > best_sent_dev_f1:
            best_sent_dev_f1 = macro_f1
            best_sent_c = c_val
            best_sent_clf = clf

    assert best_emo_clf is not None and best_sent_clf is not None
    emo_test_pred = best_emo_clf.predict(x_test_s)
    sent_test_pred = best_sent_clf.predict(x_test_s)

    extractor = MeldEmotionExtractor(best_emo_clf, best_sent_clf, scaler)
    artifact_path = extractor.save(default_emotion_model_path())

    metrics = {
        "best_emotion_C": best_emo_c,
        "best_sentiment_C": best_sent_c,
        "dev_emotion_macro_f1": round(best_emo_dev_f1, 4),
        "dev_sentiment_macro_f1": round(best_sent_dev_f1, 4),
        "test_emotion_accuracy": round(float(accuracy_score(y_emo_test, emo_test_pred)), 4),
        "test_emotion_macro_f1": round(float(f1_score(y_emo_test, emo_test_pred, average="macro")), 4),
        "test_emotion_weighted_f1": round(float(f1_score(y_emo_test, emo_test_pred, average="weighted")), 4),
        "test_sentiment_accuracy": round(float(accuracy_score(y_sent_test, sent_test_pred)), 4),
        "test_sentiment_macro_f1": round(float(f1_score(y_sent_test, sent_test_pred, average="macro")), 4),
        "test_sentiment_weighted_f1": round(float(f1_score(y_sent_test, sent_test_pred, average="weighted")), 4),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "artifact_path": str(artifact_path),
    }

    train_cfg = load_train_config("t4" if device == "cuda" else "cpu")
    mlflow.set_tracking_uri(train_cfg["experiment"]["mlflow_tracking_uri"])
    mlflow.set_experiment("podcast-meld-emotion")
    with mlflow.start_run(run_name="meld_multilingual_minilm_logreg"):
        mlflow.log_params(
            {
                "encoder": "paraphrase-multilingual-MiniLM-L12-v2",
                "best_emotion_C": best_emo_c,
                "best_sentiment_C": best_sent_c,
                "train_rows": len(train_df),
                "dev_rows": len(dev_df),
                "test_rows": len(test_df),
            }
        )
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(artifact_path))

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MELD auxiliary emotion extractor.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "docs" / "meld_emotion_eval.json")
    args = parser.parse_args()

    metrics = train_and_evaluate(device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[meld-train] Completed:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
