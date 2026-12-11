"""Stage 3B: Train, calibrate, ablate, and evaluate all 5 ML models + baselines via MLflow."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch

from ml.config import PROJECT_ROOT, load_datasets_config, load_train_config
from ml.datasets.base import assert_disjoint_groups
from ml.models.baselines import BM25TitleBaseline, PositionalFrequencyBaseline, RandomBaseline
from ml.models.evaluate import (
    ProbabilityCalibrator,
    evaluate_ranking_and_classification,
    find_best_f1_threshold,
    run_error_analysis,
)
from ml.models.fusion_net import FusionHighlightModel
from ml.models.tabular_models import (
    ScaledLogisticRegression,
    train_lightgbm,
    train_random_forest,
    train_xgboost,
)


def _load_feature_store(data_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    schema = json.loads((data_dir / "feature_schema.json").read_text(encoding="utf-8"))
    splits: dict[str, dict[str, Any]] = {}
    for sp in ["train", "val", "test"]:
        meta = pd.read_parquet(data_dir / f"{sp}_meta.parquet")
        npz = np.load(data_dir / f"{sp}_features.npz")
        x_full = np.hstack([npz["x_text"], npz["x_audio"], npz["x_emo"]]).astype(np.float32)
        splits[sp] = {
            "meta": meta,
            "x_text": npz["x_text"],
            "x_audio": npz["x_audio"],
            "x_emo": npz["x_emo"],
            "x_full": x_full,
            "y_bin": npz["y_bin"],
            "y_score": npz["y_score"],
            "ep_ids": meta["episode_id"].astype(str).tolist(),
        }
    assert_disjoint_groups(
        {sp: set(d["ep_ids"]) for sp, d in splits.items()},
        entity_name="highlight_episode_id",
    )
    return splits, schema


def _evaluate_with_val_calibration(
    name: str,
    val_probs: np.ndarray,
    test_probs: np.ndarray,
    splits: dict[str, dict[str, Any]],
    k_values: list[int],
) -> tuple[dict[str, float], ProbabilityCalibrator, float, np.ndarray]:
    calibrator = ProbabilityCalibrator().fit(val_probs, splits["val"]["y_bin"])
    val_cal = calibrator.transform(val_probs)
    test_cal = calibrator.transform(test_probs)
    best_th = find_best_f1_threshold(splits["val"]["y_bin"], val_cal)

    metrics = evaluate_ranking_and_classification(
        y_true_bin=splits["test"]["y_bin"],
        y_prob=test_cal,
        episode_ids=splits["test"]["ep_ids"],
        y_relevance=splits["test"]["y_score"],
        k_values=k_values,
        threshold=best_th,
    )
    return metrics, calibrator, best_th, test_cal


def run_experiments(data_dir: Path, profile: str = "cpu") -> dict[str, Any]:
    cfg = load_train_config(profile)
    k_values = list(cfg["experiment"]["k_values"])
    device = cfg["runtime"]["device"]
    splits, schema = _load_feature_store(data_dir)

    mlflow.set_tracking_uri(cfg["experiment"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["experiment"]["experiment_name"])

    results: dict[str, Any] = {"models": {}, "ablations": {}, "per_language_test": {}}

    # 1. Baselines
    rand_b = RandomBaseline(seed=42)
    rand_val = rand_b.predict_proba(len(splits["val"]["y_bin"]))
    rand_test = rand_b.predict_proba(len(splits["test"]["y_bin"]))
    m_rand, _, _, _ = _evaluate_with_val_calibration("random", rand_val, rand_test, splits, k_values)
    results["models"]["baseline_random"] = m_rand

    pos_b = PositionalFrequencyBaseline(n_bins=20).fit(
        splits["train"]["meta"]["relative_position"].to_numpy(dtype=np.float32),
        splits["train"]["y_bin"],
    )
    pos_val = pos_b.predict_proba(splits["val"]["meta"]["relative_position"].to_numpy(dtype=np.float32))
    pos_test = pos_b.predict_proba(splits["test"]["meta"]["relative_position"].to_numpy(dtype=np.float32))
    m_pos, _, _, _ = _evaluate_with_val_calibration("pos_freq", pos_val, pos_test, splits, k_values)
    results["models"]["baseline_positional_freq"] = m_pos

    bm25_val = BM25TitleBaseline.score_episodes(
        splits["val"]["meta"]["text"].fillna("").tolist(),
        splits["val"]["meta"]["title"].fillna("").tolist(),
        splits["val"]["ep_ids"],
    )
    bm25_test = BM25TitleBaseline.score_episodes(
        splits["test"]["meta"]["text"].fillna("").tolist(),
        splits["test"]["meta"]["title"].fillna("").tolist(),
        splits["test"]["ep_ids"],
    )
    m_bm25, _, _, _ = _evaluate_with_val_calibration("bm25", bm25_val, bm25_test, splits, k_values)
    results["models"]["baseline_bm25"] = m_bm25

    # 2. Five Trained ML Models
    x_tr, y_tr = splits["train"]["x_full"], splits["train"]["y_bin"]
    x_va, y_va = splits["val"]["x_full"], splits["val"]["y_bin"]
    x_te = splits["test"]["x_full"]

    trained_artifacts: dict[str, dict[str, Any]] = {}

    # Model 1: Logistic Regression
    t0 = time.perf_counter()
    lr = ScaledLogisticRegression(
        c_val=float(cfg["models"]["logistic_regression"]["C"]),
        max_iter=int(cfg["models"]["logistic_regression"]["max_iter"]),
    ).fit(x_tr, y_tr)
    lr_t = time.perf_counter() - t0
    m_lr, cal_lr, th_lr, p_lr = _evaluate_with_val_calibration(
        "logreg", lr.predict_proba(x_va), lr.predict_proba(x_te), splits, k_values
    )
    m_lr["train_sec"] = round(lr_t, 2)
    results["models"]["logistic_regression"] = m_lr
    trained_artifacts["logistic_regression"] = {"model": lr, "calibrator": cal_lr, "threshold": th_lr, "probs": p_lr}

    # Model 2: Random Forest
    t0 = time.perf_counter()
    rf = train_random_forest(x_tr, y_tr, cfg["models"]["random_forest"])
    rf_t = time.perf_counter() - t0
    m_rf, cal_rf, th_rf, p_rf = _evaluate_with_val_calibration(
        "rf", rf.predict_proba(x_va)[:, 1], rf.predict_proba(x_te)[:, 1], splits, k_values
    )
    m_rf["train_sec"] = round(rf_t, 2)
    results["models"]["random_forest"] = m_rf
    trained_artifacts["random_forest"] = {"model": rf, "calibrator": cal_rf, "threshold": th_rf, "probs": p_rf}

    # Model 3: XGBoost
    t0 = time.perf_counter()
    xgb_clf = train_xgboost(x_tr, y_tr, x_va, y_va, cfg["models"]["xgboost"])
    xgb_t = time.perf_counter() - t0
    m_xgb, cal_xgb, th_xgb, p_xgb = _evaluate_with_val_calibration(
        "xgb", xgb_clf.predict_proba(x_va)[:, 1], xgb_clf.predict_proba(x_te)[:, 1], splits, k_values
    )
    m_xgb["train_sec"] = round(xgb_t, 2)
    results["models"]["xgboost"] = m_xgb
    trained_artifacts["xgboost"] = {"model": xgb_clf, "calibrator": cal_xgb, "threshold": th_xgb, "probs": p_xgb}

    # Model 4: LightGBM
    t0 = time.perf_counter()
    lgb_clf = train_lightgbm(x_tr, y_tr, x_va, y_va, cfg["models"]["lightgbm"])
    lgb_t = time.perf_counter() - t0
    m_lgb, cal_lgb, th_lgb, p_lgb = _evaluate_with_val_calibration(
        "lgb", lgb_clf.predict_proba(x_va)[:, 1], lgb_clf.predict_proba(x_te)[:, 1], splits, k_values
    )
    m_lgb["train_sec"] = round(lgb_t, 2)
    results["models"]["lightgbm"] = m_lgb
    trained_artifacts["lightgbm"] = {"model": lgb_clf, "calibrator": cal_lgb, "threshold": th_lgb, "probs": p_lgb}

    # Model 5: PyTorch Multimodal Gated Fusion Network
    t0 = time.perf_counter()
    fusion = FusionHighlightModel(
        text_dim=int(schema["text_dim"]),
        audio_dim=int(schema["audio_dim"]),
        emotion_dim=int(schema["emotion_dim"]),
        cfg=cfg["models"]["fusion_net"],
        device=device,
    ).fit(x_tr, y_tr, x_va, y_va)
    fus_t = time.perf_counter() - t0
    m_fus, cal_fus, th_fus, p_fus = _evaluate_with_val_calibration(
        "fusion_net", fusion.predict_proba(x_va), fusion.predict_proba(x_te), splits, k_values
    )
    m_fus["train_sec"] = round(fus_t, 2)
    results["models"]["multimodal_fusion_net"] = m_fus
    trained_artifacts["multimodal_fusion_net"] = {"model": fusion, "calibrator": cal_fus, "threshold": th_fus, "probs": p_fus}

    # Log all models to MLflow
    for model_name, metrics in results["models"].items():
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params({"model_family": model_name, "profile": profile})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

    # Select winner by PR-AUC + NDCG@5 composite
    ml_candidates = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "multimodal_fusion_net"]
    winner_name = max(
        ml_candidates,
        key=lambda n: 0.5 * results["models"][n]["pr_auc"] + 0.5 * results["models"][n]["ndcg_at_5"],
    )
    winner = trained_artifacts[winner_name]
    results["winner_model"] = winner_name

    # 3. Modality Ablation Studies (using LightGBM & LogisticRegression for clear attribution)
    ablation_configs = {
        "text_only": (splits["train"]["x_text"], splits["val"]["x_text"], splits["test"]["x_text"]),
        "audio_speaker_only": (splits["train"]["x_audio"], splits["val"]["x_audio"], splits["test"]["x_audio"]),
        "text_plus_meld_emotion": (
            np.hstack([splits["train"]["x_text"], splits["train"]["x_emo"]]),
            np.hstack([splits["val"]["x_text"], splits["val"]["x_emo"]]),
            np.hstack([splits["test"]["x_text"], splits["test"]["x_emo"]]),
        ),
        "full_multimodal": (x_tr, x_va, x_te),
    }
    for abl_name, (ax_tr, ax_va, ax_te) in ablation_configs.items():
        abl_clf = train_random_forest(ax_tr, y_tr, cfg["models"]["random_forest"])
        abl_m, _, _, _ = _evaluate_with_val_calibration(
            f"ablation_{abl_name}",
            abl_clf.predict_proba(ax_va)[:, 1],
            abl_clf.predict_proba(ax_te)[:, 1],
            splits,
            k_values,
        )
        results["ablations"][abl_name] = abl_m
        with mlflow.start_run(run_name=f"ablation_rf_{abl_name}"):
            mlflow.log_params({"ablation": abl_name, "model_family": "random_forest"})
            mlflow.log_metrics({k: float(v) for k, v in abl_m.items()})

    # 4. Feature Importance & Fusion Modality Gate Weights
    feat_names = schema["all_feature_names"]
    rf_imp = rf.feature_importances_.astype(float)
    top_idx = np.argsort(rf_imp)[::-1][:20]
    results["top_features_random_forest"] = [
        {"feature": feat_names[i], "importance": round(float(rf_imp[i]), 6)}
        for i in top_idx
    ]
    lgb_imp = lgb_clf.feature_importances_.astype(float)
    top_lgb_idx = np.argsort(lgb_imp)[::-1][:20]
    results["top_features_lightgbm"] = [
        {"feature": feat_names[i], "importance": float(lgb_imp[i])}
        for i in top_lgb_idx
    ]
    gate_weights = fusion.predict_modality_weights(x_te)
    results["fusion_modality_weights"] = {
        "text_weight_mean": round(float(np.mean(gate_weights[:, 0])), 4),
        "audio_weight_mean": round(float(np.mean(gate_weights[:, 1])), 4),
        "emotion_weight_mean": round(float(np.mean(gate_weights[:, 2])), 4),
    }

    # 5. Per-Language Test Breakdown & Error Analysis
    test_meta = splits["test"]["meta"].reset_index(drop=True)
    if "language" in test_meta.columns:
        for lang, grp in test_meta.groupby("language"):
            idxs = grp.index.to_numpy()
            if len(idxs) < 5 or len(np.unique(splits["test"]["y_bin"][idxs])) < 2:
                continue
            lang_m = evaluate_ranking_and_classification(
                y_true_bin=splits["test"]["y_bin"][idxs],
                y_prob=winner["probs"][idxs],
                episode_ids=grp["episode_id"].astype(str).tolist(),
                y_relevance=splits["test"]["y_score"][idxs],
                k_values=k_values,
                threshold=winner["threshold"],
            )
            lang_m["segments"] = int(len(idxs))
            results["per_language_test"][str(lang)] = lang_m

    results["error_analysis"] = run_error_analysis(
        test_meta,
        splits["test"]["y_bin"],
        winner["probs"],
        threshold=winner["threshold"],
    )

    # 6. Export deployable highlight model artifact
    art_dir = PROJECT_ROOT / "artifacts" / "highlight_model"
    art_dir.mkdir(parents=True, exist_ok=True)
    bundle: dict[str, Any] = {
        "model_name": winner_name,
        "calibrator": winner["calibrator"],
        "threshold": float(winner["threshold"]),
        "schema": schema,
        "tfidf_svd_path": str(data_dir / "tfidf_svd.joblib"),
    }
    if winner_name == "multimodal_fusion_net":
        torch.save(
            {
                "state_dict": fusion.net.state_dict(),
                "scaler": fusion.scaler,
                "text_dim": fusion.text_dim,
                "audio_dim": fusion.audio_dim,
                "emotion_dim": fusion.emotion_dim,
                "cfg": fusion.cfg,
            },
            art_dir / "fusion_net.pt",
        )
        bundle["fusion_weights_path"] = str(art_dir / "fusion_net.pt")
    else:
        bundle["estimator"] = winner["model"]

    joblib.dump(bundle, art_dir / "bundle.joblib")
    # Also copy tfidf_svd & hubert_svd alongside bundle for self-contained inference
    joblib.dump(joblib.load(data_dir / "tfidf_svd.joblib"), art_dir / "tfidf_svd.joblib")
    bundle["tfidf_svd_path"] = str(art_dir / "tfidf_svd.joblib")
    if (data_dir / "hubert_svd.joblib").exists():
        joblib.dump(joblib.load(data_dir / "hubert_svd.joblib"), art_dir / "hubert_svd.joblib")
        bundle["hubert_svd_path"] = str(art_dir / "hubert_svd.joblib")
    joblib.dump(bundle, art_dir / "bundle.joblib")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate highlight models.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / load_datasets_config()["processed_dir"] / "rhapsody_multimodal",
    )
    parser.add_argument("--profile", type=str, default="cpu", choices=["cpu", "t4"])
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs" / "highlight_experiments.json",
    )
    args = parser.parse_args()

    results = run_experiments(args.data_dir, profile=args.profile)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Highlight Model Comparison (Test Set) ===")
    print(f"{'Model':<26} {'PR-AUC':<8} {'F1':<8} {'P@5':<8} {'R@5':<8} {'NDCG@5':<8}")
    print("-" * 70)
    for name, m in results["models"].items():
        print(
            f"{name:<26} {m['pr_auc']:<8.4f} {m['f1']:<8.4f} "
            f"{m['precision_at_5']:<8.4f} {m['recall_at_5']:<8.4f} {m['ndcg_at_5']:<8.4f}"
        )
    print(f"\nWinner model exported: {results['winner_model']}")
    print(f"Saved full experiment report to {args.output}")


if __name__ == "__main__":
    main()
