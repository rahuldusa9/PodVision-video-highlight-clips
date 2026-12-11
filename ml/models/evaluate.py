"""Evaluation metrics, validation-based threshold calibration, and error analysis."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def ndcg_at_k(y_true_scores: np.ndarray, y_pred_scores: np.ndarray, k: int) -> float:
    """Compute NDCG@K using continuous relevance scores (e.g. replay scores) or binary labels."""
    n = len(y_true_scores)
    if n == 0:
        return 0.0
    k_eff = min(k, n)
    order_pred = np.argsort(y_pred_scores)[::-1][:k_eff]
    gains_pred = np.asarray(y_true_scores, dtype=np.float64)[order_pred]
    discounts = np.log2(np.arange(2, k_eff + 2))
    dcg = float(np.sum(gains_pred / discounts))

    order_ideal = np.argsort(y_true_scores)[::-1][:k_eff]
    gains_ideal = np.asarray(y_true_scores, dtype=np.float64)[order_ideal]
    idcg = float(np.sum(gains_ideal / discounts))
    return (dcg / idcg) if idcg > 1e-12 else 0.0


def evaluate_ranking_and_classification(
    y_true_bin: np.ndarray,
    y_prob: np.ndarray,
    episode_ids: Sequence[str],
    y_relevance: np.ndarray | None = None,
    k_values: Sequence[int] = (3, 5, 10),
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute pooled classification metrics and episode-averaged Precision@K, Recall@K, NDCG@K."""
    y_bin = np.asarray(y_true_bin, dtype=np.int32)
    probs = np.asarray(y_prob, dtype=np.float64)
    rel = np.asarray(y_relevance, dtype=np.float64) if y_relevance is not None else y_bin.astype(np.float64)
    preds = (probs >= threshold).astype(np.int32)

    pr_auc = float(average_precision_score(y_bin, probs)) if len(np.unique(y_bin)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y_bin, probs)) if len(np.unique(y_bin)) > 1 else 0.5
    f1 = float(f1_score(y_bin, preds, zero_division=0))
    prec = float(precision_score(y_bin, preds, zero_division=0))
    rec = float(recall_score(y_bin, preds, zero_division=0))

    metrics: dict[str, float] = {
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "f1": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "threshold": round(float(threshold), 4),
    }

    ep_to_indices: dict[str, list[int]] = {}
    for idx, ep in enumerate(episode_ids):
        ep_to_indices.setdefault(str(ep), []).append(idx)

    for k in k_values:
        p_list, r_list, n_list, hit_list = [], [], [], []
        for idxs in ep_to_indices.values():
            ep_bin = y_bin[idxs]
            ep_prob = probs[idxs]
            ep_rel = rel[idxs]
            n_pos = int(np.sum(ep_bin))
            if n_pos == 0:
                continue
            k_eff = min(k, len(idxs))
            top_idx = np.argsort(ep_prob)[::-1][:k_eff]
            hits = int(np.sum(ep_bin[top_idx]))
            p_list.append(hits / k_eff)
            r_list.append(hits / n_pos)
            n_list.append(ndcg_at_k(ep_rel, ep_prob, k))
            hit_list.append(1.0 if hits > 0 else 0.0)
        metrics[f"precision_at_{k}"] = round(float(np.mean(p_list)) if p_list else 0.0, 4)
        metrics[f"recall_at_{k}"] = round(float(np.mean(r_list)) if r_list else 0.0, 4)
        metrics[f"ndcg_at_{k}"] = round(float(np.mean(n_list)) if n_list else 0.0, 4)
        metrics[f"hit_at_{k}"] = round(float(np.mean(hit_list)) if hit_list else 0.0, 4)

    return metrics


def find_best_f1_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    """Tune binary decision threshold strictly on the validation set."""
    best_th = 0.05
    best_f1 = -1.0
    for th in np.linspace(0.02, 0.80, 79):
        preds = (val_probs >= th).astype(np.int32)
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return best_th


class ProbabilityCalibrator:
    """Isotonic probability calibrator fit strictly on validation predictions."""

    def __init__(self) -> None:
        self.iso = IsotonicRegression(out_of_bounds="clip")
        self._fitted = False

    def fit(self, val_probs: np.ndarray, y_val: np.ndarray) -> "ProbabilityCalibrator":
        if len(np.unique(y_val)) > 1:
            self.iso.fit(val_probs, y_val)
            self._fitted = True
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if not self._fitted:
            return np.clip(probs, 0.0, 1.0)
        return np.clip(self.iso.transform(probs), 0.0, 1.0)


def run_error_analysis(
    df_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Summarize false positive/negative rates across position & length buckets."""
    preds = (y_prob >= threshold).astype(np.int32)
    work = df_meta.copy()
    work["y_true"] = y_true
    work["y_prob"] = y_prob
    work["y_pred"] = preds
    work["error_type"] = np.where(
        (work["y_true"] == 1) & (work["y_pred"] == 0),
        "false_negative",
        np.where((work["y_true"] == 0) & (work["y_pred"] == 1), "false_positive", "correct"),
    )

    counts = work["error_type"].value_counts().to_dict()
    pos_buckets = {}
    if "relative_position" in work.columns:
        bins = pd.cut(work["relative_position"], bins=[-0.01, 0.25, 0.75, 1.01], labels=["early", "middle", "late"])
        for grp_name, grp in work.groupby(bins, observed=False):
            if len(grp) == 0:
                continue
            pos_buckets[str(grp_name)] = {
                "count": int(len(grp)),
                "true_highlight_rate": round(float(grp["y_true"].mean()), 4),
                "fp_rate": round(float(((grp["y_true"] == 0) & (grp["y_pred"] == 1)).mean()), 4),
                "fn_rate": round(float(((grp["y_true"] == 1) & (grp["y_pred"] == 0)).mean()), 4),
            }

    return {"counts": {str(k): int(v) for k, v in counts.items()}, "by_position_bucket": pos_buckets}
