"""Tabular ML models for podcast highlight prediction (LogReg, RF, XGBoost, LightGBM)."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def compute_pos_weight(y_train: np.ndarray) -> float:
    n_pos = max(int(np.sum(y_train == 1)), 1)
    n_neg = max(int(np.sum(y_train == 0)), 1)
    return float(n_neg / n_pos)


class ScaledLogisticRegression:
    """Logistic Regression wrapped with train-only StandardScaler."""

    def __init__(self, c_val: float = 1.0, max_iter: int = 1000) -> None:
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            C=c_val,
            max_iter=max_iter,
            class_weight="balanced",
            random_state=42,
        )

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "ScaledLogisticRegression":
        x_s = self.scaler.fit_transform(x_train)
        self.clf.fit(x_s, y_train)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_s = self.scaler.transform(x)
        return self.clf.predict_proba(x_s)[:, 1].astype(np.float32)

    def feature_importances(self) -> np.ndarray:
        return np.abs(self.clf.coef_[0]).astype(np.float32)


def train_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    cfg: dict[str, Any],
) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=int(cfg.get("n_estimators", 300)),
        max_depth=cfg.get("max_depth", 16),
        min_samples_leaf=int(cfg.get("min_samples_leaf", 5)),
        class_weight=cfg.get("class_weight", "balanced_subsample"),
        n_jobs=int(cfg.get("n_jobs", -1)),
        random_state=42,
    )
    clf.fit(x_train, y_train)
    return clf


def train_xgboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict[str, Any],
) -> xgb.XGBClassifier:
    pos_weight = min(compute_pos_weight(y_train), 10.0)
    clf = xgb.XGBClassifier(
        n_estimators=int(cfg.get("n_estimators", 400)),
        max_depth=int(min(int(cfg.get("max_depth", 6)), 5)),
        min_child_weight=10,
        reg_lambda=5.0,
        reg_alpha=1.0,
        learning_rate=float(cfg.get("learning_rate", 0.05)),
        subsample=float(cfg.get("subsample", 0.8)),
        colsample_bytree=float(cfg.get("colsample_bytree", 0.8)),
        scale_pos_weight=pos_weight,
        tree_method=cfg.get("tree_method", "hist"),
        device=cfg.get("device", "cpu"),
        eval_metric="aucpr",
        early_stopping_rounds=40,
        n_jobs=int(cfg.get("n_jobs", -1)),
        random_state=42,
    )
    clf.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    return clf


def train_lightgbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict[str, Any],
) -> lgb.LGBMClassifier:
    pos_weight = min(compute_pos_weight(y_train), 10.0)
    clf = lgb.LGBMClassifier(
        n_estimators=int(cfg.get("n_estimators", 400)),
        num_leaves=int(min(int(cfg.get("num_leaves", 31)), 23)),
        max_depth=6,
        min_child_samples=30,
        reg_lambda=5.0,
        reg_alpha=1.0,
        learning_rate=float(cfg.get("learning_rate", 0.05)),
        subsample=float(cfg.get("subsample", 0.8)),
        colsample_bytree=float(cfg.get("colsample_bytree", 0.8)),
        scale_pos_weight=pos_weight,
        n_jobs=int(cfg.get("n_jobs", -1)),
        random_state=42,
        verbose=-1,
    )
    clf.fit(
        x_train,
        y_train,
        eval_set=[(x_val, y_val)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    return clf
