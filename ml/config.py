"""Configuration loader for datasets, features, and CPU/T4 training."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file relative to PROJECT_ROOT if not absolute."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


def load_datasets_config() -> dict[str, Any]:
    """Return parsed configs/datasets.yaml."""
    return load_yaml(CONFIGS_DIR / "datasets.yaml")


def load_features_config() -> dict[str, Any]:
    """Return parsed configs/features.yaml."""
    return load_yaml(CONFIGS_DIR / "features.yaml")


def load_train_config(profile: str = "cpu") -> dict[str, Any]:
    """Return training config for 'cpu' or 't4'."""
    if profile not in {"cpu", "t4"}:
        raise ValueError(f"Unsupported training profile '{profile}'; expected 'cpu' or 't4'.")
    return load_yaml(CONFIGS_DIR / f"train_{profile}.yaml")
