"""Shared dataset status, licensing, and anti-leakage verification helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def prefer_saved_hf_token() -> None:
    """If an invalid HF_TOKEN env var shadows a saved ~/.cache/huggingface/token, unset it."""
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not env_tok:
        return
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if not token_file.exists():
        return
    saved = token_file.read_text(encoding="utf-8").strip()
    if saved and env_tok.strip() != saved:
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)


@dataclass(frozen=True)
class DatasetStatus:
    """Metadata and accessibility status for a single dataset."""

    name: str
    hf_id: str
    role: str
    gated: bool
    accessible_without_token: bool
    license_info: str
    splits_checked: list[str] = field(default_factory=list)
    sample_count: int = 0
    schema_columns: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize status for JSON/Markdown reporting."""
        return {
            "name": self.name,
            "hf_id": self.hf_id,
            "role": self.role,
            "gated": self.gated,
            "accessible_without_token": self.accessible_without_token,
            "license_info": self.license_info,
            "splits_checked": self.splits_checked,
            "sample_count": self.sample_count,
            "schema_columns": self.schema_columns,
            "notes": self.notes,
        }


def assert_disjoint_groups(
    split_groups: dict[str, set[str]],
    entity_name: str = "episode_id",
) -> None:
    """Ensure zero group/episode leakage across train, validation, and test splits."""
    split_names = list(split_groups.keys())
    for i, left in enumerate(split_names):
        for right in split_names[i + 1 :]:
            overlap = split_groups[left].intersection(split_groups[right])
            if overlap:
                sample = sorted(overlap)[:5]
                raise AssertionError(
                    f"Data leakage detected for {entity_name} between '{left}' and '{right}': "
                    f"{len(overlap)} overlapping IDs (sample: {sample})"
                )
