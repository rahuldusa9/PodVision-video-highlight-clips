"""HTTP client for local Ollama inference with model discovery & graceful fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from ml.config import load_yaml

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def load_llm_config() -> dict[str, Any]:
    return load_yaml("configs/llm.yaml")


def extract_json_payload(raw_text: str) -> Any:
    """Robustly parse JSON object/array from local LLM output (handles think tags & code fences)."""
    txt = _THINK_TAG_RE.sub("", raw_text or "").strip()
    m = _CODE_FENCE_RE.search(txt)
    if m:
        txt = m.group(1).strip()

    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        pass

    # Attempt substring slice from first { or [ to matching last } or ]
    first_obj = txt.find("{")
    first_arr = txt.find("[")
    starts = [i for i in (first_obj, first_arr) if i != -1]
    if not starts:
        raise ValueError("No JSON delimiter found in LLM response.")
    start = min(starts)
    end_char = "}" if txt[start] == "{" else "]"
    end = txt.rfind(end_char)
    if end <= start:
        raise ValueError("Unterminated JSON payload in LLM response.")
    return json.loads(txt[start : end + 1])


class OllamaClient:
    """Lightweight synchronous client over local Ollama REST API (127.0.0.1:11434)."""

    def __init__(
        self,
        base_url: str | None = None,
        default_model: str | None = None,
        timeout_sec: float | None = None,
    ) -> None:
        cfg = load_llm_config()
        self.base_url = (base_url or cfg.get("base_url") or "http://127.0.0.1:11434").rstrip("/")
        self.default_model = str(default_model or cfg.get("default_model") or "qwen2.5:3b-instruct")
        self.fallback_models: list[str] = list(cfg.get("fallback_models") or [])
        inf = cfg.get("inference") or {}
        self.timeout_sec = float(timeout_sec or inf.get("timeout_sec", 90.0))
        self.temperature = float(inf.get("temperature", 0.2))
        self.num_ctx = int(inf.get("num_ctx", 4096))

    def list_models(self) -> list[str]:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
        return [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]

    def resolve_model(self, requested_model: str | None = None) -> tuple[str | None, list[str]]:
        """Return (usable_model, installed_models); returns (None, []) if Ollama is unreachable."""
        try:
            installed = self.list_models()
        except Exception:  # noqa: BLE001
            return None, []
        if not installed:
            return None, []

        candidates = []
        if requested_model and requested_model.strip():
            candidates.append(requested_model.strip())
        candidates.append(self.default_model)
        candidates.extend(self.fallback_models)

        for cand in candidates:
            if cand in installed:
                return cand, installed
            # Match base prefix e.g. 'qwen2.5:3b' matches 'qwen2.5:3b-instruct-q4_K_M'
            prefix = cand.split(":")[0]
            for ins in installed:
                if ins.startswith(cand) or (":" not in cand and ins.startswith(prefix)):
                    return ins, installed
        return installed[0], installed

    def status(self, requested_model: str | None = None) -> dict[str, Any]:
        """Non-throwing health/status summary for UI and pipeline routing."""
        try:
            installed = self.list_models()
            resolved, _ = self.resolve_model(requested_model)
            return {
                "provider": "ollama",
                "available": True,
                "base_url": self.base_url,
                "default_model": self.default_model,
                "active_model": resolved,
                "installed_models": installed,
                "error": None if installed else "Ollama is running with no models pulled.",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "provider": "ollama",
                "available": False,
                "base_url": self.base_url,
                "default_model": self.default_model,
                "active_model": None,
                "installed_models": [],
                "error": str(exc),
            }

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float | None = None,
    ) -> tuple[Any, str]:
        """Call Ollama /api/chat expecting JSON output; returns (parsed_json, model_used)."""
        chosen, _ = self.resolve_model(model)
        if not chosen:
            raise RuntimeError(f"Ollama unavailable at {self.base_url} or no models installed.")

        payload = {
            "model": chosen,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": self.temperature if temperature is None else float(temperature),
                "num_ctx": self.num_ctx,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        content = str((data.get("message") or {}).get("content") or "")
        parsed = extract_json_payload(content)
        return parsed, chosen
