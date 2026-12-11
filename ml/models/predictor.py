"""Deployable inference predictor loading the exported ML highlight bundle."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import torch

from engine.asr import detect_language_and_codeswitch
from engine.diarization import load_mono_16k
from ml.config import PROJECT_ROOT
from ml.features.audio_features import (
    add_episode_relative_audio_features,
    extract_segment_audio_features,
)
from ml.features.emotion_extractor import MeldEmotionExtractor, default_emotion_model_path
from ml.features.hubert_features import (
    HubertSvdExtractor,
    assemble_rhapsody_audio_matrix,
    extract_live_hubert_mean,
)
from ml.features.multilingual_embed import encode_texts_multilingual
from ml.features.speaker_features import extract_speaker_features
from ml.features.text_features import TfidfSvdExtractor, extract_linguistic_features
from ml.models.fusion_net import MultimodalGatedFusionNet


def default_highlight_bundle_path() -> Path:
    return PROJECT_ROOT / "artifacts" / "highlight_model" / "bundle.joblib"


class HighlightPredictor:
    """Predicts calibrated highlight probabilities and human-readable explanations."""

    def __init__(self, bundle_path: Path | None = None, device: str = "cpu") -> None:
        self.bundle_path = bundle_path or default_highlight_bundle_path()
        self.device = device
        self.bundle: dict[str, Any] = joblib.load(self.bundle_path)
        self.model_name: str = str(self.bundle["model_name"])
        self.calibrator = self.bundle["calibrator"]
        self.threshold: float = float(self.bundle["threshold"])
        self.schema: dict[str, Any] = self.bundle["schema"]
        self.audio_backend: str = str(self.schema.get("audio_backend", "dsp_audio"))
        self.tfidf_svd = TfidfSvdExtractor.load(Path(self.bundle["tfidf_svd_path"]))
        self.hubert_svd: HubertSvdExtractor | None = None
        if self.bundle.get("hubert_svd_path") and Path(self.bundle["hubert_svd_path"]).exists():
            self.hubert_svd = HubertSvdExtractor.load(Path(self.bundle["hubert_svd_path"]))
        self.emo_extractor = MeldEmotionExtractor.load(default_emotion_model_path())

        self.fusion_net: MultimodalGatedFusionNet | None = None
        self.fusion_scaler = None
        if self.model_name == "multimodal_fusion_net":
            ckpt = torch.load(self.bundle["fusion_weights_path"], map_location="cpu", weights_only=False)
            self.fusion_scaler = ckpt["scaler"]
            self.fusion_net = MultimodalGatedFusionNet(
                text_dim=int(ckpt["text_dim"]),
                audio_dim=int(ckpt["audio_dim"]),
                emotion_dim=int(ckpt["emotion_dim"]),
                hidden_dim=int(ckpt["cfg"].get("hidden_dim", 192)),
                dropout=float(ckpt["cfg"].get("dropout", 0.3)),
            )
            self.fusion_net.load_state_dict(ckpt["state_dict"])
            self.fusion_net.eval()

    def score_segments(
        self,
        segments: Sequence[dict[str, Any]],
        audio: str | Path | np.ndarray,
        episode_id: str = "live_podcast",
        media_duration_sec: float | None = None,
    ) -> list[dict[str, Any]]:
        """Extract exact training-parity features and score each candidate segment."""
        if not segments:
            return []

        wav = load_mono_16k(audio, sample_rate=16000)
        total_dur = media_duration_sec or max(len(wav) / 16000.0, float(segments[-1]["end"]), 1.0)

        texts = [str(s.get("text", "")).strip() for s in segments]
        ep_ids = [episode_id] * len(segments)
        rel_pos = [float(s["start"]) / total_dur for s in segments]

        emb = encode_texts_multilingual(texts, device=self.device)
        svd_feats = self.tfidf_svd.transform(texts)
        ling_feats = extract_linguistic_features(texts, embeddings=emb, episode_ids=ep_ids, segment_positions=rel_pos)
        x_text = np.hstack([emb, svd_feats, ling_feats]).astype(np.float32)

        # Always compute 40-d SciPy DSP audio descriptors for live vocal explanations & timing parity
        chunks: list[np.ndarray] = []
        aud_rows: list[np.ndarray] = []
        enriched_segs: list[dict[str, Any]] = []
        for s in segments:
            s_idx = max(0, int(float(s["start"]) * 16000))
            e_idx = min(len(wav), int(float(s["end"]) * 16000))
            chunk = wav[s_idx:e_idx] if e_idx > s_idx else np.zeros(4000, dtype=np.float32)
            chunks.append(chunk)
            wc = len(str(s.get("text", "")).split())
            af = extract_segment_audio_features(chunk, sr=16000, word_count=wc)
            aud_rows.append(af)
            seg_copy = dict(s)
            seg_copy.setdefault("episode_id", episode_id)
            seg_copy.setdefault("voiced_ratio", float(af[33]))  # voiced_ratio index
            seg_copy.setdefault("pause_ratio", float(af[36]))   # silence_ratio index
            enriched_segs.append(seg_copy)

        aud_raw = np.vstack(aud_rows).astype(np.float32)
        aud_rel = add_episode_relative_audio_features(aud_raw, ep_ids)

        if self.audio_backend == "hubert_prosody" and self.hubert_svd is not None:
            hub_raw = extract_live_hubert_mean(chunks, sr=16000, device=self.device)
            hub_proj = self.hubert_svd.transform(hub_raw)
            x_audio = assemble_rhapsody_audio_matrix(enriched_segs, hub_proj, episode_ids=ep_ids)
        else:
            spk_feats = extract_speaker_features(enriched_segs, episode_ids=ep_ids)
            x_audio = np.hstack([aud_raw, aud_rel, spk_feats]).astype(np.float32)

        x_emo = self.emo_extractor.predict_features(texts, embeddings=emb, device=self.device)
        x_full = np.hstack([x_text, x_audio, x_emo]).astype(np.float32)

        gate_weights_mat: np.ndarray | None = None
        if self.model_name == "multimodal_fusion_net" and self.fusion_net is not None and self.fusion_scaler is not None:
            xs = self.fusion_scaler.transform(x_full).astype(np.float32)
            t_dim = int(self.schema["text_dim"])
            a_dim = int(self.schema["audio_dim"])
            xt = torch.from_numpy(xs[:, :t_dim])
            xa = torch.from_numpy(xs[:, t_dim : t_dim + a_dim])
            xe = torch.from_numpy(xs[:, t_dim + a_dim :])
            with torch.no_grad():
                logits, gates = self.fusion_net(xt, xa, xe)
                raw_probs = torch.sigmoid(logits).numpy()
                gate_weights_mat = gates.numpy()
        else:
            est = self.bundle["estimator"]
            if hasattr(est, "predict_proba"):
                p = est.predict_proba(x_full)
                raw_probs = p[:, 1] if p.ndim == 2 else p
            else:
                raw_probs = np.zeros(len(segments), dtype=np.float32)

        cal_probs = self.calibrator.transform(np.asarray(raw_probs, dtype=np.float32))

        scored: list[dict[str, Any]] = []
        for idx, seg in enumerate(segments):
            rms_z = float(aud_rel[idx, 0])
            f0_z = float(aud_rel[idx, 1])
            emo_int = float(x_emo[idx, 10])
            ctx_sim = float(ling_feats[idx, 14])
            has_q = float(ling_feats[idx, 5]) > 0.5
            qa_sig = float(ling_feats[idx, 12]) > 0.5
            story_sig = float(ling_feats[idx, 10]) > 0.02
            spk_chg = bool(seg.get("is_speaker_change", False))
            has_speech_text = len(texts[idx]) > 5

            reasons: list[str] = []
            if has_speech_text and ctx_sim >= 0.45:
                reasons.append(f"core episode topic (sim {ctx_sim:.2f})")
            if qa_sig or has_q:
                reasons.append("question-answer exchange")
            if story_sig:
                reasons.append("storytelling markers")
            if spk_chg:
                reasons.append("speaker transition")
            if rms_z >= 0.75:
                reasons.append(f"elevated vocal energy (+{rms_z:.1f} SD)")
            if f0_z >= 0.75:
                reasons.append(f"expressive pitch lift (+{f0_z:.1f} SD)")
            if has_speech_text and emo_int >= 0.65:
                reasons.append(f"emotional emphasis ({emo_int:.2f})")
            if not reasons:
                reasons.append("balanced semantic & prosodic salience")

            modality_weights = None
            if gate_weights_mat is not None:
                tw, aw, ew = [float(v) for v in gate_weights_mat[idx]]
                modality_weights = {"text": round(tw, 3), "audio": round(aw, 3), "emotion": round(ew, 3)}
                reasons.append(f"gates Text {tw:.0%} / Audio {aw:.0%} / Emotion {ew:.0%}")

            lid = detect_language_and_codeswitch(texts[idx], whisper_lang=str(seg.get("language", "en")))
            out_seg = dict(seg)
            out_seg.update(
                {
                    "highlight_score": round(float(cal_probs[idx]), 4),
                    "raw_model_score": round(float(raw_probs[idx]), 4),
                    "is_predicted_highlight": bool(cal_probs[idx] >= self.threshold),
                    "context_centrality": round(ctx_sim, 4),
                    "emotional_intensity": round(emo_int, 4) if has_speech_text else 0.0,
                    "energy_zscore": round(rms_z, 3),
                    "pitch_zscore": round(f0_z, 3),
                    "modality_weights": modality_weights,
                    "language": lid["primary_lang"],
                    "is_code_switched": bool(lid["is_code_switched"]),
                    "explanation": "; ".join(reasons),
                    "model_used": self.model_name,
                }
            )
            scored.append(out_seg)
        return scored
