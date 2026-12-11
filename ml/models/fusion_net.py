"""PyTorch Multimodal Gated Fusion Network for highlight probability prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


class MultimodalGatedFusionNet(nn.Module):
    """Separate Text, Audio, and Emotion/Speaker towers fused via learned modality gates."""

    def __init__(
        self,
        text_dim: int,
        audio_dim: int,
        emotion_dim: int,
        hidden_dim: int = 192,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.text_tower = nn.Sequential(
            nn.LayerNorm(max(text_dim, 1)),
            nn.Linear(max(text_dim, 1), hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.audio_tower = nn.Sequential(
            nn.LayerNorm(max(audio_dim, 1)),
            nn.Linear(max(audio_dim, 1), hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.emo_tower = nn.Sequential(
            nn.LayerNorm(max(emotion_dim, 1)),
            nn.Linear(max(emotion_dim, 1), hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x_text: torch.Tensor,
        x_audio: torch.Tensor,
        x_emo: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_text = self.text_tower(x_text)
        h_audio = self.audio_tower(x_audio)
        h_emo = self.emo_tower(x_emo)

        concat = torch.cat([h_text, h_audio, h_emo], dim=-1)
        weights = torch.softmax(self.gate(concat), dim=-1)  # (B, 3)
        fused = (
            weights[:, 0:1] * h_text
            + weights[:, 1:2] * h_audio
            + weights[:, 2:3] * h_emo
        )
        mean_ctx = (h_text + h_audio + h_emo) / 3.0
        logits = self.head(torch.cat([fused, mean_ctx], dim=-1)).squeeze(-1)
        return logits, weights


class FusionHighlightModel:
    """Trainable wrapper managing scaling, BCE pos_weight, early stopping, and inference."""

    def __init__(
        self,
        text_dim: int,
        audio_dim: int,
        emotion_dim: int,
        cfg: dict[str, Any],
        device: str = "cpu",
    ) -> None:
        self.text_dim = text_dim
        self.audio_dim = audio_dim
        self.emotion_dim = emotion_dim
        self.cfg = cfg
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.scaler = StandardScaler()
        self.net = MultimodalGatedFusionNet(
            text_dim=text_dim,
            audio_dim=audio_dim,
            emotion_dim=emotion_dim,
            hidden_dim=int(cfg.get("hidden_dim", 192)),
            dropout=float(cfg.get("dropout", 0.3)),
        ).to(self.device)
        self.best_val_pr_auc = 0.0

    def _split_modalities(self, x_scaled: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t_end = self.text_dim
        a_end = t_end + self.audio_dim
        xt = torch.from_numpy(x_scaled[:, :t_end]).float()
        xa = torch.from_numpy(x_scaled[:, t_end:a_end]).float()
        xe = torch.from_numpy(x_scaled[:, a_end:]).float()
        return xt, xa, xe

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "FusionHighlightModel":
        torch.manual_seed(42)
        x_tr_s = self.scaler.fit_transform(x_train).astype(np.float32)
        x_va_s = self.scaler.transform(x_val).astype(np.float32)

        xt, xa, xe = self._split_modalities(x_tr_s)
        yt = torch.from_numpy(y_train.astype(np.float32))
        ds = TensorDataset(xt, xa, xe, yt)
        loader = DataLoader(ds, batch_size=int(self.cfg.get("batch_size", 256)), shuffle=True)

        n_pos = max(float(np.sum(y_train == 1)), 1.0)
        n_neg = max(float(np.sum(y_train == 0)), 1.0)
        pos_weight = torch.tensor([min(n_neg / n_pos, 15.0)], dtype=torch.float32, device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=float(self.cfg.get("lr", 1e-3)),
            weight_decay=float(self.cfg.get("weight_decay", 1e-4)),
        )

        best_state: dict[str, torch.Tensor] | None = None
        best_pr = -1.0
        patience = int(self.cfg.get("patience", 5))
        no_improve = 0

        for _epoch in range(int(self.cfg.get("epochs", 20))):
            self.net.train()
            for bt, ba, be, by in loader:
                bt, ba, be, by = bt.to(self.device), ba.to(self.device), be.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                logits, _ = self.net(bt, ba, be)
                loss = criterion(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()

            val_probs = self._predict_scaled(x_va_s)
            val_pr = float(average_precision_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.0
            if val_pr > best_pr:
                best_pr = val_pr
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_val_pr_auc = best_pr
        return self

    def _predict_scaled(self, x_scaled: np.ndarray) -> np.ndarray:
        self.net.eval()
        xt, xa, xe = self._split_modalities(x_scaled)
        probs: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(x_scaled), 512):
                logits, _ = self.net(
                    xt[i : i + 512].to(self.device),
                    xa[i : i + 512].to(self.device),
                    xe[i : i + 512].to(self.device),
                )
                probs.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(probs).astype(np.float32) if probs else np.zeros(0, dtype=np.float32)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_s = self.scaler.transform(x).astype(np.float32)
        return self._predict_scaled(x_s)

    def predict_modality_weights(self, x: np.ndarray) -> np.ndarray:
        """Return average learned [text, audio, emotion] gate weights for interpretability."""
        self.net.eval()
        x_s = self.scaler.transform(x).astype(np.float32)
        xt, xa, xe = self._split_modalities(x_s)
        with torch.no_grad():
            _, w = self.net(xt.to(self.device), xa.to(self.device), xe.to(self.device))
            return w.cpu().numpy()
