"""HUMOTO joints evaluator: joint motion-text encoder trained from scratch.

Uses FK global joint positions (not rotations) as the motion representation.
Both motion and text branches are trained end-to-end with symmetric InfoNCE; no
pretrained motion-only checkpoint is needed.

Feature vector per frame
------------------------
* Human  : 65 Mixamo joints × 3 (global XYZ, root-centred)  = 195 dims
* Objects: N_slots × 3 (world translation, root-centred)      = 3 / 6 dims
* Total  : 198 (1-obj) or 201 (2-obj)

Adapted for the Dex2HOI codebase.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Motion encoder
# ---------------------------------------------------------------------------

class HumotoJointsMotionEncoder(nn.Module):
    """Transformer motion encoder operating on FK joint positions."""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        nhead: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        projection_dim: int = 128,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.projection_dim = projection_dim

        self.input_proj = nn.Linear(n_features, hidden_dim)

        pe = torch.zeros(max_seq_len, hidden_dim)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.projection_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, n_features) → (B, hidden_dim) pooled representation."""
        x = self.input_proj(x)
        x = x + self.pe[:, : x.size(1), :]
        x = self.transformer_encoder(x)
        return x.mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encode(x)
        z = self.projection_head(h)
        return F.normalize(z, dim=-1)

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (dummy_logits, tanh_embedding) for FID/diversity pipeline."""
        h = self.encode(x)
        embedding = torch.tanh(h) * 0.1
        dummy = torch.zeros(h.shape[0], 1, device=h.device)
        return dummy, embedding


# ---------------------------------------------------------------------------
# Joint motion-text model
# ---------------------------------------------------------------------------

class HumotoJointsMotionTextEncoder(nn.Module):
    """Joint motion-text encoder trained from scratch with symmetric InfoNCE."""

    def __init__(
        self,
        motion_encoder: HumotoJointsMotionEncoder,
        clip_model_name: str = "ViT-B/32",
        shared_dim: int = 256,
        clip_dim: int = 512,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.motion_encoder = motion_encoder
        self.shared_dim = shared_dim
        self.hidden_dim = motion_encoder.hidden_dim

        import clip
        self.clip_model, _ = clip.load(clip_model_name, device=device, jit=False)
        self.clip_model.eval()
        for p in self.clip_model.parameters():
            p.requires_grad = False
        self.clip_dim = clip_dim

        self.text_projection = nn.Sequential(
            nn.Linear(clip_dim, shared_dim),
            nn.ReLU(),
            nn.Linear(shared_dim, shared_dim),
        )
        self.motion_text_projection = nn.Sequential(
            nn.Linear(self.hidden_dim, shared_dim),
            nn.ReLU(),
            nn.Linear(shared_dim, shared_dim),
        )

    @torch.no_grad()
    def encode_text_clip(self, texts: List[str]) -> torch.Tensor:
        import clip
        device = next(self.clip_model.parameters()).device
        tokens = clip.tokenize(texts, truncate=True).to(device)
        return self.clip_model.encode_text(tokens).float()

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        z = self.text_projection(self.encode_text_clip(texts))
        return F.normalize(z, dim=-1)

    def encode_motion(self, x: torch.Tensor) -> torch.Tensor:
        h = self.motion_encoder.encode(x)
        z = self.motion_text_projection(h)
        return F.normalize(z, dim=-1)

    def forward(
        self, motion: torch.Tensor, texts: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encode_motion(motion), self.encode_text(texts)


# ---------------------------------------------------------------------------
# Losses and metrics
# ---------------------------------------------------------------------------

def motion_text_info_nce_loss(
    z_motion: torch.Tensor,
    z_text: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    logits = torch.mm(z_motion, z_text.t()) / temperature
    labels = torch.arange(z_motion.shape[0], device=z_motion.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2


@torch.no_grad()
def compute_r_precision(
    motion_emb: torch.Tensor,
    text_emb: torch.Tensor,
    top_k: Tuple[int, ...] = (1, 2, 3),
    pool_size: int = 32,
    num_repeats: int = 3,
) -> Dict[str, float]:
    N = motion_emb.shape[0]
    effective_pool = min(pool_size, N)
    if effective_pool < max(top_k):
        return {f"R_precision_top_{k}": 0.0 for k in top_k}

    all_correct = {k: 0 for k in top_k}
    all_total = 0

    for _ in range(num_repeats):
        perm = torch.randperm(N)
        m = motion_emb[perm]
        t = text_emb[perm]
        for start in range(0, N - effective_pool + 1, effective_pool):
            mb = m[start : start + effective_pool]
            tb = t[start : start + effective_pool]
            sim = torch.mm(mb, tb.t())
            for i in range(sim.shape[0]):
                _, idx = sim[i].topk(min(max(top_k), effective_pool))
                for k in top_k:
                    if i in idx[:k]:
                        all_correct[k] += 1
                all_total += 1

    return {f"R_precision_top_{k}": all_correct[k] / max(all_total, 1) for k in top_k}


@torch.no_grad()
def compute_matching_score(motion_emb: torch.Tensor, text_emb: torch.Tensor) -> float:
    return torch.norm(motion_emb - text_emb, dim=-1).mean().item()


# ---------------------------------------------------------------------------
# Feature statistics
# ---------------------------------------------------------------------------

def compute_feature_stats(
    dataset, max_samples: int = 3000
) -> Tuple[torch.Tensor, torch.Tensor]:
    feats = []
    n = min(max_samples, len(dataset))
    for i in range(n):
        feats.append(dataset[i]["features"])
    all_f = torch.stack(feats)   # (n, T, D)
    all_f = all_f.reshape(-1, all_f.shape[-1])  # (n*T, D)
    mean = all_f.mean(0)
    std = all_f.std(0).clamp(min=0.01)
    return mean, std


# ---------------------------------------------------------------------------
# Checkpoint save / load
# ---------------------------------------------------------------------------

def save_joints_evaluator(
    model: HumotoJointsMotionTextEncoder,
    save_dir: str,
    args: dict,
    feat_mean: Optional[torch.Tensor] = None,
    feat_std: Optional[torch.Tensor] = None,
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    state = {
        "motion_encoder": model.motion_encoder.state_dict(),
        "text_projection": model.text_projection.state_dict(),
        "motion_text_projection": model.motion_text_projection.state_dict(),
    }
    torch.save(state, os.path.join(save_dir, "best.pt"))
    with open(os.path.join(save_dir, "args.json"), "w") as f:
        json.dump(args, f, indent=4)
    if feat_mean is not None and feat_std is not None:
        torch.save({"mean": feat_mean, "std": feat_std},
                   os.path.join(save_dir, "feature_stats.pt"))


def load_joints_evaluator(
    checkpoint_dir: str,
    device: str = "cpu",
) -> Tuple[HumotoJointsMotionTextEncoder,
           Optional[torch.Tensor], Optional[torch.Tensor]]:
    # Try humoto_eval.pt first, fall back to best.pt
    for ckpt_name in ("humoto_eval.pt", "best.pt"):
        ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
        if os.path.isfile(ckpt_path):
            break
    else:
        raise FileNotFoundError(f"No evaluator checkpoint found in {checkpoint_dir}")

    state = torch.load(ckpt_path, map_location=device, weights_only=True)

    me = state["motion_encoder"]
    n_features   = me["input_proj.weight"].shape[1]
    hidden_dim   = me["input_proj.weight"].shape[0]
    dim_ff       = me["transformer_encoder.layers.0.linear1.weight"].shape[0]
    projection_dim = me["projection_head.2.weight"].shape[0]
    num_layers   = sum(1 for k in me if k.startswith("transformer_encoder.layers.") and k.endswith(".norm1.weight"))
    nhead        = 4  # fixed architecture choice
    shared_dim   = state["text_projection"]["0.weight"].shape[0]
    clip_dim     = state["text_projection"]["0.weight"].shape[1]

    motion_enc = HumotoJointsMotionEncoder(
        n_features=n_features,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        nhead=nhead,
        dim_feedforward=dim_ff,
        projection_dim=projection_dim,
    )
    model = HumotoJointsMotionTextEncoder(
        motion_encoder=motion_enc,
        clip_model_name="ViT-B/32",
        shared_dim=shared_dim,
        clip_dim=clip_dim,
        device=device,
    )
    model.motion_encoder.load_state_dict(state["motion_encoder"])
    model.text_projection.load_state_dict(state["text_projection"])
    model.motion_text_projection.load_state_dict(state["motion_text_projection"])
    model.to(device)
    model.eval()

    feat_mean, feat_std = None, None
    stats_path = os.path.join(checkpoint_dir, "feature_stats.pt")
    if os.path.isfile(stats_path):
        stats = torch.load(stats_path, map_location=device, weights_only=True)
        feat_mean, feat_std = stats["mean"], stats["std"]

    return model, feat_mean, feat_std
