"""HUMOTO motion-text evaluator: extends the motion-only contrastive encoder
with a frozen CLIP text encoder + projection for computing R-Precision and
MM-dist metrics.

Architecture:
    Motion branch : HumotoMotionEncoder.encode() → Linear(256→256) → L2-norm
    Text branch   : frozen CLIP ViT-B/32.encode_text() → Linear(512→256) → L2-norm
    
    Both branches are trained with symmetric InfoNCE loss to align motion and
    text embeddings in a shared 256-dim space.

Training Strategy:
    - Load pretrained motion encoder weights (from contrastive-only checkpoint)
    - Freeze CLIP, train text_projection + motion_text_projection
    - Optionally fine-tune motion encoder with small LR
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import clip
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.eval.humoto_evaluator import HumotoMotionEncoder


class HumotoMotionTextEncoder(nn.Module):
    """Joint motion-text encoder for R-Precision and MM-dist computation.

    Wraps a HumotoMotionEncoder (motion branch) and a frozen CLIP text encoder
    (text branch), adding projection heads to map both into a shared space.
    """

    def __init__(
        self,
        motion_encoder: HumotoMotionEncoder,
        clip_model_name: str = "ViT-B/32",
        shared_dim: int = 256,
        clip_dim: int = 512,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.motion_encoder = motion_encoder
        self.shared_dim = shared_dim
        self.hidden_dim = motion_encoder.hidden_dim

        # Frozen CLIP text encoder
        self.clip_model, _ = clip.load(clip_model_name, device=device, jit=False)
        self.clip_model.eval()
        for param in self.clip_model.parameters():
            param.requires_grad = False
        self.clip_dim = clip_dim

        # Text projection: CLIP features → shared space
        self.text_projection = nn.Sequential(
            nn.Linear(clip_dim, shared_dim),
            nn.ReLU(),
            nn.Linear(shared_dim, shared_dim),
        )

        # Motion projection: encoder hidden → shared space
        self.motion_text_projection = nn.Sequential(
            nn.Linear(self.hidden_dim, shared_dim),
            nn.ReLU(),
            nn.Linear(shared_dim, shared_dim),
        )

    @torch.no_grad()
    def encode_text_clip(self, texts: List[str]) -> torch.Tensor:
        """Encode text strings with frozen CLIP.

        Args:
            texts: list of N text strings

        Returns:
            (N, clip_dim) CLIP text features (float32)
        """
        device = next(self.clip_model.parameters()).device
        tokens = clip.tokenize(texts, truncate=True).to(device)
        feats = self.clip_model.encode_text(tokens)  # (N, clip_dim)
        return feats.float()

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """Encode text strings and project to shared space.

        Returns:
            (N, shared_dim) L2-normalised text embeddings
        """
        clip_feats = self.encode_text_clip(texts)
        z = self.text_projection(clip_feats)
        z = F.normalize(z, dim=-1)
        return z

    def encode_motion(self, x: torch.Tensor) -> torch.Tensor:
        """Encode motion features and project to shared space.

        Args:
            x: (B, T, n_features) motion features

        Returns:
            (B, shared_dim) L2-normalised motion embeddings
        """
        h = self.motion_encoder.encode(x)  # (B, hidden_dim)
        z = self.motion_text_projection(h)
        z = F.normalize(z, dim=-1)
        return z

    def forward(
        self, motion: torch.Tensor, texts: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for training.

        Returns:
            z_motion: (B, shared_dim) L2-normalised motion embeddings
            z_text:   (B, shared_dim) L2-normalised text embeddings
        """
        z_motion = self.encode_motion(motion)
        z_text = self.encode_text(texts)
        return z_motion, z_text


def motion_text_info_nce_loss(
    z_motion: torch.Tensor,
    z_text: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Symmetric InfoNCE loss between motion and text embeddings.

    Each motion[i] is the positive for text[i] and vice versa.
    """
    # motion→text direction
    logits_m2t = torch.mm(z_motion, z_text.t()) / temperature  # (B, B)
    labels = torch.arange(z_motion.shape[0], device=z_motion.device)
    loss_m2t = F.cross_entropy(logits_m2t, labels)

    # text→motion direction
    logits_t2m = logits_m2t.t()
    loss_t2m = F.cross_entropy(logits_t2m, labels)

    return (loss_m2t + loss_t2m) / 2


# ---------------------------------------------------------------------------
# R-Precision & MM-dist computation
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_r_precision(
    motion_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    top_k: Tuple[int, ...] = (1, 2, 3),
    pool_size: int = 32,
    num_repeats: int = 3,
) -> Dict[str, float]:
    """Compute R-Precision (top-1/2/3) for motion-text matching.

    For each motion, we form a candidate pool of 1 matching text + (pool_size-1)
    randomly sampled mismatched texts. We rank by cosine similarity and check
    if the correct text is in the top-k.

    Following the T2M/MDM convention: pool_size=32 (1 positive + 31 negatives).
    If N < pool_size, we use pool_size = N.
    Repeats the evaluation num_repeats times with different shuffles and averages.

    Args:
        motion_embeddings: (N, D) L2-normalised motion embeddings
        text_embeddings:   (N, D) L2-normalised text embeddings
        top_k: tuple of k values for top-k accuracy
        pool_size: number of candidates per query (1 pos + rest neg)
        num_repeats: number of evaluation repeats to average over

    Returns:
        dict with 'R_precision_top_1', 'R_precision_top_2', 'R_precision_top_3'
    """
    N = motion_embeddings.shape[0]
    assert N == text_embeddings.shape[0]

    # Adapt pool size to dataset
    effective_pool = min(pool_size, N)
    if effective_pool < max(top_k):
        return {f"R_precision_top_{k}": 0.0 for k in top_k}

    all_correct = {k: 0 for k in top_k}
    all_total = 0

    for _ in range(num_repeats):
        perm = torch.randperm(N)
        m_emb = motion_embeddings[perm]
        t_emb = text_embeddings[perm]

        for start in range(0, N - effective_pool + 1, effective_pool):
            end = start + effective_pool
            m_batch = m_emb[start:end]  # (ps, D)
            t_batch = t_emb[start:end]  # (ps, D)

            sim = torch.mm(m_batch, t_batch.t())  # (ps, ps)

            for i in range(sim.shape[0]):
                row = sim[i]
                _, topk_idx = row.topk(min(max(top_k), effective_pool))
                for k in top_k:
                    if i in topk_idx[:k]:
                        all_correct[k] += 1
                all_total += 1

    results = {}
    for k in top_k:
        results[f"R_precision_top_{k}"] = all_correct[k] / max(all_total, 1)
    return results


@torch.no_grad()
def compute_matching_score(
    motion_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
) -> float:
    """Compute MM-dist: mean Euclidean distance between matching pairs.

    Lower is better — means motion and text are well aligned.
    """
    # Both should be L2-normalised, so euclidean dist = sqrt(2 - 2*cos_sim)
    dists = torch.norm(motion_embeddings - text_embeddings, dim=-1)  # (N,)
    return dists.mean().item()


# ---------------------------------------------------------------------------
# Checkpoint management
# ---------------------------------------------------------------------------

def save_motion_text_evaluator(
    model: HumotoMotionTextEncoder,
    save_dir: str,
    args: dict,
    feat_mean: Optional[torch.Tensor] = None,
    feat_std: Optional[torch.Tensor] = None,
) -> None:
    """Save motion-text evaluator checkpoint."""
    os.makedirs(save_dir, exist_ok=True)

    # Save only trainable parameters (motion encoder + projections)
    state = {
        "motion_encoder": model.motion_encoder.state_dict(),
        "text_projection": model.text_projection.state_dict(),
        "motion_text_projection": model.motion_text_projection.state_dict(),
    }
    torch.save(state, os.path.join(save_dir, "best.pt"))

    with open(os.path.join(save_dir, "args.json"), "w") as f:
        json.dump(args, f, indent=4)

    if feat_mean is not None and feat_std is not None:
        torch.save(
            {"mean": feat_mean, "std": feat_std},
            os.path.join(save_dir, "feature_stats.pt"),
        )


def load_motion_text_evaluator(
    checkpoint_dir: str,
    device: str = "cpu",
) -> Tuple[HumotoMotionTextEncoder, dict, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Load a trained motion-text evaluator."""
    with open(os.path.join(checkpoint_dir, "args.json"), "r") as f:
        args = json.load(f)

    # Build motion encoder
    motion_enc = HumotoMotionEncoder(
        n_features=args["n_features"],
        hidden_dim=args.get("hidden_dim", 256),
        num_layers=args.get("num_layers", 4),
        nhead=args.get("nhead", 4),
        dim_feedforward=args.get("dim_feedforward", 512),
        projection_dim=args.get("projection_dim", 128),
    )

    # Build full model
    model = HumotoMotionTextEncoder(
        motion_encoder=motion_enc,
        clip_model_name=args.get("clip_model", "ViT-B/32"),
        shared_dim=args.get("shared_dim", 256),
        clip_dim=args.get("clip_dim", 512),
        device=device,
    )

    # Load checkpoint
    state = torch.load(
        os.path.join(checkpoint_dir, "best.pt"),
        map_location=device,
        weights_only=True,
    )
    model.motion_encoder.load_state_dict(state["motion_encoder"])
    model.text_projection.load_state_dict(state["text_projection"])
    model.motion_text_projection.load_state_dict(state["motion_text_projection"])
    model.to(device)
    model.eval()

    # Feature stats
    feat_mean, feat_std = None, None
    stats_path = os.path.join(checkpoint_dir, "feature_stats.pt")
    if os.path.isfile(stats_path):
        stats = torch.load(stats_path, map_location=device, weights_only=True)
        feat_mean = stats["mean"]
        feat_std = stats["std"]

    return model, args, feat_mean, feat_std
