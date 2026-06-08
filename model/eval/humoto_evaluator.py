"""HUMOTO motion evaluator: contrastive encoder for two-object motion sequences.

Produces fixed-length embeddings suitable for FID / diversity / multimodality
metrics, following the same evaluation philosophy as the HOIDINI evaluator
(eval/action_rec.py, eval/evaluate_statistical_metrics.py).

Architecture
    Transformer encoder with sinusoidal positional encoding.
    Input:  (B, T, D) raw HUMOTO features
            [human_rot6d(378) | root_trans(3) | obj_slot_0(S) | obj_slot_1(S)]
    Output: (B, hidden_dim) motion embedding

Training
    InfoNCE contrastive loss on random temporal augmentations of the same
    sequence.  No action labels are required (HUMOTO does not have the 29-class
    GRAB action taxonomy).

Inference
    Use ``model.predict(x)`` to extract encoder embeddings (before the
    projection head).  These embeddings are used for FID / diversity /
    multimodality computation.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Feature-dimension lookup (mirrors train_our_evaluator.py conventions)
# ---------------------------------------------------------------------------

HUMOTO_SLOT_DIMS: Dict[int, int] = {9: 9, 12: 12, 18: 18}


def humoto_n_features(num_bones: int = 63, num_object_slots: int = 2,
                      object_slot_size: int = 9) -> int:
    """Return total feature dimensionality for HUMOTO multi-object sequences."""
    return num_bones * 6 + 3 + num_object_slots * object_slot_size


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class HumotoMotionEncoder(nn.Module):
    """Contrastive motion encoder for HUMOTO two-object sequences.

    Compatible with the HOIDINI evaluator interface:
    * ``forward(x)``  -> projected embedding (for contrastive training)
    * ``predict(x)``  -> (dummy_logits, embedding)  (for metric computation)
    """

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

        # Input projection
        self.input_proj = nn.Linear(n_features, hidden_dim)

        # Sinusoidal positional encoding (fixed, not learned)
        pe = torch.zeros(max_seq_len, hidden_dim)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2).float()
            * (-math.log(10000.0) / hidden_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_seq_len, D)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
        )

        # Projection head for contrastive training (discarded at eval time)
        self.projection_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim),
        )

    # -- core encoder --

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a motion sequence to a fixed-length embedding.

        Args:
            x: (B, T, n_features) — raw HUMOTO features.

        Returns:
            (B, hidden_dim) embedding.
        """
        x = self.input_proj(x)  # (B, T, hidden_dim)
        x = x + self.pe[:, : x.size(1), :]
        x = self.transformer_encoder(x)  # (B, T, hidden_dim)
        x = x.mean(dim=1)  # global average pooling over time
        return x

    # -- training interface --

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with projection head (contrastive training).

        Returns L2-normalised projections of shape (B, projection_dim).
        """
        h = self.encode(x)
        z = self.projection_head(h)
        z = F.normalize(z, dim=-1)
        return z

    # -- evaluation interface (compatible with HOIDINI metric functions) --

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract embedding for evaluation (no projection head).

        Returns:
            y_pred: dummy zeros tensor (no classifier — kept for API compat).
            embedding: (B, hidden_dim) scaled with tanh*0.1 (matches HOIDINI).
        """
        h = self.encode(x)
        embedding = torch.tanh(h) * 0.1
        dummy = torch.zeros(h.shape[0], 1, device=h.device)
        return dummy, embedding


# ---------------------------------------------------------------------------
# Contrastive loss
# ---------------------------------------------------------------------------

def info_nce_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Compute InfoNCE (NT-Xent) contrastive loss.

    Args:
        z1, z2: (B, D) L2-normalised embeddings of two augmented views.
        temperature: softmax temperature.

    Returns:
        Scalar loss.
    """
    batch_size = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)  # (2B, D)
    sim = torch.mm(z, z.t()) / temperature  # (2B, 2B)

    # Mask out self-similarity
    mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    sim.masked_fill_(mask, -1e9)

    # Labels: positive pair for z1[i] is z2[i] (at index B+i) and vice versa
    labels = torch.cat([
        torch.arange(batch_size, 2 * batch_size, device=z.device),
        torch.arange(0, batch_size, device=z.device),
    ])

    return F.cross_entropy(sim, labels)


# ---------------------------------------------------------------------------
# Contrastive dataset wrapper
# ---------------------------------------------------------------------------

class ContrastiveHumotoWrapper(Dataset):
    """Wraps a HumotoMultiObjDataset to return two random augmented views.

    Each call to ``__getitem__`` queries the underlying dataset twice for
    the same index, producing two different random temporal crops (because
    ``HumotoMultiObjDataset._select_window`` is stochastic when
    ``deterministic_overfit=False``).

    A small amount of Gaussian noise is added as a secondary augmentation to
    handle the edge case where a sequence is exactly ``seq_len`` long (both
    crops would be identical without noise).
    """

    def __init__(self, base_dataset, noise_std: float = 0.002) -> None:
        self.base = base_dataset
        self.noise_std = noise_std

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        item1 = self.base[idx]
        item2 = self.base[idx]
        f1 = item1["features"]
        f2 = item2["features"]
        if self.noise_std > 0:
            f1 = f1 + torch.randn_like(f1) * self.noise_std
            f2 = f2 + torch.randn_like(f2) * self.noise_std
        text = item1.get("text", "")
        return f1, f2, text


def contrastive_collate(batch):
    """Simple collate for ContrastiveHumotoWrapper."""
    f1 = torch.stack([b[0] for b in batch])
    f2 = torch.stack([b[1] for b in batch])
    texts = [b[2] for b in batch]
    return f1, f2, texts


# ---------------------------------------------------------------------------
# Feature statistics (for optional input normalisation inside evaluator)
# ---------------------------------------------------------------------------

def compute_feature_stats(
    dataset,
    max_samples: int = 5000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-feature mean and std from a HumotoMultiObjDataset.

    Returns:
        mean: (n_features,)
        std:  (n_features,)
    """
    features_list = []
    n = min(max_samples, len(dataset))
    for i in range(n):
        item = dataset[i]
        features_list.append(item["features"])  # (T, D)
    all_feats = torch.cat(features_list, dim=0)  # (N*T, D)
    mean = all_feats.mean(dim=0)
    std = all_feats.std(dim=0).clamp(min=1e-5)
    return mean, std


# ---------------------------------------------------------------------------
# Checkpoint save / load
# ---------------------------------------------------------------------------

def save_humoto_evaluator(
    model: HumotoMotionEncoder,
    save_dir: str,
    args: dict,
    feat_mean: Optional[torch.Tensor] = None,
    feat_std: Optional[torch.Tensor] = None,
) -> None:
    """Save evaluator checkpoint, args, and optional feature stats."""
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "best.pt"))
    with open(os.path.join(save_dir, "args.json"), "w") as f:
        json.dump(args, f, indent=4)
    if feat_mean is not None and feat_std is not None:
        torch.save(
            {"mean": feat_mean, "std": feat_std},
            os.path.join(save_dir, "feature_stats.pt"),
        )


def load_humoto_evaluator(
    checkpoint_dir: str,
    device: str = "cpu",
) -> Tuple[HumotoMotionEncoder, dict, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Load a trained HUMOTO evaluator from a checkpoint directory.

    Returns:
        model: loaded HumotoMotionEncoder in eval mode
        args:  training args dict
        feat_mean: (n_features,) or None
        feat_std:  (n_features,) or None
    """
    with open(os.path.join(checkpoint_dir, "args.json"), "r") as f:
        args = json.load(f)

    model = HumotoMotionEncoder(
        n_features=args["n_features"],
        hidden_dim=args.get("hidden_dim", 256),
        num_layers=args.get("num_layers", 4),
        nhead=args.get("nhead", 4),
        dim_feedforward=args.get("dim_feedforward", 512),
        projection_dim=args.get("projection_dim", 128),
    )
    state = torch.load(
        os.path.join(checkpoint_dir, "best.pt"),
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    feat_mean, feat_std = None, None
    stats_path = os.path.join(checkpoint_dir, "feature_stats.pt")
    if os.path.isfile(stats_path):
        stats = torch.load(stats_path, map_location=device, weights_only=True)
        feat_mean = stats["mean"]
        feat_std = stats["std"]

    return model, args, feat_mean, feat_std
