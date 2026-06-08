"""
BPS (Basis Point Set) object encoder for CPHOI.

Encodes each object point cloud by computing delta vectors from fixed canonical
basis points to the nearest surface point, then applying a small MLP.

Output interface matches ObjectPointwiseEncoder — same (B, K, out_dim) tensor —
but also returns the basis coordinates as points_xyz so the downstream
SpatialEncoding runs over canonical (fixed) positions rather than sampled cloud points.

Reference: Prokudin et al., "Efficient Learning on Point Clouds with Basis Point Sets"
"""
from typing import Tuple

import torch
import torch.nn as nn
import torch_geometric

from model.object_conditioning.object_encoder_pointwise import pyg_batch_to_torch_batch


class ObjectBPSEncoder(nn.Module):
    """
    BPS encoder: replaces PointNet2 with a fixed canonical basis + MLP.

    forward() returns (obj_emb, basis_xyz):
        obj_emb   : (B, n_bps_points, out_dim)
        basis_xyz : (B, n_bps_points, 3) — used downstream as points_xyz for SpatialEncoding
    """

    def __init__(
        self,
        out_dim: int,
        n_bps_points: int = 512,
        bps_radius: float = 0.3,
    ):
        """
        Args:
            out_dim      : output embedding dimension per basis point (should match latent_dim)
            n_bps_points : number of fixed basis points (K)
            bps_radius   : radius of the ball from which basis points are sampled (metres).
                           GRAB objects are centred and roughly 0.1–0.3 m across; 0.3 keeps
                           all basis points within the object's bounding region.
        """
        super().__init__()
        self.out_dim = out_dim
        self.n_bps_points = n_bps_points
        self.bps_radius = bps_radius

        # Fixed canonical basis — registered as a buffer so it moves with .to(device)
        basis = self._sample_ball(n_bps_points, bps_radius)  # (K, 3)
        self.register_buffer("basis", basis)

        # Feature encoder: per-basis [delta(3) | dist(1)] → out_dim
        self.mlp = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, out_dim),
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _sample_ball(n: int, radius: float, seed: int = 100) -> torch.Tensor:
        """Sample n points uniformly inside a ball of given radius.

        Uses a fixed seed (matching CoDA convention) so the basis is identical
        across all training runs and checkpoints.
        """
        rng = torch.Generator()
        rng.manual_seed(seed)
        collected: list[torch.Tensor] = []
        total = 0
        while total < n:
            cand = torch.rand(n * 4, 3, generator=rng) * 2 - 1  # uniform in [-1,1]^3
            inside = (cand ** 2).sum(-1) <= 1.0
            collected.append(cand[inside])
            total += int(inside.sum())
        return torch.cat(collected, dim=0)[:n] * radius  # (n, 3)

    # ------------------------------------------------------------------
    def forward(
        self, data: torch_geometric.data.Batch
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            data: PyG Batch — same format as consumed by ObjectPointwiseEncoder.
                  Requires data.pos (total_points, 3) and data.ptr.

        Returns:
            obj_emb   : (B, K, out_dim)  — per-basis-point embeddings
            basis_xyz : (B, K, 3)        — fixed basis positions (for SpatialEncoding)
        """
        # Dense representation: (B, N, 3) — strip normals if present
        points = pyg_batch_to_torch_batch(data, "pos")
        if points.shape[-1] == 6:
            points = points[..., :3]
        B = points.shape[0]

        # ── Object-local normalisation — must match _sample_points() ─────────────
        # _sample_points (humoto_dataset_multiobj.py) normalises with:
        #   center = mean of point positions  (NOT aabb midpoint)
        #   scale  = max L2 norm of centered points  (NOT max bbox extent)
        # Using a different normalisation here (e.g. AABB) shifts the BPS
        # centre away from the dataset's reference frame.  The model then
        # associates BPS features with the AABB midpoint, while free_trans
        # encodes the mean-centre position — a per-object bias that the model
        # must compensate for implicitly.  With a single object this is
        # manageable; with two objects that have *different* biases the model
        # cannot simultaneously compensate for both, causing training artifacts.
        center = points.mean(dim=1)                                    # (B, 3)
        pts_c  = points - center.unsqueeze(1)                          # (B, N, 3)
        scale  = pts_c.norm(dim=-1).max(dim=-1).values.clamp(min=1e-6)  # (B,)

        points_norm = pts_c / scale.view(B, 1, 1)  # (B, N, 3)

        # Basis lives in the same normalised unit-ball space
        basis = self.basis  # (K, 3)  — pre-sampled in [-radius, radius]^ball
        basis_exp = basis.unsqueeze(0).expand(B, -1, -1)  # (B, K, 3)

        # Pairwise L2 distances from each basis point to all cloud points: (B, K, N)
        dists = torch.cdist(basis_exp, points_norm)

        # Nearest-neighbour index in the cloud for each basis point
        nn_idx = dists.argmin(dim=-1)  # (B, K)
        nn_pts = points_norm[
            torch.arange(B, device=points.device).unsqueeze(1), nn_idx
        ]  # (B, K, 3)

        # BPS features: delta vector + scalar distance (all in normalised space)
        deltas = nn_pts - basis_exp                               # (B, K, 3)
        nn_dists = dists.min(dim=-1).values.unsqueeze(-1)         # (B, K, 1)

        feats = torch.cat([deltas, nn_dists], dim=-1)  # (B, K, 4)
        obj_emb = self.mlp(feats)                       # (B, K, out_dim)

        return obj_emb, basis_exp
