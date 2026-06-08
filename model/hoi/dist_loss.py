"""
dist_loss.py

Comprehensive training-time hand–object interaction loss for pretraining.

Operates entirely on joint positions and normalized object point clouds.

Three complementary, differentiable loss terms
──────────────────────────────────────────────
1. dist approach Loss  (distance-signature regression)
   ─ Per-anchor Huber regression: d_pred[anchor, t] → d_gt[anchor, t].
   ─ Gate: per-anchor soft-sigmoid, fires when that anchor is within `tau_approach` of the object.
   ─ Uses all hand joints (wrists + fingers) so the full hand geometry is supervised.
   ─ Teaches the model the complete distance landscape during approach and contact.

2. Contact Pull Loss  (SDF-based surface attraction, GT-gated)
   ─ Computes the signed distance of each predicted fingertip to the predicted object
     surface via the nearest-point normal: signed_dist = (h_pred − p_nearest) · n_nearest.
   ─ Gate: fires when d_gt < tau_contact (GT says the fingertip should be touching).
   ─ Penalises the outside component only: loss = gate · max(signed_dist, 0)².
   ─ Restricted to 10 fingertip joints (the contact-relevant subset).

3. Penetration Penalty  (normal-based soft depth penalty)
   ─ Detects when a fingertip joint has crossed into the object surface by checking the
     sign of  (fingertip − nearest_surface_point) · outward_normal.
   ─ Penalty = ReLU(−dot) + margin_guard: grows linearly with penetration depth.
 
"""
from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch as PyGBatch

from model.body_model_utils.geometry import rotation_6d_to_matrix


# ──────────────────────────────────────────────────────────────────────────────
# Public class
# ──────────────────────────────────────────────────────────────────────────────

class HandObjectDistLoss(nn.Module):
    """
    Comprehensive hand–object interaction loss for GRAB / HUMOTO training.

    Replaces the original DROGraspingLoss with three terms that are more
    informative, better-gated, and jointly enforce contact geometry:

        L = L_dist  +  lambda_pull * L_pull  +  lambda_pen * L_penetration

    Args:
        hand_joint_inds:   All hand joint indices in the 52-joint SMPL-X skeleton
                           (wrists + all finger joints, typically indices 20–51).
        fingertip_inds:    The 10 terminal finger joint indices (5 per hand).
                           Used for the pull and penetration terms.
        tau_approach:      Outer gate radius (m) for dist approach supervision.
                           Anchors beyond this distance are not supervised.
                           Default 0.15 m — broad enough to cover the approach phase.
        tau_contact:       Inner gate radius (m) for the contact pull term.
                           Only fires when the fingertip is truly at the surface.
                           Default 0.02 m (2 cm).
        gate_alpha:        Sigmoid sharpness shared by both gates.
                           Higher → more binary. Default 80.
        huber_delta:       Delta for the Huber loss in the dist term.
                           Should match the metric scale: 0.05 m is a good default
                           (quadratic below 5 cm, linear above).
        penetration_margin: Small positive offset (m) added to the depth estimate
                           before ReLU to give a buffer zone at the surface.
                           Default 0.005 m (5 mm).
        lambda_pull:       Weight of the contact pull term relative to dist.
        lambda_penetration: Weight of the penetration penalty relative to dist.
        lambda_obj_static: Weight for the no-contact object static loss.
                           Penalises predicted object translation and rotation
                           velocity in frames where GT says the hand is far
                           (d_gt_min > tau_approach). Default 0 (disabled).
    """

    def __init__(
        self,
        hand_joint_inds: List[int],
        fingertip_inds: List[int],
        tau_approach: float = 0.15,
        tau_contact: float = 0.02,
        gate_alpha: float = 80.0,
        huber_delta: float = 0.05,
        penetration_margin: float = 0.005,
        lambda_pull: float = 1.0,
        lambda_penetration: float = 0.5,
        lambda_obj_static: float = 0.0,
    ):
        super().__init__()

        assert hand_joint_inds, "hand_joint_inds must be non-empty"
        assert fingertip_inds, "fingertip_inds must be non-empty"

        self.register_buffer("hand_inds", torch.tensor(hand_joint_inds, dtype=torch.long))
        self.register_buffer("tip_inds",  torch.tensor(fingertip_inds,  dtype=torch.long))

        self.tau_approach        = tau_approach
        self.tau_contact         = tau_contact
        self.gate_alpha          = gate_alpha
        self.huber_delta         = huber_delta
        self.penetration_margin  = penetration_margin
        self.lambda_pull         = lambda_pull
        self.lambda_penetration  = lambda_penetration
        self.lambda_obj_static   = lambda_obj_static

    # ──────────────────────────────────────────────────────────────────────────
    # Static geometry helpers
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _decode_obj_pose(
        obj_pose: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decode a (..., 9) object pose slot → rotation matrix + translation.

        Layout: first 6 dims = 6D continuous rotation (Gram-Schmidt),
                last 3 dims = xyz world translation.

        Returns:
            rot:   (..., 3, 3) rotation matrices
            trans: (..., 3)    translations
        """
        rot6d  = obj_pose[..., :6]
        trans  = obj_pose[..., 6:9]
        leading = rot6d.shape[:-1]
        rot = rotation_6d_to_matrix(rot6d.reshape(-1, 6)).reshape(*leading, 3, 3)
        return rot, trans

    @staticmethod
    def _transform_obj_pts(
        pts_local:     torch.Tensor,   # (B, K, 3)  object points in local/canonical frame
        normals_local: torch.Tensor,   # (B, K, 3)  outward normals in local frame (unit)
        obj_rot:       torch.Tensor,   # (B, T, 3, 3)
        obj_trans:     torch.Tensor,   # (B, T, 3)
        scale,                         # float scalar OR (B,) per-sample tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Rotate and translate object points (and normals) from local to world space.

        Points:  p_world = R @ (p_local * scale) + t
        Normals: n_world = R @ n_local  (normals are direction vectors, no translation)

        scale can be a scalar float (broadcast over batch) or a (B,) tensor so that
        each sample uses its own metric denormalisation factor from _sample_points.

        Returns:
            pts_world:     (B, T, K, 3)
            normals_world: (B, T, K, 3) — unit vectors after rotation (R is orthogonal,
                           so unit normals remain unit)
        """
        if isinstance(scale, torch.Tensor):
            pts = pts_local * scale.to(pts_local.device).view(-1, 1, 1)  # (B, K, 3)
        else:
            pts    = pts_local    * scale                     # (B, K, 3)
        # R @ p: broadcast over T frames.
        # einsum "btij, bnj -> btni":  out[b,t,n,i] = Σ_j R[b,t,i,j] * p[b,n,j]
        pts_world     = torch.einsum("btij,bnj->btni", obj_rot, pts)     + obj_trans.unsqueeze(2)
        normals_world = torch.einsum("btij,bnj->btni", obj_rot, normals_local)
        return pts_world, normals_world

    @staticmethod
    def _nearest_point_info(
        hand_pts: torch.Tensor,   # (B, T, M, 3)
        obj_pts:  torch.Tensor,   # (B, T, K, 3)
        obj_nrms: torch.Tensor,   # (B, T, K, 3)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        For every hand anchor, find the nearest object surface point.

        Returns:
            distances:      (B, T, M)    Euclidean distance to nearest point
            nearest_pts:    (B, T, M, 3) world position of nearest surface point
            nearest_normals:(B, T, M, 3) outward normal at nearest surface point
        """
        B, T, M, _ = hand_pts.shape
        K = obj_pts.shape[2]

        # Flatten time into batch for cdist: (B*T, M, K)
        dist_mat = torch.cdist(
            hand_pts.reshape(B * T, M, 3),
            obj_pts .reshape(B * T, K, 3),
            p=2,
        )                                                     # (B*T, M, K)

        # Nearest index along the K dimension for each (b,t,m) triple
        nearest_idx = dist_mat.argmin(dim=-1)                 # (B*T, M)
        distances   = dist_mat.min(dim=-1).values             # (B*T, M)

        # Gather nearest point positions and normals
        # nearest_idx: (B*T, M) → expand to (B*T, M, 3) for gather
        idx_exp = nearest_idx.unsqueeze(-1).expand(-1, -1, 3) # (B*T, M, 3)
        obj_pts_flat  = obj_pts .reshape(B * T, K, 3)
        obj_nrms_flat = obj_nrms.reshape(B * T, K, 3)

        nearest_pts  = obj_pts_flat .gather(1, idx_exp)       # (B*T, M, 3)
        nearest_nrms = obj_nrms_flat.gather(1, idx_exp)       # (B*T, M, 3)

        return (
            distances   .reshape(B, T, M),
            nearest_pts .reshape(B, T, M, 3),
            nearest_nrms.reshape(B, T, M, 3),
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Gate helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _approach_gate(self, d_gt: torch.Tensor) -> torch.Tensor:
        """
        Per-anchor soft gate that fires when the GT distance is within tau_approach.

            gate[m, t] = sigmoid( alpha * (tau_approach - d_gt[m, t]) )

        Shape-preserving: output matches input shape (...).
        Near 1 when the anchor is within tau_approach of the object; near 0 when far.
        """
        return torch.sigmoid(self.gate_alpha * (self.tau_approach - d_gt))

    def _contact_gate(self, d_gt: torch.Tensor) -> torch.Tensor:
        """
        Tighter per-anchor gate that fires only during actual contact (d_gt < tau_contact).

            gate[m, t] = sigmoid( alpha * (tau_contact - d_gt[m, t]) )

        Used exclusively for the pull and penetration terms.
        """
        return torch.sigmoid(self.gate_alpha * (self.tau_contact - d_gt))

    # ──────────────────────────────────────────────────────────────────────────
    # Three loss terms
    # ──────────────────────────────────────────────────────────────────────────

    def _dist_approach_loss(
        self,
        d_pred:      torch.Tensor,  # (B, T, M)  predicted distances, WITH gradient
        d_gt:        torch.Tensor,  # (B, T, M)  GT distances, no_grad
        gate:        torch.Tensor,  # (B, T, M)  per-anchor approach gate, no_grad
        frame_valid: torch.Tensor,  # (B, T)     boolean valid-frame mask
    ) -> torch.Tensor:              # (B,)
        """
        Huber regression: teach the model to predict the GT distance landscape.

        For each hand anchor m at each frame t, when the anchor is within
        tau_approach of the object in the GT, regress d_pred toward d_gt:

            L_dist = Σ_{m,t} gate[m,t] · Huber(d_pred[m,t], d_gt[m,t])
                    ─────────────────────────────────────────────────────
                         Σ_{m,t} gate[m,t]          (normalised mean)

        The per-anchor gate (vs. the original frame-level gate) ensures each anchor
        is only supervised based on its own proximity to the object, not contaminated
        by a distant anchor accidentally triggering the gate.
        """
        # Huber(d_pred, d_gt) — element-wise, (B, T, M)
        huber = F.huber_loss(d_pred, d_gt, reduction="none", delta=self.huber_delta)

        # Apply frame validity: zero out invalid frames
        # frame_valid: (B, T) → (B, T, 1) for broadcasting over M anchors
        effective_gate = gate * frame_valid.unsqueeze(-1).to(gate.dtype)  # (B, T, M)

        # Weighted sum over (T, M), normalised by total gate weight
        numerator   = (huber * effective_gate).sum(dim=(1, 2))            # (B,)
        denominator = effective_gate.sum(dim=(1, 2)).clamp(min=1e-8)      # (B,)
        return numerator / denominator                                     # (B,)

    def _sdf_pull_loss(
        self,
        tips_world:      torch.Tensor,  # (B, T, F, 3) predicted fingertip positions, WITH gradient
        nearest_pts:     torch.Tensor,  # (B, T, F, 3) nearest predicted obj surface pts, detached
        nearest_normals: torch.Tensor,  # (B, T, F, 3) outward normals at nearest pts, detached
        d_gt_tips:       torch.Tensor,  # (B, T, F)    GT fingertip distances, no_grad
        frame_valid:     torch.Tensor,  # (B, T)
    ) -> torch.Tensor:                  # (B,)
        """
        SDF-based contact pull loss (GT-gated).

        For each fingertip, compute its signed distance to the predicted object surface
        using the nearest-point normal:

            signed_dist = (h_pred - p_nearest) · n_nearest
                > 0  →  fingertip is OUTSIDE the object  (pull toward surface)
                < 0  →  fingertip is INSIDE               (handled by _penetration_loss)

        The loss penalises the outside component only:

            L_pull = gate_contact(d_gt) · max(signed_dist, 0)²

        Gating by GT contact distance keeps the gradient informative: we only pull
        predicted fingertips toward the surface when the GT says they should be touching.
        """
        offset = tips_world - nearest_pts                                   # (B, T, F, 3)
        signed_dist = (offset * nearest_normals).sum(dim=-1)                # (B, T, F)
        pull = signed_dist.clamp(min=0).square()                            # (B, T, F)

        gate = self._contact_gate(d_gt_tips)                                # (B, T, F)
        effective_gate = gate * frame_valid.unsqueeze(-1).to(gate.dtype)    # (B, T, F)
        numerator   = (pull * effective_gate).sum(dim=(1, 2))               # (B,)
        denominator = effective_gate.sum(dim=(1, 2)).clamp(min=1e-8)        # (B,)
        return numerator / denominator                                       # (B,)

    def _penetration_loss(
        self,
        tips_world:     torch.Tensor,  # (B, T, F, 3) predicted fingertip positions, WITH gradient
        nearest_pts:    torch.Tensor,  # (B, T, F, 3) nearest obj surface points, no_grad
        nearest_normals:torch.Tensor,  # (B, T, F, 3) outward normals at nearest pts, no_grad
        gate:           torch.Tensor,  # (B, T, F)    contact gate (only near surface), no_grad
        frame_valid:    torch.Tensor,  # (B, T)
    ) -> torch.Tensor:                 # (B,)
        """
        Normal-based soft penetration penalty.

        For a fingertip at position h and the nearest object surface point p with
        outward normal n (pointing away from object interior):

            offset = h - p          (vector from surface to fingertip)
            depth  = -(offset · n)  (positive when fingertip is INSIDE the object)

        The penalty fires only when depth > -penetration_margin, i.e., when the
        fingertip has crossed slightly past the surface:

            pen[f,t] = ReLU( depth[f,t] + penetration_margin )

        Gated by the contact gate so we only penalise when the fingertip is already
        close to the object (avoids spurious gradients for distant frames).

        No SDF or mesh is needed — only the nearest-point normals from the point cloud.
        This is an *approximation*: it is exact for flat surfaces and good for smooth
        convex objects. For highly concave regions the nearest-point normal may point
        inward, but such cases are rare in GRAB grasps.
        """
        # offset from nearest surface point to fingertip (B, T, F, 3)
        offset = tips_world - nearest_pts

        # Signed depth: negative = outside, positive = inside the object
        # dot over last dim: (B, T, F)
        depth = -(offset * nearest_normals).sum(dim=-1)                   # (B, T, F)

        # Penalty: linear in penetration depth, zero outside
        pen = F.relu(depth + self.penetration_margin)                     # (B, T, F)

        effective_gate = gate * frame_valid.unsqueeze(-1).to(gate.dtype)  # (B, T, F)
        numerator   = (pen * effective_gate).sum(dim=(1, 2))              # (B,)
        denominator = effective_gate.sum(dim=(1, 2)).clamp(min=1e-8)      # (B,)
        return numerator / denominator                                     # (B,)

    # ──────────────────────────────────────────────────────────────────────────
    # Point-cloud extraction
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_pts_and_normals(
        obj_points: Any,
        B: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Convert an object point-cloud entry into (B, K, 3) position and normal tensors.

        Accepts:
          • torch.Tensor of shape (B, K, 3) or (K, 3)  — positions only
          • torch.Tensor of shape (B, K, 6) or (K, 6)  — first 3 cols = pos, last 3 = normals
          • PyGBatch / PyG Data with .pos and optionally .normal attributes

        Returns:
            pts:     (B, K, 3) point positions
            normals: (B, K, 3) outward unit normals, or None if unavailable
        """
        normals = None

        if isinstance(obj_points, torch.Tensor):
            pts = obj_points.to(device=device, dtype=dtype)
            if pts.shape[-1] == 6:
                pts, normals = pts[..., :3], pts[..., 3:6]
        elif hasattr(obj_points, "pos"):
            # PyGBatch: .pos is (B*K, 3) or (B*K, 6), split back to (B, K, ?) using ptr
            raw_pos = obj_points.pos
            if hasattr(obj_points, "ptr"):
                counts = (obj_points.ptr[1:] - obj_points.ptr[:-1]).tolist()
                pts = torch.stack(torch.split(raw_pos, counts, dim=0), dim=0)
                if hasattr(obj_points, "normal") and obj_points.normal is not None:
                    normals = torch.stack(
                        torch.split(obj_points.normal, counts, dim=0), dim=0
                    )
            else:
                pts = raw_pos.unsqueeze(0)
                if hasattr(obj_points, "normal") and obj_points.normal is not None:
                    normals = obj_points.normal.unsqueeze(0)
            # Handle case where pos was stored as (N, 6) pos+normals
            if pts.shape[-1] == 6:
                if normals is None:
                    normals = pts[..., 3:6]
                pts = pts[..., :3]
            pts = pts.to(device=device, dtype=dtype)
            if normals is not None:
                normals = normals.to(device=device, dtype=dtype)
        else:
            raise ValueError(f"Unsupported obj_points type: {type(obj_points)}")

        # Broadcast a single shared point cloud across the batch if needed
        if pts.ndim == 2:
            pts = pts.unsqueeze(0).expand(B, -1, -1)
            if normals is not None:
                normals = normals.unsqueeze(0).expand(B, -1, -1)

        if pts.shape[0] != B:
            raise ValueError(
                f"Point cloud batch size mismatch: expected {B}, got {pts.shape[0]}"
            )
        if pts.shape[-1] != 3:
            raise ValueError(f"Points must have xyz as last dim, got shape {pts.shape}")

        return pts, normals

    # ──────────────────────────────────────────────────────────────────────────
    # Public interface
    # ──────────────────────────────────────────────────────────────────────────

    def compute(
        self,
        pred_joints:          torch.Tensor,       # (B, T, J, 3) predicted joints, world space
        gt_joints:            torch.Tensor,        # (B, T, J, 3) GT joints, world space
        obj_pose_pred:        torch.Tensor,        # (B, T, S, 9) predicted object poses [rot6d|trans]
        obj_pose_gt:          torch.Tensor,        # (B, T, S, 9) GT object poses [rot6d|trans]
        obj_points_list:      List[Any],           # S entries → each convertible to (B, K, 3)
        obj_mask:             Optional[torch.Tensor],  # (B, S) bool, which slots are active
        frame_mask:           Optional[torch.Tensor],  # (B, 1, 1, T) or (B, T) frame validity
        object_point_scale:   Union[float, List[float]] = 1.0,
    ) -> dict:
        """
        Compute all three hand–object loss terms and return them as a dict.

        The total combined loss is:

            L_total[b] = L_dist[b]
                       + lambda_pull        * L_pull[b]
                       + lambda_penetration * L_pen[b]

        All returned values are (B,) tensors; the caller sums/weights them.

        Returns:
            {
                "dist":         (B,) dist approach loss
                "pull":        (B,) contact pull loss
                "penetration": (B,) penetration penalty
                "total":       (B,) weighted combination
            }
        """
        B, T, J, _ = pred_joints.shape
        device = pred_joints.device
        dtype  = pred_joints.dtype
        S      = obj_pose_pred.shape[2]

        zero = torch.zeros(B, device=device, dtype=dtype)

        # ── Resolve frame validity mask → (B, T) bool ──────────────────────
        if frame_mask is not None:
            # Accept (B, 1, 1, T) or (B, T) or any broadcastable shape
            fv = frame_mask.reshape(B, -1)[:, :T].bool()                  # (B, T)
        else:
            fv = torch.ones(B, T, dtype=torch.bool, device=device)        # (B, T)

        # ── Extract hand and fingertip joint positions ──────────────────────
        hand_inds = self.hand_inds.to(device)   # (M,)
        tip_inds  = self.tip_inds .to(device)   # (F,)

        # Predicted positions: gradients flow through both terms
        P_hand_pred = pred_joints[:, :, hand_inds, :]   # (B, T, M, 3)
        P_tips_pred = pred_joints[:, :, tip_inds,  :]   # (B, T, F, 3)

        # GT positions: no gradients needed
        with torch.no_grad():
            P_hand_gt = gt_joints[:, :, hand_inds, :]   # (B, T, M, 3)
            P_tips_gt = gt_joints[:, :, tip_inds,  :]   # (B, T, F, 3)

        # ── Accumulate over object slots ────────────────────────────────────
        loss_dist      = zero.clone()
        loss_pull     = zero.clone()
        loss_pen      = zero.clone()
        loss_static   = zero.clone()

        n_slots = min(S, len(obj_points_list))

        for slot_idx in range(n_slots):

            # Per-sample slot-active mask: (B,)
            if obj_mask is not None:
                slot_active = obj_mask[:, slot_idx].to(dtype)
                if slot_active.sum() < 0.5:
                    continue  # entire batch has no object in this slot — skip
            else:
                slot_active = torch.ones(B, device=device, dtype=dtype)

            # ── Object point cloud → (B, K, 3) positions + normals ─────────
            pts_local, normals_local = self._extract_pts_and_normals(
                obj_points_list[slot_idx], B, device, dtype
            )

            # Fall back to zero normals if not available (penetration term inactive)
            if normals_local is None:
                normals_local = torch.zeros_like(pts_local)

            # Normalise normals (SamplePoints should already give unit normals,
            # but apply small-eps normalisation for safety)
            nrm_len = normals_local.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            normals_local = normals_local / nrm_len                       # (B, K, 3)

            # ── Decode object pose for this slot ───────────────────────────
            pose_pred = obj_pose_pred[:, :, slot_idx, :]    # (B, T, 9)
            pose_gt   = obj_pose_gt  [:, :, slot_idx, :]    # (B, T, 9)

            rot_pred, trans_pred = self._decode_obj_pose(pose_pred)       # (B,T,3,3), (B,T,3)
            rot_gt,   trans_gt   = self._decode_obj_pose(pose_gt)

            # Resolve per-slot scale: float scalar or (B,) tensor for per-sample metric scale.
            if isinstance(object_point_scale, (list, tuple)):
                slot_scale = object_point_scale[slot_idx] if slot_idx < len(object_point_scale) else 1.0
            else:
                slot_scale = object_point_scale
            # Coerce plain Python numerics to float but leave tensors as-is.
            if not isinstance(slot_scale, torch.Tensor):
                slot_scale = float(slot_scale)

            # ── Transform point cloud to world space (pred and GT) ──────────
            # Predicted object points: gradients flow through rot_pred, trans_pred
            P_O_pred, N_O_pred = self._transform_obj_pts(
                pts_local, normals_local, rot_pred, trans_pred, slot_scale
            )                                                               # (B, T, K, 3)

            # GT object points: computed under no_grad
            with torch.no_grad():
                P_O_gt, N_O_gt = self._transform_obj_pts(
                    pts_local, normals_local, rot_gt, trans_gt, slot_scale
                )

            # ── GT nearest-point info (no gradient) ────────────────────────
            with torch.no_grad():
                # All hand anchors — for dist gate
                d_gt_hand, _, _ = self._nearest_point_info(
                    P_hand_gt, P_O_gt, N_O_gt
                )                                                           # (B, T, M)

                # Fingertips only — for pull/penetration gates
                d_gt_tips, near_pts_gt, near_nrms_gt = self._nearest_point_info(
                    P_tips_gt, P_O_gt, N_O_gt
                )                                                           # (B, T, F)

                # Gates (per-anchor, not frame-level)
                gate_approach = self._approach_gate(d_gt_hand)             # (B, T, M)
                gate_contact  = self._contact_gate (d_gt_tips)             # (B, T, F)

                # Incorporate slot-active mask into both gates
                # slot_active: (B,) → (B, 1, 1) for broadcasting
                sa = slot_active[:, None, None]
                gate_approach = gate_approach * sa
                gate_contact  = gate_contact  * sa

            # ── Predicted distances (WITH gradient) ─────────────────────────
            # All hand joints → for dist.
            # Object points are detached so dist approach gradients flow only to
            # the hand joints, not to the predicted object pose. This prevents the
            # object from being pulled toward the hand before contact occurs.
            d_pred_hand, _, _ = self._nearest_point_info(
                P_hand_pred, P_O_pred.detach(), N_O_pred.detach()
            )                                                               # (B, T, M)

            # Fingertips → for pull and penetration
            d_pred_tips, near_pts_pred, near_nrms_pred = self._nearest_point_info(
                P_tips_pred, P_O_pred, N_O_pred
            )                                                               # (B, T, F)

            # ── 1. dist approach loss ────────────────────────────────────────
            slot_dist = self._dist_approach_loss(
                d_pred_hand, d_gt_hand.detach(), gate_approach, fv
            )                                                               # (B,)

            # ── 2. SDF-based contact pull loss (GT-gated) ──────────────────
            slot_pull = self._sdf_pull_loss(
                P_tips_pred, near_pts_pred.detach(), near_nrms_pred.detach(),
                d_gt_tips.detach(), fv
            )                                                               # (B,)

            # ── 3. Penetration penalty ──────────────────────────────────────
            # Gate penetration on predicted distance (not GT) so that fingertips
            # predicted inside the object are penalised even when GT says the hand
            # is far away.  We use tau_approach as the gate radius so the penalty
            # fires broadly whenever the predicted tip is near the predicted surface.
            with torch.no_grad():
                gate_pen = torch.sigmoid(
                    self.gate_alpha * (self.tau_approach - d_pred_tips.detach())
                ) * sa
            slot_pen = self._penetration_loss(
                P_tips_pred, near_pts_pred.detach(), near_nrms_pred.detach(),
                gate_pen, fv
            )                                                               # (B,)

            loss_dist      = loss_dist      + slot_dist
            loss_pull     = loss_pull     + slot_pull
            loss_pen      = loss_pen      + slot_pen

            # ── 4. No-contact object static loss ───────────────────────────
            # Penalise predicted object velocity in frames where GT says the
            # hand is far away (d_gt_min > tau_approach).  Prevents the object
            # from drifting before any contact occurs.
            if self.lambda_obj_static > 0 and T > 1:
                with torch.no_grad():
                    # Per-frame minimum GT distance over all hand anchors: (B, T)
                    d_gt_min = d_gt_hand.min(dim=-1).values
                    # No-contact gate: ≈1 when hand is far, ≈0 when approaching
                    no_contact = torch.sigmoid(
                        self.gate_alpha * (d_gt_min - self.tau_approach)
                    ) * sa.squeeze(-1)                                      # (B, T)
                    # Average gate at consecutive frame pairs: (B, T-1)
                    gate_static = (no_contact[:, :-1] + no_contact[:, 1:]) * 0.5

                # Translation velocity magnitude: (B, T-1)
                obj_trans_vel = (trans_pred[:, 1:] - trans_pred[:, :-1]).norm(dim=-1)

                # Rotation velocity magnitude (Frobenius ΔR): (B, T-1)
                dR = rot_pred[:, 1:] - rot_pred[:, :-1]                    # (B, T-1, 3, 3)
                obj_rot_vel = dR.pow(2).sum(dim=(-2, -1))                   # (B, T-1)

                static_penalty = ((obj_trans_vel + obj_rot_vel) * gate_static)
                # mask invalid frames
                fv_pairs = (fv[:, :-1] * fv[:, 1:]).float()
                denom = (gate_static * fv_pairs).sum(dim=1).clamp(min=1e-8)
                loss_static = loss_static + (static_penalty * fv_pairs).sum(dim=1) / denom

        # ── Combine ─────────────────────────────────────────────────────────
        total = (
            loss_dist
            + self.lambda_pull        * loss_pull
            + self.lambda_penetration * loss_pen
            + self.lambda_obj_static  * loss_static
        )

        return {
            "dist":         loss_dist,
            "pull":        loss_pull,
            "penetration": loss_pen,
            "obj_static":  loss_static,
            "total":       total,
        }
