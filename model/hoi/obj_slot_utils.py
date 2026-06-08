"""
obj_slot_utils.py — Centralized object slot decode/encode helpers.

Supports three object slot representations:
  - **9D (legacy)**:  [rot6d(6) | trans_global(3)]
  - **18D (wrist-mixture)**: [rot6d(6) | rel_left(3) | rel_right(3) | free_trans(3) | weight_logits(3)]

For 18D the world translation is computed as:
    T_world = w_l * (p_wrist_L + R_wrist_L @ rel_left)
            + w_r * (p_wrist_R + R_wrist_R @ rel_right)
            + w_f * free_trans
where (w_l, w_r, w_f) = softmax(weight_logits).

The rotation (dims 0:6) is always 6D continuous global rotation, identical in both modes.

All helpers are pure functions — no state, no nn.Module. Import and call from
any wrapper / loss / inference script.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from model.body_model_utils.geometry import rotation_6d_to_matrix


# ─── Layout constants ──────────────────────────────────────────────────────────

SLOT9_SIZE = 9
SLOT18_SIZE = 18

# 18D offsets (all relative to slot start)
_ROT6D_START = 0
_ROT6D_END   = 6
_REL_LEFT_START  = 6
_REL_LEFT_END    = 9
_REL_RIGHT_START = 9
_REL_RIGHT_END   = 12
_FREE_TRANS_START = 12
_FREE_TRANS_END   = 15
_WEIGHT_LOGITS_START = 15
_WEIGHT_LOGITS_END   = 18


# ─── Core decode ───────────────────────────────────────────────────────────────

def decode_obj_rotation(obj_pose: torch.Tensor) -> torch.Tensor:
    """Extract rotation matrices from any slot size.

    Args:
        obj_pose: (..., D) with D >= 6.  First 6 dims = 6D rotation.

    Returns:
        rot: (..., 3, 3)
    """
    rot6d = obj_pose[..., :6]
    leading = rot6d.shape[:-1]
    return rotation_6d_to_matrix(rot6d.reshape(-1, 6)).reshape(*leading, 3, 3)


def decode_obj_translation_9d(obj_pose: torch.Tensor) -> torch.Tensor:
    """Legacy 9D path: translation is dims 6:9.

    Args:
        obj_pose: (..., 9)

    Returns:
        trans: (..., 3)
    """
    return obj_pose[..., 6:9]


def decode_obj_weight_logits_18d(obj_pose: torch.Tensor) -> torch.Tensor:
    """Extract raw weight logits from 18D slot.

    Args:
        obj_pose: (..., 18)

    Returns:
        logits: (..., 3)  — [w_left, w_right, w_free] before softmax
    """
    return obj_pose[..., _WEIGHT_LOGITS_START:_WEIGHT_LOGITS_END]


def decode_obj_weights_18d(obj_pose: torch.Tensor) -> torch.Tensor:
    """Extract softmax-normalized weights from 18D slot.

    Args:
        obj_pose: (..., 18)

    Returns:
        weights: (..., 3)  — (w_left, w_right, w_free), sums to 1.
    """
    logits = decode_obj_weight_logits_18d(obj_pose)
    return F.softmax(logits, dim=-1)


def decode_obj_branches_18d(obj_pose: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract the three translation branches from 18D slot.

    Args:
        obj_pose: (..., 18)

    Returns:
        rel_left:   (..., 3)  offset in left-wrist frame
        rel_right:  (..., 3)  offset in right-wrist frame
        free_trans:  (..., 3)  free global translation
    """
    return (
        obj_pose[..., _REL_LEFT_START:_REL_LEFT_END],
        obj_pose[..., _REL_RIGHT_START:_REL_RIGHT_END],
        obj_pose[..., _FREE_TRANS_START:_FREE_TRANS_END],
    )


def decode_obj_translation_18d(
    obj_pose: torch.Tensor,
    wrist_pos_left: torch.Tensor,
    wrist_rot_left: torch.Tensor,
    wrist_pos_right: torch.Tensor,
    wrist_rot_right: torch.Tensor,
) -> torch.Tensor:
    """Decode world translation from 18D wrist-mixture slot.

    Args:
        obj_pose:         (..., 18)
        wrist_pos_left:   (..., 3)  left wrist world position
        wrist_rot_left:   (..., 3, 3) left wrist world rotation
        wrist_pos_right:  (..., 3)  right wrist world position
        wrist_rot_right:  (..., 3, 3) right wrist world rotation

    Returns:
        trans_world: (..., 3)
    """
    rel_left, rel_right, free_trans = decode_obj_branches_18d(obj_pose)
    weights = decode_obj_weights_18d(obj_pose)  # (..., 3)
    w_l = weights[..., 0:1]  # (..., 1)
    w_r = weights[..., 1:2]
    w_f = weights[..., 2:3]

    # Wrist-anchored candidates: p_wrist + R_wrist @ rel_offset
    cand_left  = wrist_pos_left  + torch.einsum("...ij,...j->...i", wrist_rot_left,  rel_left)
    cand_right = wrist_pos_right + torch.einsum("...ij,...j->...i", wrist_rot_right, rel_right)

    # Convex combination
    return w_l * cand_left + w_r * cand_right + w_f * free_trans


def decode_obj_translation(
    obj_pose: torch.Tensor,
    slot_size: int,
    wrist_pos_left: Optional[torch.Tensor] = None,
    wrist_rot_left: Optional[torch.Tensor] = None,
    wrist_pos_right: Optional[torch.Tensor] = None,
    wrist_rot_right: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unified translation decode — dispatches by slot size.

    For slot_size == 9: returns obj_pose[..., 6:9].
    For slot_size == 18: requires wrist transforms, returns mixture decode.
    Other sizes: falls back to last 3 dims.

    Args:
        obj_pose:  (..., slot_size)
        slot_size: 9 or 18
        wrist_pos_left, wrist_rot_left, wrist_pos_right, wrist_rot_right:
            Required only for slot_size == 18.

    Returns:
        trans_world: (..., 3)
    """
    if slot_size == SLOT18_SIZE:
        assert wrist_pos_left is not None, "18D slot requires wrist transforms"
        return decode_obj_translation_18d(
            obj_pose, wrist_pos_left, wrist_rot_left,
            wrist_pos_right, wrist_rot_right,
        )
    elif slot_size == SLOT9_SIZE:
        return decode_obj_translation_9d(obj_pose)
    else:
        # Fallback for 12D or other sizes: last 3 dims
        return obj_pose[..., 6:9] if obj_pose.shape[-1] >= 9 else obj_pose[..., -3:]


def decode_obj_pose(
    obj_pose: torch.Tensor,
    slot_size: int,
    wrist_pos_left: Optional[torch.Tensor] = None,
    wrist_rot_left: Optional[torch.Tensor] = None,
    wrist_pos_right: Optional[torch.Tensor] = None,
    wrist_rot_right: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unified decode: rotation matrix + world translation.

    Args:
        obj_pose: (..., slot_size)
        (remaining args: see decode_obj_translation)

    Returns:
        rot:   (..., 3, 3)
        trans: (..., 3)
    """
    rot = decode_obj_rotation(obj_pose)
    trans = decode_obj_translation(
        obj_pose, slot_size,
        wrist_pos_left, wrist_rot_left,
        wrist_pos_right, wrist_rot_right,
    )
    return rot, trans


# ─── GT-safe 18D → 9D resolution ──────────────────────────────────────────────

def resolve_18d_gt_to_9d(obj_pose_18d: torch.Tensor) -> torch.Tensor:
    """Extract a 9D global pose from a GT 18D slot *without* mixture decode.

    For ground-truth data the ``free_trans`` branch (dims 12:15) IS the original
    global object translation.  Using this directly avoids round-trip errors that
    arise from encoding wrist-relative offsets and then decoding them back with
    slightly different wrist transforms (CPU-FK in the dataset vs GPU-FK in the
    training wrapper).

    **Use this for GT prefix and GT target trajectories.**
    Predicted model output should still go through ``decode_obj_translation_18d``
    (the full mixture decode) so that gradients flow through the mixture weights.

    Args:
        obj_pose_18d: (..., 18)

    Returns:
        obj_pose_9d:  (..., 9) = [rot6d(6) | free_trans(3)]
    """
    return torch.cat([
        obj_pose_18d[..., :_ROT6D_END],
        obj_pose_18d[..., _FREE_TRANS_START:_FREE_TRANS_END],
    ], dim=-1)


# ─── GT weight targets ─────────────────────────────────────────────────────────

def compute_gt_mixture_weights(
    obj_trans_world: torch.Tensor,
    wrist_pos_left: torch.Tensor,
    wrist_pos_right: torch.Tensor,
    contact_radius: float = 0.15,
    sharpness: float = 80.0,
) -> torch.Tensor:
    """Compute soft GT weight targets using sigmoid-gated proximity.

    Uses contact-proximity scoring:
        proximity_l = sigmoid((contact_radius - d_left) * sharpness)
        proximity_r = sigmoid((contact_radius - d_right) * sharpness)
        free_score  = (1 - proximity_l) * (1 - proximity_r)
    then normalize to sum to 1.

    Behavior:
        - Both hands far (d > contact_radius):  w_f ≈ 1  (free branch dominates)
        - Left hand close (d_l < contact_radius):  w_l ≈ 1
        - Right hand close:  w_r ≈ 1
        - Both hands close:  w_l ≈ w_r ≈ 0.5

    The sigmoid transition is sharp: at d = contact_radius ± 2/sharpness the
    weight goes from ~0.12 to ~0.88, giving a ~5 cm transition zone with
    the default parameters.

    Args:
        obj_trans_world: (..., 3) GT object world translation
        wrist_pos_left:  (..., 3) left wrist world position
        wrist_pos_right: (..., 3) right wrist world position
        contact_radius:  distance threshold (metres) below which a hand is
                         considered to control the object.
        sharpness:       sigmoid steepness.  Higher = sharper hand ↔ free transition.

    Returns:
        weights: (..., 3)  soft GT targets [w_left, w_right, w_free], sums to 1.
    """
    eps = 1e-8
    d_left  = (obj_trans_world - wrist_pos_left).norm(dim=-1, keepdim=True)
    d_right = (obj_trans_world - wrist_pos_right).norm(dim=-1, keepdim=True)

    proximity_l = torch.sigmoid((contact_radius - d_left) * sharpness)   # (..., 1)
    proximity_r = torch.sigmoid((contact_radius - d_right) * sharpness)  # (..., 1)
    free_score  = (1.0 - proximity_l) * (1.0 - proximity_r)             # (..., 1)

    raw = torch.cat([proximity_l, proximity_r, free_score], dim=-1)  # (..., 3)
    weights = raw / raw.sum(dim=-1, keepdim=True).clamp(min=eps)
    return weights


def compute_gt_mixture_weights_fingertip(
    obj_surface_points_world: torch.Tensor,
    left_fingertip_pos: torch.Tensor,
    right_fingertip_pos: torch.Tensor,
    contact_radius: float = 0.15,
    sharpness: float = 80.0,
) -> torch.Tensor:
    """Compute soft GT weight targets using min fingertip-to-object-surface distance.

    Instead of wrist-center ↔ object-center distance (a rough proxy), this uses
    the minimum distance from any fingertip to ANY surface point on the object.
    This captures actual physical contact geometry: a hand can be in contact
    even when the wrist center is far from the object center.

    The proximity formula is identical to ``compute_gt_mixture_weights``:
        proximity_l = sigmoid((contact_radius − d_left) × sharpness)
        proximity_r = sigmoid((contact_radius − d_right) × sharpness)
        free_score  = (1 − proximity_l) × (1 − proximity_r)
    but d_left/d_right are min-over-fingertips-and-surface-points distances.

    Args:
        obj_surface_points_world: (T, N, 3) object surface points in world space
        left_fingertip_pos:  (T, F, 3)  left-hand fingertip positions (F ≈ 5)
        right_fingertip_pos: (T, F, 3)  right-hand fingertip positions
        contact_radius: distance threshold (metres).
        sharpness: sigmoid steepness.

    Returns:
        weights: (T, 3)  soft GT targets [w_left, w_right, w_free], sums to 1.
    """
    eps = 1e-8
    # (T, F, N) pairwise distances  →  min over F and N  →  (T,)
    d_left = torch.cdist(left_fingertip_pos, obj_surface_points_world).amin(dim=(-1, -2))   # (T,)
    d_right = torch.cdist(right_fingertip_pos, obj_surface_points_world).amin(dim=(-1, -2))  # (T,)

    d_left = d_left.unsqueeze(-1)   # (T, 1)
    d_right = d_right.unsqueeze(-1)  # (T, 1)

    proximity_l = torch.sigmoid((contact_radius - d_left) * sharpness)
    proximity_r = torch.sigmoid((contact_radius - d_right) * sharpness)
    free_score = (1.0 - proximity_l) * (1.0 - proximity_r)

    raw = torch.cat([proximity_l, proximity_r, free_score], dim=-1)  # (T, 3)
    weights = raw / raw.sum(dim=-1, keepdim=True).clamp(min=eps)
    return weights


# ─── GT relative offsets ───────────────────────────────────────────────────────

def compute_gt_relative_offsets(
    obj_trans_world: torch.Tensor,
    wrist_pos_left: torch.Tensor,
    wrist_rot_left: torch.Tensor,
    wrist_pos_right: torch.Tensor,
    wrist_rot_right: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute GT wrist-relative offsets and free translation.

    Args:
        obj_trans_world: (..., 3)
        wrist_pos_left:   (..., 3)
        wrist_rot_left:   (..., 3, 3)
        wrist_pos_right:  (..., 3)
        wrist_rot_right:  (..., 3, 3)

    Returns:
        rel_left:   (..., 3)  R_left^T @ (obj - p_left)
        rel_right:  (..., 3)  R_right^T @ (obj - p_right)
        free_trans: (..., 3)  same as obj_trans_world (global)
    """
    delta_left  = obj_trans_world - wrist_pos_left
    delta_right = obj_trans_world - wrist_pos_right

    # R^T @ delta = R_inv @ delta (for orthonormal rotation)
    rel_left  = torch.einsum("...ji,...j->...i", wrist_rot_left,  delta_left)
    rel_right = torch.einsum("...ji,...j->...i", wrist_rot_right, delta_right)

    return rel_left, rel_right, obj_trans_world.clone()


# ─── Encode GT 18D slot from SmplData ──────────────────────────────────────────

def encode_obj_slot_18d(
    obj_rot6d: torch.Tensor,
    obj_trans_world: torch.Tensor,
    wrist_pos_left: torch.Tensor,
    wrist_rot_left: torch.Tensor,
    wrist_pos_right: torch.Tensor,
    wrist_rot_right: torch.Tensor,
    *,
    left_fingertip_pos: Optional[torch.Tensor] = None,
    right_fingertip_pos: Optional[torch.Tensor] = None,
    obj_surface_points_world: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build a GT 18D object slot from world-space quantities.

    Args:
        obj_rot6d:        (..., 6)  6D continuous rotation
        obj_trans_world:  (..., 3)  world translation
        wrist_pos_left, wrist_rot_left:   (..., 3), (..., 3, 3)
        wrist_pos_right, wrist_rot_right: (..., 3), (..., 3, 3)
        left_fingertip_pos:  Optional (T, F, 3) for fingertip-based weights
        right_fingertip_pos: Optional (T, F, 3) for fingertip-based weights
        obj_surface_points_world: Optional (T, N, 3) object surface points in
            world space.  When all three optional args are provided, weights
            are computed using ``compute_gt_mixture_weights_fingertip`` (min
            fingertip-to-surface distance) instead of the wrist-center proxy.

    Returns:
        slot: (..., 18)
    """
    rel_left, rel_right, free_trans = compute_gt_relative_offsets(
        obj_trans_world, wrist_pos_left, wrist_rot_left,
        wrist_pos_right, wrist_rot_right,
    )
    # GT weight logits: compute soft GT weights then invert softmax → logits
    # Using log(weights) works since softmax(log(w)) ∝ w
    if (
        left_fingertip_pos is not None
        and right_fingertip_pos is not None
        and obj_surface_points_world is not None
    ):
        gt_weights = compute_gt_mixture_weights_fingertip(
            obj_surface_points_world, left_fingertip_pos, right_fingertip_pos,
        )
    else:
        gt_weights = compute_gt_mixture_weights(
            obj_trans_world, wrist_pos_left, wrist_pos_right,
        )
    gt_logits = torch.log(gt_weights.clamp(min=1e-8))

    return torch.cat([
        obj_rot6d,    # 6
        rel_left,     # 3
        rel_right,    # 3
        free_trans,   # 3
        gt_logits,    # 3
    ], dim=-1)  # 18


# ─── Displacement handling for 18D ─────────────────────────────────────────────

def get_displacement_slice_for_slot(slot_size: int) -> Optional[slice]:
    """Return the slice within the slot that carries displaceable translation.

    For 9D:  dims 6:9 (global translation) — same as before.
    For 18D: dims 12:15 (free_trans branch) is the only global-space translation
             that benefits from displacement encoding. The wrist-relative branches
             (rel_left, rel_right) are already frame-local by construction.

    Returns None if displacement doesn't apply to this slot size.
    """
    if slot_size == SLOT9_SIZE:
        return slice(6, 9)
    elif slot_size == SLOT18_SIZE:
        return slice(_FREE_TRANS_START, _FREE_TRANS_END)  # dims 12:15
    return None


def convert_obj_pose_displacement_to_absolute(
    obj_pose: torch.Tensor,
    slot_size: int,
    obj_x0: Optional[torch.Tensor],
    x0_as_condition: bool,
) -> torch.Tensor:
    """Restore absolute positions from displacement encoding.

    Works for both 9D and 18D slots.

    For 9D: adds obj_x0 to dims 6:9 (standard behavior).
    For 18D: adds obj_x0 to dims 12:15 (free_trans branch only).
             The rel_left/rel_right branches are wrist-relative and not displaced.

    Args:
        obj_pose: (B, T, S, slot_size)
        slot_size: 9 or 18
        obj_x0: (B, S, 3) initial frame position, or None
        x0_as_condition: whether x0 is a separate condition (True) or frame-0 stores it (False)

    Returns:
        obj_pose with absolute translations restored (cloned, not in-place)
    """
    disp_slice = get_displacement_slice_for_slot(slot_size)
    if disp_slice is None:
        return obj_pose

    pose_abs = obj_pose.clone()
    s_start, s_end = disp_slice.start, disp_slice.stop

    if x0_as_condition:
        if obj_x0 is None:
            return pose_abs
        x0 = obj_x0.to(device=pose_abs.device, dtype=pose_abs.dtype)
        # x0: (B, S, 3) → broadcast over T
        pose_abs[..., s_start:s_end] = (
            pose_abs[..., s_start:s_end] + x0[:, None, :pose_abs.shape[2], :]
        )
    else:
        # Legacy: frame 0 stores absolute, frames 1+ are offsets
        if pose_abs.shape[1] > 1:
            x0_val = pose_abs[:, 0:1, :, s_start:s_end]
            pose_abs[:, 1:, :, s_start:s_end] = (
                pose_abs[:, 1:, :, s_start:s_end] + x0_val
            )

    return pose_abs
