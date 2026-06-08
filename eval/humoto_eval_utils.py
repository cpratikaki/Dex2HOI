"""Shared feature-extraction utilities for HuMoTo evaluator training and evaluation.

Feature representation: root-relative Mixamo joint world positions + two object translations.
The armature stores per-bone 7D vectors [quat(4) | trans(3)]; we use only the world
translation (index 4:7) for position features.  Rotations are extracted when needed for
'loc_ang' / 'loc_6d' data_reps.

Two-object layout: obj_a_trans (3) + obj_b_trans (3) — always concatenated in slot order.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from human_model.bone_names import MIXAMO_BONE_NAMES

# ── bone indices ──────────────────────────────────────────────────────────────

N_BONES = len(MIXAMO_BONE_NAMES)  # 65
ROOT_BONE = MIXAMO_BONE_NAMES[0]  # 'mixamorig:Hips'
BONE_TO_IDX: Dict[str, int] = {b: i for i, b in enumerate(MIXAMO_BONE_NAMES)}

# Body bones = all non-finger/thumb bones.
BODY_BONE_NAMES = [b for b in MIXAMO_BONE_NAMES
                   if "Finger" not in b and "Thumb" not in b]
N_BODY_BONES = len(BODY_BONE_NAMES)  # 57
BODY_BONE_INDICES = [BONE_TO_IDX[b] for b in BODY_BONE_NAMES]

# Hand bones = finger + thumb bones.
HAND_BONE_NAMES = [b for b in MIXAMO_BONE_NAMES
                   if "Finger" in b or "Thumb" in b]
N_HAND_BONES = len(HAND_BONE_NAMES)  # 8
HAND_BONE_INDICES = [BONE_TO_IDX[b] for b in HAND_BONE_NAMES]

# ── feature dimensions ────────────────────────────────────────────────────────
# Layout for 2-object data_reps:
#   loc       : joints_pos(N_BONES*3) + obj_a_trans(3) + obj_b_trans(3)
#   loc_ang   : joints_pos(N_BONES*3) + obj_a_trans(3) + obj_a_ang(3)
#                                      + obj_b_trans(3) + obj_b_ang(3)
#   loc_6d    : joints_pos(N_BONES*3) + obj_a_trans(3) + obj_a_6d(6)
#                                      + obj_b_trans(3) + obj_b_6d(6)
#   no_obj    : joints_pos(N_BONES*3)
#   body_obj  : body_joints_pos(N_BODY_BONES*3) + obj_a_trans(3) + obj_b_trans(3)
#   hands_obj : hand_joints_pos(N_HAND_BONES*3) + obj_a_trans(3) + obj_b_trans(3)
#               + obj_a_6d(6) + obj_b_6d(6)
#   hands_only: hand_joints_pos(N_HAND_BONES*3)

data_rep_to_n_features = {
    "loc":        N_BONES * 3 + 6,
    "loc_ang":    N_BONES * 3 + 12,
    "loc_6d":     N_BONES * 3 + 18,
    "no_obj":     N_BONES * 3,
    "body_obj":   N_BODY_BONES * 3 + 6,
    "hands_obj":  N_HAND_BONES * 3 + 18,
    "hands_only": N_HAND_BONES * 3,
}


# ── helpers ───────────────────────────────────────────────────────────────────

def _axis_angle_to_cont6d(aa: torch.Tensor) -> torch.Tensor:
    """Axis-angle (T, 3) → continuous 6D rotation (T, 6)."""
    from model.body_model_utils.smplrifke_feats import axis_angle_to_cont6d
    return axis_angle_to_cont6d(aa)


def _quat_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    """Quaternion (T, 4) w,x,y,z → approximate axis-angle (T, 3) via scipy."""
    from scipy.spatial.transform import Rotation
    # HuMoTo quaternion convention: [w, x, y, z]
    q = quat.copy().astype(np.float64)
    q = q[:, [1, 2, 3, 0]]  # → [x, y, z, w] for scipy
    return Rotation.from_quat(q).as_rotvec().astype(np.float32)


def _armature_to_joint_positions(
    armature_pose_params: Dict[str, np.ndarray],
) -> np.ndarray:
    """Extract world-space translations for all bones → (T, N_BONES, 3).

    armature_pose_params: {bone_name: ndarray (T, 7)} where [:, 4:7] = world trans.
    Missing bones are filled with zeros.
    """
    T = next(iter(armature_pose_params.values())).shape[0]
    joints = np.zeros((T, N_BONES, 3), dtype=np.float32)
    for bone, idx in BONE_TO_IDX.items():
        if bone in armature_pose_params:
            joints[:, idx, :] = armature_pose_params[bone][:T, 4:7]
    return joints


def _object_trans_and_rot(
    object_pose_params: Dict[str, np.ndarray],
    object_names: List[str],
    T: int,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Extract translation and axis-angle for each object slot (up to 2).

    Returns:
        trans_list: list of (T, 3) arrays, one per slot (zero if missing)
        aa_list:    list of (T, 3) axis-angle arrays, one per slot
    """
    trans_list, aa_list = [], []
    for name in object_names[:2]:
        if name in object_pose_params:
            pose = object_pose_params[name][:T]  # (T, 7)
            trans = pose[:, 4:7].astype(np.float32)
            aa = _quat_to_axis_angle(pose[:, :4])
        else:
            trans = np.zeros((T, 3), dtype=np.float32)
            aa = np.zeros((T, 3), dtype=np.float32)
        trans_list.append(trans)
        aa_list.append(aa)
    # Pad to exactly 2 slots
    while len(trans_list) < 2:
        trans_list.append(np.zeros((T, 3), dtype=np.float32))
        aa_list.append(np.zeros((T, 3), dtype=np.float32))
    return trans_list, aa_list


# ── main feature extraction ───────────────────────────────────────────────────

def extract_humoto_features(
    armature_pose_params: Dict[str, np.ndarray],
    object_pose_params: Dict[str, np.ndarray],
    object_names: List[str],
    crop_size: int = 60,
    data_rep: str = "loc",
    method: str = "random",
    skip_frames: int = 0,
) -> torch.Tensor:
    """Extract fixed-length root-relative motion features.

    Returns:
        (1, crop_size, n_features) — always exactly crop_size frames.
        Sequences shorter than crop_size are padded by repeating the last frame.
    """
    # Determine sequence length from any bone
    T_full = next(iter(armature_pose_params.values())).shape[0]
    if skip_frames > 0:
        T_full = max(0, T_full - skip_frames)
        armature_pose_params = {
            k: v[skip_frames:] for k, v in armature_pose_params.items()
        }
        object_pose_params = {
            k: v[skip_frames:] for k, v in object_pose_params.items()
        }

    T_eff = min(crop_size, T_full) if T_full > 0 else 1

    if method == "random" and T_full > T_eff:
        start = np.random.randint(0, T_full - T_eff + 1)
    else:
        start = 0
    end = start + T_eff

    # Crop
    arm_crop = {k: v[start:end] for k, v in armature_pose_params.items()}
    obj_crop = {k: v[start:end] for k, v in object_pose_params.items()}
    T = end - start

    # Pad short sequences by repeating the last frame so the batch dimension is uniform.
    def _pad(arr: np.ndarray) -> np.ndarray:
        if arr.shape[0] >= crop_size:
            return arr
        pad = np.repeat(arr[-1:], crop_size - arr.shape[0], axis=0)
        return np.concatenate([arr, pad], axis=0)

    if T < crop_size:
        arm_crop = {k: _pad(v) for k, v in arm_crop.items()}
        obj_crop = {k: _pad(v) for k, v in obj_crop.items()}
        T = crop_size

    joints = _armature_to_joint_positions(arm_crop)  # (T, N_BONES, 3)

    # Root-relative
    root_pos = joints[:1, 0:1, :].copy()  # (1, 1, 3)
    joints -= root_pos

    trans_list, aa_list = _object_trans_and_rot(obj_crop, object_names, T)
    # Make root-relative
    trans_list = [t - root_pos[0, 0] for t in trans_list]

    obj_a_trans = torch.from_numpy(trans_list[0])   # (T, 3)
    obj_b_trans = torch.from_numpy(trans_list[1])   # (T, 3)
    obj_a_aa = torch.from_numpy(aa_list[0])         # (T, 3)
    obj_b_aa = torch.from_numpy(aa_list[1])         # (T, 3)
    obj_a_6d = _axis_angle_to_cont6d(obj_a_aa)      # (T, 6)
    obj_b_6d = _axis_angle_to_cont6d(obj_b_aa)      # (T, 6)

    joints_t = torch.from_numpy(joints)              # (T, N_BONES, 3)

    if data_rep == "loc":
        feats = torch.cat([
            joints_t.reshape(T, -1),
            obj_a_trans, obj_b_trans,
        ], dim=-1)
    elif data_rep == "loc_ang":
        feats = torch.cat([
            joints_t.reshape(T, -1),
            obj_a_trans, obj_a_aa,
            obj_b_trans, obj_b_aa,
        ], dim=-1)
    elif data_rep == "loc_6d":
        feats = torch.cat([
            joints_t.reshape(T, -1),
            obj_a_trans, obj_a_6d,
            obj_b_trans, obj_b_6d,
        ], dim=-1)
    elif data_rep == "no_obj":
        feats = joints_t.reshape(T, -1)
    elif data_rep == "body_obj":
        body_j = joints_t[:, BODY_BONE_INDICES, :]  # (T, N_BODY, 3)
        feats = torch.cat([body_j.reshape(T, -1), obj_a_trans, obj_b_trans], dim=-1)
    elif data_rep == "hands_obj":
        hand_j = joints_t[:, HAND_BONE_INDICES, :]  # (T, N_HAND, 3)
        feats = torch.cat([
            hand_j.reshape(T, -1),
            obj_a_trans, obj_a_6d,
            obj_b_trans, obj_b_6d,
        ], dim=-1)
    elif data_rep == "hands_only":
        hand_j = joints_t[:, HAND_BONE_INDICES, :]
        feats = hand_j.reshape(T, -1)
    else:
        raise ValueError(f"Unknown data_rep: {data_rep}")

    return feats.unsqueeze(0)  # (1, T, n_features)


def load_humoto_sequence(pkl_path: str) -> Tuple[Dict, Dict, List[str], str]:
    """Load a HuMoTo .pkl file and return (armature_pose_params, object_pose_params, object_names, action_name).

    armature_pose_params: {bone_name: ndarray (T, 7)}
    object_pose_params:   {obj_name:  ndarray (T, 7)}
    """
    import pickle, yaml, os
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)

    armature_raw = d["armature"]  # list of T dicts {bone_name: [7 floats]}
    T = len(armature_raw)
    armature_pose_params: Dict[str, np.ndarray] = {}
    for bone in MIXAMO_BONE_NAMES:
        frames = [armature_raw[t].get(bone, [0.0] * 7) for t in range(T)]
        armature_pose_params[bone] = np.array(frames, dtype=np.float32)

    obj_raw = d.get("objects", {})  # {obj_name: list of T×[7 floats]}
    object_pose_params: Dict[str, np.ndarray] = {
        name: np.array(frames, dtype=np.float32)
        for name, frames in obj_raw.items()
    }

    # Try to read action name from companion YAML
    action_name = ""
    yaml_path = pkl_path.replace(".pkl", ".yaml")
    if os.path.exists(yaml_path):
        with open(yaml_path) as f:
            meta = yaml.safe_load(f)
        action_name = meta.get("name", "")
        yaml_objects = meta.get("objects", [])
    else:
        yaml_objects = []

    # Determine object order: yaml order (moving first) then remaining
    if yaml_objects:
        object_names = [n for n in yaml_objects if n in object_pose_params]
        remaining = [n for n in object_pose_params if n not in object_names]
        object_names = object_names + remaining
    else:
        object_names = list(object_pose_params.keys())

    return armature_pose_params, object_pose_params, object_names, action_name
