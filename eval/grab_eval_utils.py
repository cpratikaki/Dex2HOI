"""Shared feature-extraction utilities for GRAB evaluator training and evaluation."""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
import torch

from model.body_model_utils.smplrifke_feats import axis_angle_to_cont6d
from model.datasets.smpldata import SmplData


N_BODY_JOINTS = 22   # pelvis … right_wrist (indices 0–21); 22–51 are hand joints

data_rep_to_n_features = {
    "loc_ang":  162,
    "loc_6d":   165,
    "loc":      159,
    "no_obj":   156,
    "body_obj":  69,   # body joints only (no hands) + obj_trans
    "hands_obj": 99,
    "hands_only": 90,
}


def process_smpldata_to_classification_batch(
    smpldata_lst: List[SmplData],
    crop_size: int = 60,
    contact_only: bool = False,
    data_rep: str = "loc",
    method: str = "random",
    skip_frames: int = 0,
) -> Tuple[torch.Tensor, List[SmplData]]:
    """Extract fixed-length root-relative motion features from a list of SmplData.

    Args:
        crop_size:    Target sequence length.  If the sequence (after skip_frames)
                      is shorter than crop_size, its actual length is used and the
                      returned tensor has shape (N, actual_T, n_features).  All
                      sequences in one batch must therefore have the same length
                      when mixing short and long sequences — callers that mix
                      generated (short) with GT (long) should call this function
                      separately per group or pass a crop_size <= min length.
        skip_frames:  Strip this many leading frames before cropping.  Pass
                      context_len here when embedding generated sequences so the
                      prefix (conditioned context) is excluded and only the
                      predicted portion is evaluated.

    Returns:
        motion_features: (N, T, n_features)  where T = min(crop_size, seq_len)
        smpl_data_ret:   list of cropped SmplData
    """
    assert method in ("random", "random_start")
    motion_features = []
    smpl_data_ret = []

    for smpl_data in smpldata_lst:
        # Strip leading prefix frames (e.g. context / conditioning frames).
        if skip_frames > 0 and smpl_data.joints.shape[0] > skip_frames:
            smpl_data = smpl_data.cut(skip_frames, None)

        # Use actual length when sequence is shorter than the requested crop.
        actual_T = smpl_data.joints.shape[0]
        effective_crop = min(crop_size, actual_T)

        min_start_idx = 0
        max_start_idx = max(0, actual_T - effective_crop)

        if max_start_idx == 0:
            start_idx = 0
        elif method == "random_start":
            start_idx = 0
        else:  # random
            if contact_only and smpl_data.contact is not None:
                any_contact = smpl_data.contact.any(dim=1)
                first_contact_idx = torch.where(any_contact)[0][0]
                last_contact_idx = torch.where(any_contact)[0][-1]
                min_start_idx = first_contact_idx.item()
                last_contact_idx = max(min_start_idx + 1, last_contact_idx - effective_crop)
                max_start_idx = min(int(last_contact_idx), max_start_idx)
            start_idx = np.random.randint(min_start_idx, max(min_start_idx + 1, max_start_idx))

        end_idx = start_idx + effective_crop
        smpl_data_cropped = smpl_data.cut(start_idx, end_idx)
        smpl_data_ret.append(smpl_data_cropped)

        joints = smpl_data_cropped.joints.clone()        # (T, 52, 3)
        obj_trans = smpl_data_cropped.trans_obj.clone()  # (T, 3)
        obj_ang = smpl_data_cropped.poses_obj.clone()    # (T, 3)
        obj_6d = axis_angle_to_cont6d(obj_ang).clone()  # (T, 6)
        init_root = joints[:1, :1].clone()

        joints -= init_root
        obj_trans -= init_root[0]

        T = joints.shape[0]  # may be < crop_size for short generated sequences
        if data_rep == "loc_ang":
            feats = torch.cat([joints.reshape(T, -1), obj_trans, obj_ang], dim=-1)
        elif data_rep == "loc_6d":
            feats = torch.cat([joints.reshape(T, -1), obj_trans, obj_6d], dim=-1)
        elif data_rep == "loc":
            feats = torch.cat([joints.reshape(T, -1), obj_trans], dim=-1)
        elif data_rep == "no_obj":
            feats = joints.reshape(T, -1)
        elif data_rep == "body_obj":
            feats = torch.cat([joints[:, :N_BODY_JOINTS, :].reshape(T, -1), obj_trans], dim=-1)
        elif data_rep == "hands_obj":
            hands = joints[:, -30:, :]
            feats = torch.cat([hands.reshape(T, -1), obj_trans, obj_6d], dim=-1)
        elif data_rep == "hands_only":
            hands = joints[:, -30:, :]
            feats = hands.reshape(T, -1)
        else:
            raise ValueError(f"Unknown data_rep: {data_rep}")

        motion_features.append(feats[None])  # (1, T, F)

    return torch.cat(motion_features, dim=0), smpl_data_ret


def get_smplx_body_faces_closed() -> np.ndarray:
    """Return SMPL-X body faces with the mouth closed (adds bridging triangles)."""
    from model.blender_utils.visualize_mesh_figure_blender import get_smpl_template
    faces = get_smpl_template("smplx")[0]
    mouth_tris = np.array([
        [2930, 2933, 2941], [1852, 1835, 1830], [8958, 2783, 2782],
        [1666, 8958, 2782], [1665, 1666, 2782], [1665, 2782, 2854],
        [1739, 1665, 2854], [1739, 2854, 2857], [1742, 1739, 2857],
        [2930, 2941, 8941], [8941, 1852, 1830], [2930, 8941, 1830],
        [2945, 2930, 1830], [2945, 1830, 1862], [2943, 2945, 1862],
        [1746, 1747, 1742], [1746, 1742, 2857], [2857, 2862, 2861],
        [1746, 2857, 2861], [2708, 2709, 2943], [2708, 2943, 1862],
        [1860, 1573, 1572], [1862, 1860, 1572], [2708, 1862, 1572],
        [1594, 1595, 1746], [1594, 1746, 2861], [2861, 2731, 2730],
        [1594, 2861, 2730], [1572, 1594, 2730], [2708, 1572, 2730],
    ], dtype=np.int64)
    return np.concatenate([faces, mouth_tris], axis=0)
