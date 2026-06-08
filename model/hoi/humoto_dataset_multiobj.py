import json
import os
import random
from functools import partial
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from utils.load_humoto import HumotoSequenceDataset
from utils.rotation_helper import quaternion_to_matrix_numpy
from human_model.bone_names import MIXAMO_BONE_NAMES

from model.datasets.dataset_smplrifke import collate_smplrifke_mdm, get_mean_and_std
from model.normalizer import Normalizer
from model.body_model_utils.geometry import quaternion_to_matrix, matrix_to_rotation_6d, rotation_6d_to_matrix
from model.hoi.obj_slot_utils import (
    compute_gt_mixture_weights,
    encode_obj_slot_18d,
)




def _pad_to_length(arr: np.ndarray, length: int) -> np.ndarray:
    if arr.shape[0] >= length:
        return arr
    if arr.shape[0] == 0:
        return np.zeros((length,) + arr.shape[1:], dtype=arr.dtype)
    pad = np.repeat(arr[-1:], length - arr.shape[0], axis=0)
    return np.concatenate([arr, pad], axis=0)


def _sample_points(
    points: np.ndarray, n_points: int, deterministic: bool = False
) -> Tuple[np.ndarray, float]:
    """Sample and normalise object points.

    Accepts either (N, 3) positions or (N, 6) positions+normals.
    Normalisation (mean-centre, max-L2-norm scale) is applied only to the
    position columns; normal columns are kept as-is (unit vectors, direction
    is invariant to uniform scaling and centering).

    Returns:
        out   : (n_points, 3) or (n_points, 6) normalised array
        scale : float — the divisor applied to positions (metric units).
                Multiply normalised positions by this to recover original scale.
    """
    has_normals = points is not None and points.ndim == 2 and points.shape[1] == 6
    n_cols = points.shape[1] if (points is not None and points.ndim == 2) else 3
    if points is None or points.size == 0:
        return np.zeros((n_points, n_cols), dtype=np.float32), 1.0
    if deterministic:
        if points.shape[0] >= n_points:
            idx = np.arange(n_points)
        else:
            idx = np.arange(n_points) % points.shape[0]
    else:
        if points.shape[0] >= n_points:
            idx = np.random.choice(points.shape[0], size=n_points, replace=False)
        else:
            idx = np.random.choice(points.shape[0], size=n_points, replace=True)
    out = points[idx].astype(np.float32, copy=False)
    pos = out[:, :3]
    pos = pos - pos.mean(axis=0, keepdims=True)
    scale = float(np.linalg.norm(pos, axis=1).max())
    if scale < 1e-6:
        scale = 1.0
    pos = pos / scale
    if has_normals:
        return np.concatenate([pos, out[:, 3:6]], axis=-1), scale
    return pos, scale


def _quaternion_to_rot6d(quat: np.ndarray) -> np.ndarray:
    quat_t = torch.from_numpy(quat.astype(np.float32, copy=False))
    rot_mats = quaternion_to_matrix(quat_t)
    rot_6d = matrix_to_rotation_6d(rot_mats)
    return rot_6d.cpu().numpy()


def _object_pose_to_6d(
    pose: np.ndarray,
    include_velocity: bool = False,
    use_displacement: bool = False,
    x0_as_condition: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Convert object pose to 6D rotation + translation, optionally with velocity and/or displacement.

    Args:
        pose: Object pose array of shape (T, 7) with quaternion and translation.
        include_velocity: If True, also compute and append translation velocities (3D).
        use_displacement: If True, use displacement mode for translations.
        x0_as_condition: If True (and use_displacement=True), frame 0 is zeros and x0 is
            returned separately as a condition. If False (and use_displacement=True),
            frame 0 keeps absolute position (legacy mode).

    Returns:
        Tuple of:
        - Array of shape (T, 9) if include_velocity=False, or (T, 12) if include_velocity=True.
          Format: [rot6d (6), trans (3)] or [rot6d (6), trans (3), trans_vel (3)]
        - x0: (3,) array with initial position if x0_as_condition=True, else None.
    """
    quat = pose[:, :4]
    trans = pose[:, 4:7]
    rot_6d = _quaternion_to_rot6d(quat)

    x0 = None
    # Determine translation output (absolute or displacement)
    if use_displacement:
        if x0_as_condition:
            # New mode: Frame 0 is zeros, x0 returned separately as condition
            x0 = trans[0].copy()  # (3,)
            trans_out = np.zeros_like(trans)
            trans_out[0] = np.zeros(3)  # First frame is zeros
            trans_out[1:] = trans[1:] - trans[0:1]  # Subsequent frames are displacements from x0
        else:
            # Legacy mode: Frame 0 is absolute position (x0)
            trans_out = np.zeros_like(trans)
            trans_out[0] = trans[0]  # First frame keeps absolute position
            trans_out[1:] = trans[1:] - trans[0:1]  # Subsequent frames are displacements from x0
    else:
        trans_out = trans

    if include_velocity:
        # Compute translation velocities (finite differences)
        trans_vel = np.zeros_like(trans)
        trans_vel[1:] = trans[1:] - trans[:-1]
        return np.concatenate([rot_6d, trans_out, trans_vel], axis=1), x0

    return np.concatenate([rot_6d, trans_out], axis=1), x0


def displacement_to_absolute(obj_pose: torch.Tensor) -> torch.Tensor:
    """Convert displacement representation back to absolute positions for visualization.

    When use_object_displacement=True was used during training (legacy mode):
    - Frame 0: absolute position (x0)
    - Frames 1+: displacement from x0

    This function converts back to absolute positions:
    - Frame 0: unchanged
    - Frames 1+: x0 + displacement = absolute position

    Args:
        obj_pose: Object pose tensor of shape (seq_len, slot_size) or (batch, seq_len, slot_size)
            where slot_size is 9 (rot6d + trans) or 12 (rot6d + trans + velocity).
            Translation is at indices 6:9.

    Returns:
        Object pose with absolute positions, same shape as input.
    """
    obj_pose = obj_pose.clone()
    if obj_pose.dim() == 2:
        # (seq_len, slot_size)
        x0 = obj_pose[0, 6:9]  # First frame absolute position
        obj_pose[1:, 6:9] = obj_pose[1:, 6:9] + x0  # Add x0 to displacements
    elif obj_pose.dim() == 3:
        # (batch, seq_len, slot_size)
        x0 = obj_pose[:, 0:1, 6:9]  # (batch, 1, 3)
        obj_pose[:, 1:, 6:9] = obj_pose[:, 1:, 6:9] + x0  # Add x0 to displacements
    else:
        raise ValueError(f"Expected 2D or 3D tensor, got {obj_pose.dim()}D")
    return obj_pose


def displacement_to_absolute_x0_cond(
    obj_pose: torch.Tensor,
    x0: torch.Tensor,
) -> torch.Tensor:
    """Convert displacement representation back to absolute positions using external x0.

    When x0_as_condition=True was used during training:
    - Frame 0: zeros
    - Frames 1+: displacement from x0
    - x0 is provided separately as a condition

    This function converts back to absolute positions using the provided x0:
    - Frame 0: x0
    - Frames 1+: x0 + displacement = absolute position

    Args:
        obj_pose: Object pose tensor of shape (seq_len, slot_size) or (batch, seq_len, slot_size)
            where slot_size is 9 (rot6d + trans) or 12 (rot6d + trans + velocity).
            Translation is at indices 6:9.
        x0: Initial position tensor of shape (3,) or (batch, 3).

    Returns:
        Object pose with absolute positions, same shape as input.
    """
    obj_pose = obj_pose.clone()
    if obj_pose.dim() == 2:
        # (seq_len, slot_size), x0: (3,)
        obj_pose[:, 6:9] = obj_pose[:, 6:9] + x0  # Add x0 to all frames
    elif obj_pose.dim() == 3:
        # (batch, seq_len, slot_size), x0: (batch, 3)
        x0_expanded = x0.unsqueeze(1)  # (batch, 1, 3)
        obj_pose[:, :, 6:9] = obj_pose[:, :, 6:9] + x0_expanded  # Add x0 to all frames
    else:
        raise ValueError(f"Expected 2D or 3D tensor, got {obj_pose.dim()}D")
    return obj_pose


def _build_obj_points(
    object_models: Dict[str, Any],
    object_names: List[str],
    num_slots: int,
    n_points: int,
    deterministic: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (obj_points, obj_mask, obj_scales).

    obj_scales : (num_slots,) float32 — the metric scale factor for each slot.
        Multiply normalised point positions by this value to recover world-scale
        coordinates (in the same units as the source .obj file, typically metres).
        Used by DRO geometric losses instead of the hardcoded object_point_scale.
    """
    obj_points = []
    obj_mask = []
    obj_scales = []
    n_cols = None  # inferred from first valid slot
    for slot_idx in range(num_slots):
        if slot_idx < len(object_names):
            name = object_names[slot_idx]
            model = object_models.get(name)
            if model is not None and "pc" in model:
                pc = np.asarray(model["pc"], dtype=np.float32)
                sampled, scale = _sample_points(pc, n_points, deterministic)
                if n_cols is None:
                    n_cols = sampled.shape[1]
                obj_points.append(sampled)
                obj_mask.append(True)
                obj_scales.append(scale)
                continue
        if n_cols is None:
            n_cols = 3
        obj_points.append(np.zeros((n_points, n_cols), dtype=np.float32))
        obj_mask.append(False)
        obj_scales.append(1.0)
    return (
        torch.from_numpy(np.stack(obj_points, axis=0)),
        torch.tensor(obj_mask),
        torch.tensor(obj_scales, dtype=torch.float32),
    )


def _extract_text(text_data: Any) -> str:
    if text_data is None:
        return ""
    if isinstance(text_data, str):
        raw = text_data.strip()
        if raw.startswith("{") or raw.startswith("["):
            try:
                parsed = json.loads(raw)
                return _extract_text(parsed)
            except json.JSONDecodeError:
                try:
                    import yaml
                except ImportError:
                    return raw
                try:
                    parsed = yaml.safe_load(raw)
                    return _extract_text(parsed)
                except yaml.YAMLError:
                    return raw
        return raw
    if isinstance(text_data, list):
        parts = [_extract_text(t) for t in text_data]
        return " ".join([p for p in parts if p])
    if isinstance(text_data, dict):
        for key in (
            "short_script",
            "script",
            "text",
            "caption",
            "description",
            "prompt",
        ):
            if key in text_data:
                return str(text_data[key])
        return ""
    return str(text_data)


class HumotoMultiObjDataset(Dataset):
    # Large/static objects to skip if other objects are available
    SKIP_LARGE_OBJECTS = {
        'table', 'sink', 'diningtable', 'dining_table',
        'shelf', 'floor', 'wall', 'counter', 'countertop',
    }

    def __init__(
        self,
        data_root: Optional[str] = None,
        sequence_paths: Optional[Sequence[str]] = None,
        seq_len: Optional[int] = 60,
        num_object_slots: int = 2,
        n_points: int = 128,
        bone_names: Optional[Sequence[str]] = None,
        sequence_limit: Optional[int] = None,
        seed: Optional[int] = None,
        include_text: bool = True,
        object_model: bool = True,
        object_model_path: Optional[str] = None,
        object_modality: Optional[List[str]] = None,
        only_single_object: bool = False,
        deterministic_overfit: bool = False,
        cache: bool = False,
        object_slot_size: int = 9,
        skip_large_objects: bool = True,
        use_object_displacement: bool = False,
        object_translation_relative_to_root: bool = False,
        use_root_displacement: bool = False,
        x0_as_condition: bool = False,
        use_long_script_parts: bool = True,
        y_up: bool = False,
        gt_mixture_weights_wrist_center: bool = False,
    ) -> None:
        super().__init__()
        if bone_names is None:
            bone_names = MIXAMO_BONE_NAMES
        self.bone_names = list(bone_names)
        self.root_bone = "mixamorig:Hips"
        if self.root_bone not in self.bone_names:
            self.root_bone = self.bone_names[0]
        self.seq_len = seq_len
        self.num_object_slots = num_object_slots
        self.n_points = n_points
        self.deterministic_overfit = deterministic_overfit
        # object_slot_size: 9 = 6D rot + 3D trans, 12 = 6D rot + 3D trans + 3D velocity,
        # 18 = 6D rot + wrist-relative mixture (see obj_slot_utils.py)
        if object_slot_size not in (9, 12, 18):
            raise ValueError(f"object_slot_size must be 9, 12, or 18, got {object_slot_size}")
        self.object_slot_size = object_slot_size
        self.include_velocity = object_slot_size == 12
        self.use_object_displacement = use_object_displacement
        self.object_translation_relative_to_root = object_translation_relative_to_root
        self.use_root_displacement = use_root_displacement
        self.x0_as_condition = x0_as_condition
        self.skip_large_objects = skip_large_objects
        self._y_up = y_up
        self._gt_mixture_weights_wrist_center = gt_mixture_weights_wrist_center
        if object_modality is None:
            object_modality = ["pc"]

        # For 18D object slots we need FK to compute wrist global positions.
        self._fk_model_cpu: Any = None
        self._left_wrist_bone: Optional[str] = None
        self._right_wrist_bone: Optional[str] = None
        if object_slot_size == 18:
            self._init_fk_for_wrist_transforms()

        self.dataset = HumotoSequenceDataset(
            data_root=data_root,
            sequence_paths=sequence_paths,
            include_text=include_text,
            y_up=y_up,
            object_model=object_model,
            object_model_path=object_model_path,
            object_modality=object_modality,
            pose_params=True,
            bone_names=self.bone_names,
            cache=cache,
        )
        if only_single_object:
            self._filter_single_object_sequences()
        if self.deterministic_overfit and self.seq_len is not None:
            self._filter_min_seq_len(self.seq_len)
        if sequence_limit is not None and sequence_limit > 0:
            total = len(self.dataset.sequence_paths)
            if sequence_limit < total:
                rng = np.random.default_rng(seed)
                indices = rng.permutation(total)[:sequence_limit]
                self.dataset.sequence_paths = [
                    self.dataset.sequence_paths[i] for i in indices
                ]
                self.dataset.sequence_names = [
                    self.dataset.sequence_names[i] for i in indices
                ]
        self.normalizer: Optional[Normalizer] = None
        self._n_feats: Optional[int] = None

        # Long script parts mode: create one item per script part instead of per sequence
        self.use_long_script_parts = use_long_script_parts
        self._script_part_index: Optional[List[Tuple[int, int, int, str]]] = None
        if self.use_long_script_parts:
            self._build_script_part_index()

    def _filter_single_object_sequences(self) -> None:
        # Filter sequences to those that originally have exactly one object.
        original_cache = self.dataset._cache
        self.dataset._cache = None
        kept_paths = []
        kept_names = []
        for idx in range(len(self.dataset.sequence_paths)):
            data = self.dataset[idx]
            obj_pose = data.get("object_pose_params", {})
            if len(obj_pose) == 1:
                kept_paths.append(self.dataset.sequence_paths[idx])
                kept_names.append(self.dataset.sequence_names[idx])
        self.dataset.sequence_paths = kept_paths
        self.dataset.sequence_names = kept_names
        self.dataset._cache = {} if original_cache is not None else None

    def _filter_min_seq_len(self, min_len: int) -> None:
        original_cache = self.dataset._cache
        self.dataset._cache = None
        kept_paths = []
        kept_names = []
        for idx in range(len(self.dataset.sequence_paths)):
            data = self.dataset[idx]
            armature_pose_params = data["armature_pose_params"]
            seq_len = len(next(iter(armature_pose_params.values())))
            if seq_len >= min_len:
                kept_paths.append(self.dataset.sequence_paths[idx])
                kept_names.append(self.dataset.sequence_names[idx])
        self.dataset.sequence_paths = kept_paths
        self.dataset.sequence_names = kept_names
        self.dataset._cache = {} if original_cache is not None else None

    def _build_script_part_index(self) -> None:
        """Build an index mapping dataset indices to (seq_idx, start_frame, end_frame, script_text).

        Each entry in long_script becomes a separate dataset item.
        """
        self._script_part_index = []
        original_cache = self.dataset._cache
        # Temporarily disable cache to avoid memory issues during indexing
        self.dataset._cache = None

        for seq_idx in range(len(self.dataset.sequence_paths)):
            data = self.dataset[seq_idx]
            text_data = data.get("text")
            armature_pose_params = data["armature_pose_params"]
            total_frames = len(next(iter(armature_pose_params.values())))

            long_script_parts = self._extract_long_script_parts(text_data)

            if long_script_parts:
                for part in long_script_parts:
                    start_frame = part.get("start_frame", 1) - 1  # Convert to 0-indexed
                    end_frame = part.get("end_frame", total_frames)
                    script_text = part.get("script", "")

                    # Clamp to valid frame range
                    start_frame = max(0, min(start_frame, total_frames - 1))
                    end_frame = max(start_frame + 1, min(end_frame, total_frames))

                    self._script_part_index.append((seq_idx, start_frame, end_frame, script_text))
            else:
                # Fallback: use entire sequence with short_script or empty text
                short_script = _extract_text(text_data) if text_data else ""
                self._script_part_index.append((seq_idx, 0, total_frames, short_script))

        # Restore cache
        self.dataset._cache = {} if original_cache is not None else None

    def _extract_long_script_parts(self, text_data: Any) -> List[Dict[str, Any]]:
        """Extract long_script parts from text data."""
        if text_data is None:
            return []

        if isinstance(text_data, str):
            # Try to parse as YAML/JSON
            raw = text_data.strip()
            if raw.startswith("{") or raw.startswith("["):
                try:
                    parsed = json.loads(raw)
                    return self._extract_long_script_parts(parsed)
                except json.JSONDecodeError:
                    pass
            try:
                import yaml
                parsed = yaml.safe_load(raw)
                return self._extract_long_script_parts(parsed)
            except:
                pass
            return []

        if isinstance(text_data, dict):
            long_script = text_data.get("long_script")
            if long_script and isinstance(long_script, list):
                return long_script
            return []

        return []

    # ── 18D wrist-relative object slots helpers ──────────────────────────

    def _init_fk_for_wrist_transforms(self) -> None:
        """Load a CPU-only FK model for computing wrist global positions (18D mode)."""
        from human_model.human_model import HumanModelDifferentiable, HUMAN_MODEL_DIR  # noqa: F811

        y_up_tag = "yup" if self._y_up else "zup"
        model_path = os.path.join(HUMAN_MODEL_DIR, f"human_model_mixamo_bone_{y_up_tag}.json")
        if not os.path.isfile(model_path):
            # Fallback to default
            model_path = os.path.join(HUMAN_MODEL_DIR, "human_model_data_yup.json")
        self._fk_model_cpu = HumanModelDifferentiable(
            character_data_path=model_path, device="cpu",
        )
        # Find wrist bone names
        self._left_wrist_bone = self._find_wrist_bone_name("Left")
        self._right_wrist_bone = self._find_wrist_bone_name("Right")

    def _find_wrist_bone_name(self, side: str) -> str:
        """Find the wrist/hand-root bone name for one side."""
        for name in self.bone_names:
            if f"{side}Hand" in name and "Finger" not in name and "Thumb" not in name:
                return name
        for name in self.bone_names:
            if f"{side}Wrist" in name:
                return name
        raise ValueError(
            f"Cannot find {side} wrist bone in {self.bone_names}. "
            "18D object slots require identifiable wrist bones."
        )

    @torch.no_grad()
    def _compute_wrist_data(
        self,
        armature_pose_params: Dict[str, np.ndarray],
        start: int,
        end: int,
        target_len: int,
        window_len: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run FK on CPU to get wrist global positions + rotations + fingertip positions.

        Returns:
            left_wrist_pos:      (T, 3)  global position
            left_wrist_rot:      (T, 3, 3)  global rotation matrix
            right_wrist_pos:     (T, 3)  global position
            right_wrist_rot:     (T, 3, 3)  global rotation matrix
            left_fingertip_pos:  (T, F, 3)  global positions of left fingertips
            right_fingertip_pos: (T, F, 3)  global positions of right fingertips
        """
        T = target_len

        # Build HumanModel-style pose_params: {bone_name -> (T, 4, 4)}
        root_pose = np.asarray(armature_pose_params[self.root_bone], dtype=np.float32)
        root_trans_raw = root_pose[start:end, 4:7]
        if window_len < T:
            root_trans_raw = _pad_to_length(root_trans_raw, T)
        root_trans_t = torch.from_numpy(root_trans_raw).float()  # (T, 3)
        zeros_t = torch.zeros(T, 3)

        pose_params: Dict[str, torch.Tensor] = {}
        for bone_name in self.bone_names:
            pose = np.asarray(armature_pose_params[bone_name], dtype=np.float32)
            quat = pose[start:end, :4]
            if window_len < T:
                quat = _pad_to_length(quat, T)
            quat_t = torch.from_numpy(quat).float()
            rot = quaternion_to_matrix(quat_t)  # (T, 3, 3)

            trans = root_trans_t if bone_name == self.root_bone else zeros_t
            tfm = torch.eye(4).unsqueeze(0).expand(T, -1, -1).clone()  # (T, 4, 4)
            tfm[:, :3, :3] = rot
            tfm[:, :3, 3] = trans
            pose_params[bone_name] = tfm

        # Run FK (CPU) to get joint positions
        bone_transforms = self._fk_model_cpu.compute_bone_transforms(pose_params)
        joint_positions = self._fk_model_cpu.compute_joint_positions(
            pose_params, bone_transforms,
        )

        # Extract wrist positions (global)
        left_wrist_pos = joint_positions[self._left_wrist_bone].numpy()   # (T, 3)
        right_wrist_pos = joint_positions[self._right_wrist_bone].numpy()  # (T, 3)

        # Extract wrist GLOBAL rotations from bone_transforms (already computed above).
        # Using the global rotation (bone_transforms[:, :3, :3]) rather than the local
        # bone quaternion gives a stable wrist-relative encoding: for a rigid grasp the
        # relative rotation R_wrist_global^T @ R_obj_world is constant even when parent
        # bones (shoulder, elbow) rotate.  Local rotation is constant only if the wrist
        # itself doesn't flex, making it less stable during full-arm motions.
        left_wrist_rot  = bone_transforms[self._left_wrist_bone][:, :3, :3].numpy()   # (T, 3, 3)
        right_wrist_rot = bone_transforms[self._right_wrist_bone][:, :3, :3].numpy()  # (T, 3, 3)

        # Extract fingertip positions: end-of-chain bones for each finger
        fingertip_tokens = ("4", "Tip", "End")
        left_tip_names = [
            n for n in self.bone_names
            if any(tok in n for tok in fingertip_tokens)
            and "Left" in n and "Toe" not in n
        ]
        right_tip_names = [
            n for n in self.bone_names
            if any(tok in n for tok in fingertip_tokens)
            and "Right" in n and "Toe" not in n
        ]
        # Fallback: if no tip bones found, use wrist position repeated
        if left_tip_names:
            left_fingertip_pos = np.stack(
                [joint_positions[n].numpy() for n in left_tip_names], axis=1
            )  # (T, F, 3)
        else:
            left_fingertip_pos = left_wrist_pos[:, np.newaxis, :]  # (T, 1, 3)
        if right_tip_names:
            right_fingertip_pos = np.stack(
                [joint_positions[n].numpy() for n in right_tip_names], axis=1
            )  # (T, F, 3)
        else:
            right_fingertip_pos = right_wrist_pos[:, np.newaxis, :]  # (T, 1, 3)

        return left_wrist_pos, left_wrist_rot, right_wrist_pos, right_wrist_rot, left_fingertip_pos, right_fingertip_pos

    def set_normalizer(self, normalizer: Normalizer) -> None:
        self.normalizer = normalizer

    def __len__(self) -> int:
        if self.use_long_script_parts and self._script_part_index is not None:
            return len(self._script_part_index)
        return len(self.dataset)

    @property
    def n_feats(self) -> int:
        if self._n_feats is None:
            sample = self[0]
            self._n_feats = sample["features"].shape[-1]
        return self._n_feats

    def _select_window(self, length: int) -> Tuple[int, int]:
        if self.deterministic_overfit:
            if self.seq_len is None or length <= self.seq_len:
                return 0, length
            return 0, self.seq_len
        if self.seq_len is None or length <= self.seq_len:
            return 0, length
        start = random.randint(0, length - self.seq_len)
        return start, start + self.seq_len

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Handle long_script_parts mode: each idx maps to a specific (sequence, script_part)
        script_text_override = None
        if self.use_long_script_parts and self._script_part_index is not None:
            seq_idx, part_start, part_end, script_text_override = self._script_part_index[idx]
            data = self.dataset[seq_idx]
        else:
            seq_idx = idx
            part_start = None
            part_end = None
            data = self.dataset[idx]

        armature_pose_params = data["armature_pose_params"]
        object_pose_params = data.get("object_pose_params", {})
        object_models = data.get("object_models", {})

        total_seq_len = len(next(iter(armature_pose_params.values())))

        # Determine window: use script part range or random selection
        if part_start is not None and part_end is not None:
            # Long script parts mode: use the part's frame range
            part_len = part_end - part_start
            if self.seq_len is not None and part_len > self.seq_len:
                # Part is longer than seq_len, select a window within it
                if self.deterministic_overfit:
                    start = part_start
                else:
                    start = random.randint(part_start, part_end - self.seq_len)
                end = start + self.seq_len
            else:
                # Use the entire part
                start, end = part_start, part_end
        else:
            # Original behavior: select window from entire sequence
            start, end = self._select_window(total_seq_len)

        window_len = end - start
        target_len = self.seq_len or window_len

        # Debug print: show text, sequence info, and lengths

        human_quats = []
        for bone_name in self.bone_names:
            pose = np.asarray(armature_pose_params[bone_name], dtype=np.float32)
            chunk = pose[start:end, :4]
            if window_len < target_len:
                chunk = _pad_to_length(chunk, target_len)
            human_quats.append(_quaternion_to_rot6d(chunk))
        human_quats = np.concatenate(human_quats, axis=1)
        

        root_pose = np.asarray(armature_pose_params[self.root_bone], dtype=np.float32)
        root_trans_abs = root_pose[start:end, 4:7]
        root_trans = root_trans_abs.copy()


        if window_len < target_len:
            root_trans_abs = _pad_to_length(root_trans_abs, target_len)
            root_trans = _pad_to_length(root_trans, target_len)

        # Optional root displacement mode (frame-wise displacement from x0).
        if self.use_root_displacement:
            # Root x0 is expected to be recoverable from tfms_root_global embedding.
            root_trans_out = np.zeros_like(root_trans)
            root_trans_out[0] = np.zeros(3)
            root_trans_out[1:] = root_trans[1:] - root_trans[0:1]  # Subsequent frames are displacements
            root_trans = root_trans_out

        # Read num_moving_objects from yaml metadata.
        # The yaml `objects` list is ordered: moving objects first (set by create_12moving_dataset).
        text_data_raw = data.get("text")
        num_moving = None
        if isinstance(text_data_raw, dict):
            num_moving = text_data_raw.get("num_moving_objects")

        # Get object names in the order from the yaml (moving objects first).
        # The yaml `objects` list preserves the intended ordering;
        # object_pose_params keys may sort differently, so prefer yaml order.
        yaml_object_order = None
        if isinstance(text_data_raw, dict) and "objects" in text_data_raw:
            yaml_object_order = [
                name for name in text_data_raw["objects"]
                if name in object_pose_params
            ]

        if yaml_object_order:
            object_names_all = yaml_object_order
        else:
            object_names_all = sorted(object_pose_params.keys())

        # Filter out large/static objects if other objects are available
        if self.skip_large_objects:
            filtered_names = [
                name for name in object_names_all
                if name.lower() not in self.SKIP_LARGE_OBJECTS
            ]
            # Only use filtered list if we still have enough objects
            if len(filtered_names) >= self.num_object_slots:
                object_names_all = filtered_names
            elif len(filtered_names) > 0:
                # Use filtered objects first, then fill remaining slots with large objects
                large_objects = [
                    name for name in object_names_all
                    if name.lower() in self.SKIP_LARGE_OBJECTS
                ]
                object_names_all = filtered_names + large_objects

        # Select objects for slots based on num_moving_objects.
        # If num_moving == 1: use only the first (moving) object, duplicate into both slots.
        # If num_moving == 2 (or unset): use the first two objects as normal.
        if num_moving == 1 and len(object_names_all) >= 1:
            first_obj = object_names_all[0]
            object_names = [first_obj] * self.num_object_slots
        else:
            object_names = object_names_all[: self.num_object_slots]

        obj_slots = []
        obj_mask = []
        obj_x0_list = []  # Store x0 for each object slot

        # Pre-compute wrist transforms for 18D mode
        if self.object_slot_size == 18:
            left_wrist_pos, left_wrist_rot, right_wrist_pos, right_wrist_rot, \
                left_fingertip_pos, right_fingertip_pos = (
                self._compute_wrist_data(
                    armature_pose_params, start, end, target_len, window_len,
                )
            )

        for slot_idx in range(self.num_object_slots):
            if slot_idx < len(object_names):
                name = object_names[slot_idx]
                pose = np.asarray(object_pose_params[name], dtype=np.float32)
                chunk = pose[start:end, :7]
                if window_len < target_len:
                    chunk = _pad_to_length(chunk, target_len)
                if self.object_slot_size == 18:
                    # 18D wrist-relative mixture slot.
                    
                    quat = chunk[:, :4]
                    trans_world = chunk[:, 4:7]  # always world-space here
                    rot_6d = _quaternion_to_rot6d(quat)  # (T, 6)
                    _rot6d_t  = torch.from_numpy(rot_6d).float()
                    _trans_t  = torch.from_numpy(trans_world).float()
                    _lwp_t    = torch.from_numpy(left_wrist_pos).float()
                    _lwr_t    = torch.from_numpy(left_wrist_rot).float()
                    _rwp_t    = torch.from_numpy(right_wrist_pos).float()
                    _rwr_t    = torch.from_numpy(right_wrist_rot).float()
                    # Build world-space object surface points for fingertip
                    # weight computation (if object model has a point cloud).
                    _obj_surf_world_t = None
                    _lftp_t = None
                    _rftp_t = None
                    obj_model = object_models.get(name)
                    if not self._gt_mixture_weights_wrist_center and obj_model is not None and "pc" in obj_model:
                        _pc_local = np.asarray(obj_model["pc"], dtype=np.float32)[:, :3]  # (N, 3)
                        # Subsample to limit memory (max 256 surface points)
                        if _pc_local.shape[0] > 256:
                            _rng = np.random.default_rng(42)
                            _idx = _rng.choice(_pc_local.shape[0], 256, replace=False)
                            _pc_local = _pc_local[_idx]
                        _pc_local_t = torch.from_numpy(_pc_local).float()  # (N, 3)
                        # Transform local → world: p_world = R_obj @ p_local + t_obj
                        _obj_rot_mat = rotation_6d_to_matrix(_rot6d_t)  # (T, 3, 3)
                        _obj_surf_world_t = torch.einsum(
                            "tij,nj->tni", _obj_rot_mat, _pc_local_t
                        ) + _trans_t.unsqueeze(1)  # (T, N, 3)
                        _lftp_t = torch.from_numpy(left_fingertip_pos).float()  # (T, F, 3)
                        _rftp_t = torch.from_numpy(right_fingertip_pos).float()  # (T, F, 3)
                    obj_feat_t = encode_obj_slot_18d(
                            obj_rot6d=_rot6d_t, obj_trans_world=_trans_t,
                            wrist_pos_left=_lwp_t, wrist_rot_left=_lwr_t,
                            wrist_pos_right=_rwp_t, wrist_rot_right=_rwr_t,
                            left_fingertip_pos=_lftp_t,
                            right_fingertip_pos=_rftp_t,
                            obj_surface_points_world=_obj_surf_world_t,
                        )  # (T, 18)
                    obj_feat = obj_feat_t.numpy()
                 
                    if self.object_translation_relative_to_root:
                        obj_feat[:, 12:15] = obj_feat[:, 12:15] - root_trans_abs
                    # For displacement mode, only the free_trans branch (dims 12:15) is displaced.
                    x0 = None
                    if self.use_object_displacement:
                        free_trans = obj_feat[:, 12:15].copy()
                        if self.x0_as_condition:
                            x0 = free_trans[0].copy()
                            obj_feat[0, 12:15] = 0.0
                            obj_feat[1:, 12:15] = free_trans[1:] - free_trans[0:1]
                        else:
                            obj_feat[0, 12:15] = free_trans[0]
                            obj_feat[1:, 12:15] = free_trans[1:] - free_trans[0:1]
                    obj_slots.append(obj_feat)
                    obj_mask.append(True)
                    obj_x0_list.append(x0 if x0 is not None else np.zeros(3, dtype=np.float32))
                else:
                    # 9D / 12D: apply root-relative before standard encoding
                    if self.object_translation_relative_to_root:
                        chunk_rel = chunk.copy()
                        chunk_rel[:, 4:7] = chunk[:, 4:7] - root_trans_abs
                        chunk = chunk_rel

                    # 9D or 12D standard encoding
                    obj_feat, obj_x0 = _object_pose_to_6d(
                        chunk,
                        include_velocity=self.include_velocity,
                        use_displacement=self.use_object_displacement,
                        x0_as_condition=self.x0_as_condition,
                    )
                    obj_slots.append(obj_feat)
                    obj_mask.append(True)
                    obj_x0_list.append(obj_x0 if obj_x0 is not None else np.zeros(3, dtype=np.float32))
            else:
                obj_slots.append(np.zeros((target_len, self.object_slot_size), dtype=np.float32))
                obj_mask.append(False)
                obj_x0_list.append(np.zeros(3, dtype=np.float32))
        obj_slots = np.stack(obj_slots, axis=1)
        obj_slots_flat = obj_slots.reshape(target_len, -1)

        features = np.concatenate([human_quats, root_trans, obj_slots_flat], axis=1)
        features = torch.from_numpy(features).float()
        if self.normalizer is not None:
            features = self.normalizer.normalize(features)

        obj_points, obj_mask_tensor, obj_scales = _build_obj_points(
            object_models,
            object_names,
            self.num_object_slots,
            self.n_points,
            deterministic=self.deterministic_overfit,
        )

        root_frame = root_pose[start].astype(np.float32)
        tfm_root = quaternion_to_matrix_numpy(root_frame)
        tfm_root = torch.from_numpy(tfm_root).float()

        # Use script_text_override if available (long_script_parts mode), otherwise extract from text
        if script_text_override is not None:
            text_output = script_text_override
        else:
            text_output = _extract_text(data.get("text"))
        # atures.shape, num_moving, text_output)
        result = {
            "features": features,
            "text": text_output,
            "obj_points": obj_points,
            "obj_mask": obj_mask_tensor,
            "obj_scales": obj_scales,
            "tfms_root_global": tfm_root,
            "metadata": {
                "sequence_name": data.get("sequence_name"),
                "sequence_path": data.get("sequence_path"),
                "range": (start, end),
                "object_names": object_names,
                "object_mask": obj_mask,
                "num_moving_objects": num_moving if num_moving is not None else len(object_names),
                "object_translation_relative_to_root": self.object_translation_relative_to_root,
                "script_part_index": idx if self.use_long_script_parts else None,
            },
        }

        # Include x0 values as conditions when x0_as_condition mode is enabled
        if self.x0_as_condition and self.use_object_displacement:
            result["obj_x0"] = torch.from_numpy(np.stack(obj_x0_list, axis=0).astype(np.float32))  # (num_slots, 3)

        return result


def get_humoto_multiobj_dataloader(
    data_root: Optional[str],
    sequence_paths: Optional[Sequence[str]],
    batch_size: int,
    experiment_dir: str,
    is_training: bool,
    context_len: int,
    pred_len: int,
    seq_len: Optional[int] = None,
    num_object_slots: int = 2,
    n_points: int = 128,
    object_model_path: Optional[str] = None,
    num_workers: int = 4,
    seed: Optional[int] = None,
    shuffle: bool = True,
    sample_size_for_stats: int = 2000,
    bone_names: Optional[Sequence[str]] = None,
    sequence_limit: Optional[int] = None,
    only_single_object: bool = False,
    deterministic_overfit: bool = False,
    object_slot_size: int = 9,
    skip_large_objects: bool = True,
    use_object_displacement: bool = False,
    object_translation_relative_to_root: bool = False,
    use_root_displacement: bool = False,
    x0_as_condition: bool = False,
    use_long_script_parts: bool = False,
    y_up: bool = False,
    gt_mixture_weights_wrist_center: bool = False,
) -> DataLoader:
    if seq_len is None:
        seq_len = context_len + pred_len

    dataset = HumotoMultiObjDataset(
        data_root=data_root,
        sequence_paths=sequence_paths,
        seq_len=seq_len,
        num_object_slots=num_object_slots,
        n_points=n_points,
        bone_names=bone_names,
        sequence_limit=sequence_limit,
        seed=seed,
        include_text=True,
        object_model=True,
        object_model_path=object_model_path,
        object_modality=["pc"],
        only_single_object=only_single_object,
        deterministic_overfit=deterministic_overfit,
        cache=True,
        object_slot_size=object_slot_size,
        skip_large_objects=skip_large_objects,
        use_object_displacement=use_object_displacement,
        object_translation_relative_to_root=object_translation_relative_to_root,
        use_root_displacement=use_root_displacement,
        x0_as_condition=x0_as_condition,
        use_long_script_parts=use_long_script_parts,
        y_up=y_up,
        gt_mixture_weights_wrist_center=gt_mixture_weights_wrist_center,
    )

    collate = partial(
        collate_smplrifke_mdm,
        pred_len=pred_len,
        context_len=context_len,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=True,
        collate_fn=collate,
        shuffle=shuffle,
        persistent_workers=num_workers > 0,
    )

    if is_training:
        mean, std = get_mean_and_std(dataloader, sample_size=sample_size_for_stats)
        normalizer = Normalizer(mean, std, eps=1e-5)
        normalizer.save(experiment_dir)
        dataset.set_normalizer(normalizer)

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            drop_last=True,
            collate_fn=collate,
            shuffle=shuffle,
            persistent_workers=num_workers > 0,
        )
    else:
        dataset.set_normalizer(Normalizer.from_dir(experiment_dir))

    return dataloader
