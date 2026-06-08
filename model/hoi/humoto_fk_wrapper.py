"""FK wrapper providing differentiable geometric losses for HUMOTO training."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from human_model.human_model import HUMAN_MODEL_DIR, HumanModelDifferentiable
from model.body_model_utils.geometry import rotation_6d_to_matrix
from model.hoi.dist_loss import HandObjectDistLoss
from model.hoi.obj_slot_utils import (
    SLOT9_SIZE,
    SLOT18_SIZE,
    compute_gt_mixture_weights,
    compute_gt_mixture_weights_fingertip,
    convert_obj_pose_displacement_to_absolute,
    decode_obj_translation_18d,
    decode_obj_weights_18d,
    resolve_18d_gt_to_9d,
)
from model.normalizer import Normalizer


@dataclass
class HumotoFKConfig:
    """Configuration for the FK wrapper during training."""

    enabled: bool = False

    # Human model
    bone_model: str = "mixamo_bone"
    y_up: bool = True
    use_object_displacement: bool = False
    use_root_displacement: bool = False
    x0_as_condition: bool = False  # decode with obj_x0 conditioning

    # ── Active loss weights ────────────────────────────────────────────────────
    lambda_joint_position: float = 0.0
    lambda_joint_velocity: float = 0.0
    lambda_obj_velocity: float = 0.0
    lambda_obj_rot_velocity: float = 0.0
    lambda_root_velocity: float = 0.0
    lambda_boundary_velocity: float = 0.0  # match pred/GT velocity at prefix→prediction boundary

    # ── Loss hyperparameters ───────────────────────────────────────────────────
    jitter_fps: float = 30.0
    object_point_scale: float = 0.10  # fallback metric scale for normalised object points

    # ── Prefix framing ─────────────────────────────────────────────────────────
    prefix_frames_for_velocity: int = 10
    # When True, concatenate [prefix | pred] before every loss so the
    # context-to-prediction boundary is included in every loss window.
    apply_losses_to_prefix: bool = False

    # ── Feature layout overrides (HIMO / SMPLX) ───────────────────────────────
    # Leading dims that are joint world-positions; set to n_joints*3 for HIMO.
    joints_pos_dim: int = 0
    # Override number of pose bones for rot6d splitting; 0 = len(bone_names).
    n_pose_bones: int = 0

    # When True, use wrist-center proxy for GT 18D mixture weights instead of
    # the more accurate fingertip-surface distance.
    gt_mixture_weights_wrist_center: bool = False

    # Hand/foot bone name overrides (auto-detected when empty)
    foot_bone_names: List[str] = field(default_factory=list)
    hand_bone_names: List[str] = field(default_factory=list)

    # ── 18D object slot losses (object_slot_size == 18 only) ──────────────────
    lambda_mixture_weight: float = 0.0   # MSE on softmax mixture weights vs GT
    lambda_obj_trans_18d: float = 0.0    # MSE on mixture-decoded world translation vs GT
    lambda_wrist_offset: float = 0.0     # contact-gated wrist-relative offset supervision

    # ── HandObjectDistLoss (approach + pull + penetration) ────────────────────
    lambda_dist: float = 0.0
    dist_tau_approach: float = 0.15
    dist_tau_contact: float = 0.02
    dist_gate_alpha: float = 80.0
    dist_huber_delta: float = 0.05
    dist_penetration_margin: float = 0.005
    dist_lambda_pull: float = 1.0
    dist_lambda_penetration: float = 0.5
    dist_lambda_obj_static: float = 0.0


class HumotoFKWrapper(nn.Module):
    """
    Differentiable FK wrapper for training-time geometric losses.

    This module converts normalized motion features to joint positions using
    forward kinematics. The FK computation is fully differentiable, allowing
    gradients from geometric losses to flow back to the diffusion model.

    The wrapper expects model output in the format:
        [human_rot6d | root_trans | obj_slots...]
    where human_rot6d is (num_bones * 6) features.
    """

    def __init__(
        self,
        normalizer: Normalizer,
        bone_names: Sequence[str],
        root_bone: str,
        num_object_slots: int,
        object_slot_size: int = 9,
        config: Optional[HumotoFKConfig] = None,
        device: str = "cuda",
    ):
        """
        Initialize the FK wrapper.

        Args:
            normalizer: Data normalizer for denormalizing features
            bone_names: List of bone names in the skeleton
            root_bone: Name of the root bone
            num_object_slots: Number of object slots in the feature representation
            object_slot_size: Size of each object slot (9 = rot6d + trans)
            config: FK configuration
            device: Device for the human model
        """
        super().__init__()
        self.config = config or HumotoFKConfig()
        self.bone_names = list(bone_names)
        self.root_bone = root_bone
        self.num_object_slots = num_object_slots
        self.object_slot_size = object_slot_size
        self._device = device
        self._missing_obj_x0_warned = False
        self._missing_tfm_root_warned = False

        # Store copies of normalizer stats as our own buffers
        # This avoids modifying the shared normalizer used by the dataset
        self.register_buffer("_norm_mean", normalizer.mean.clone())
        self.register_buffer("_norm_std", normalizer.std.clone())
        self._norm_disable = normalizer.disable

        # Build bone name index
        self._bone_index = {name: idx for idx, name in enumerate(self.bone_names)}

        # Initialize human model if FK is enabled
        self.human_model: Optional[HumanModelDifferentiable] = None
        if self.config.enabled:
            self._init_human_model()

        # Initialize loss functions
        self._init_loss_functions()

        # HandObjectDistLoss — approach + pull + penetration
        self.dist_loss: Optional[HandObjectDistLoss] = None
        if self.config.enabled and self.config.lambda_dist > 0:
            self.dist_loss = HandObjectDistLoss(
                hand_joint_inds=list(self.hand_inds),
                fingertip_inds=list(self.fingertip_inds),
                tau_approach=self.config.dist_tau_approach,
                tau_contact=self.config.dist_tau_contact,
                gate_alpha=self.config.dist_gate_alpha,
                huber_delta=self.config.dist_huber_delta,
                penetration_margin=self.config.dist_penetration_margin,
                lambda_pull=self.config.dist_lambda_pull,
                lambda_penetration=self.config.dist_lambda_penetration,
                lambda_obj_static=self.config.dist_lambda_obj_static,
            )

        # Move entire module to specified device (moves registered buffers)
        if device:
            self.to(device)

    def _init_human_model(self) -> None:
        """Initialize the differentiable human model."""
        y_up_tag = "yup" if self.config.y_up else "zup"
        human_model_path = os.path.join(
            HUMAN_MODEL_DIR,
            f"human_model_{self.config.bone_model}_{y_up_tag}.json",
        )
        self.human_model = HumanModelDifferentiable(
            character_data_path=human_model_path,
            device=self._device,
        )

    def _init_loss_functions(self) -> None:
        """Initialize geometric loss functions."""
        self.height_axis = 1 if self.config.y_up else 2

        # Detect foot bones
        if self.config.foot_bone_names:
            self.foot_inds = [
                self._bone_index[name]
                for name in self.config.foot_bone_names
                if name in self._bone_index
            ]
        else:
            # Auto-detect foot bones
            self.foot_inds = [
                idx
                for name, idx in self._bone_index.items()
                if "Foot" in name or "Toe" in name
            ]

        # Detect hand bones
        if self.config.hand_bone_names:
            self.hand_inds = [
                self._bone_index[name]
                for name in self.config.hand_bone_names
                if name in self._bone_index
            ]
        else:
            # Auto-detect hand bones (wrists, hands, fingers)
            self.hand_inds = [
                idx
                for name, idx in self._bone_index.items()
                if any(kw in name for kw in ["Hand", "Wrist", "Finger", "Thumb"])
            ]
        fingertip_tokens = [
            "Thumb4",
            "Index4",
            "Middle4",
            "Ring4",
            "Pinky4",
            "Finger4",
            "Tip",
            "End",
        ]
        self.fingertip_inds = [
            idx
            for name, idx in self._bone_index.items()
            if any(tok in name for tok in fingertip_tokens)
            and any(side in name for side in ["Left", "Right"])
            and "Toe" not in name
        ]
        if not self.fingertip_inds:
            self.fingertip_inds = list(self.hand_inds)
        self.left_fingertip_inds = [
            idx
            for name, idx in self._bone_index.items()
            if any(tok in name for tok in fingertip_tokens) and "Left" in name and "Toe" not in name
        ]
        self.right_fingertip_inds = [
            idx
            for name, idx in self._bone_index.items()
            if any(tok in name for tok in fingertip_tokens) and "Right" in name and "Toe" not in name
        ]
        self.left_wrist_ind = self._find_wrist_index("Left")
        self.right_wrist_ind = self._find_wrist_index("Right")

    def _find_wrist_index(self, side: str) -> Optional[int]:
        """Find a robust wrist/hand-root joint index for one side."""
        preferred_tokens = [f"{side}Wrist", f"{side}Hand"]
        for token in preferred_tokens:
            for name, idx in self._bone_index.items():
                if token in name and ("Finger" not in name and "Thumb" not in name):
                    return idx
        for name, idx in self._bone_index.items():
            if side in name and ("Wrist" in name or "Hand" in name):
                return idx
        return None

    def _get_global_wrist_rots(
        self,
        pose_params: Dict[str, torch.Tensor],
        B: int,
        T: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return global wrist rotation matrices (B, T, 3, 3) via FK bone transforms.

        Uses the full accumulated bone transform (rest + pose chain) so that the
        wrist-relative encoding is stable for rigid grasps:
            R_rel = R_wrist_global^T @ R_obj_world = const when object is held.

        Returns None if the human model or wrist bones are unavailable.
        """
        if self.human_model is None or self.left_wrist_ind is None or self.right_wrist_ind is None:
            return None, None
        left_name  = self.bone_names[self.left_wrist_ind]
        right_name = self.bone_names[self.right_wrist_ind]
        bone_transforms = self.human_model.compute_bone_transforms(pose_params)
        left_t  = bone_transforms.get(left_name)
        right_t = bone_transforms.get(right_name)
        if left_t is None or right_t is None:
            return None, None
        left_rot  = left_t[:,  :3, :3].reshape(B, T, 3, 3)
        right_rot = right_t[:, :3, :3].reshape(B, T, 3, 3)
        return left_rot, right_rot

    def _joints_from_features(self, features: torch.Tensor) -> Optional[torch.Tensor]:
        """Extract pre-computed joint positions from the leading feature dims.

        Returns (B, T, J, 3) if ``joints_pos_dim > 0``, else ``None``
        (meaning the caller should run FK instead).
        """
        d = self.config.joints_pos_dim
        if d <= 0:
            return None
        B, T = features.shape[0], features.shape[1]
        n_joints = d // 3
        return features[..., :d].reshape(B, T, n_joints, 3)

    def _split_features(
        self, features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Split denormalized features into human rotation, root translation, and object poses.

        Supports an optional leading block of joint world-positions that is skipped
        when extracting rotations (used for HIMO/SMPLX data where features are laid out
        as [joint_positions | rot6d | root_trans | obj_slots]).

        Args:
            features: (B, T, D) denormalized features

        Returns:
            human_rot6d: (B, T, num_bones, 6)
            root_trans: (B, T, 3)
            obj_pose: (B, T, num_object_slots, object_slot_size)
        """
        offset = self.config.joints_pos_dim  # leading dims to skip (joint positions)
        num_bones = self.config.n_pose_bones if self.config.n_pose_bones > 0 else len(self.bone_names)
        base_dim = num_bones * 6

        human_rot6d = features[..., offset : offset + base_dim].reshape(
            features.shape[0], features.shape[1], num_bones, 6
        )
        root_trans = features[..., offset + base_dim : offset + base_dim + 3]

        obj_flat = features[
            ...,
            offset + base_dim + 3 : offset + base_dim + 3 + self.num_object_slots * self.object_slot_size,
        ]
        obj_pose = obj_flat.reshape(
            features.shape[0],
            features.shape[1],
            self.num_object_slots,
            self.object_slot_size,
        )

        return human_rot6d, root_trans, obj_pose

    def _build_pose_matrices(
        self, human_rot6d: torch.Tensor, root_trans: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Build 4x4 transformation matrices from rotation 6D and translation.

        Args:
            human_rot6d: (B, T, num_bones, 6)
            root_trans: (B, T, 3)

        Returns:
            Dict mapping bone_name -> (B*T, 4, 4) transformation matrices
        """
        B, T, _, _ = human_rot6d.shape
        device = human_rot6d.device
        dtype = human_rot6d.dtype

        zeros = torch.zeros_like(root_trans)
        pose_params = {}

        for idx, bone_name in enumerate(self.bone_names):
            trans = root_trans if bone_name == self.root_bone else zeros
            rot = rotation_6d_to_matrix(human_rot6d[:, :, idx, :])

            # Build 4x4 transformation matrix
            tfm = torch.eye(4, device=device, dtype=dtype).view(1, 1, 4, 4)
            tfm = tfm.repeat(B, T, 1, 1)
            tfm[:, :, :3, :3] = rot
            tfm[:, :, :3, 3] = trans

            # Reshape to (B*T, 4, 4) for human model
            pose_params[bone_name] = tfm.reshape(B * T, 4, 4)

        return pose_params

    def _compute_joints(
        self, pose_params: Dict[str, torch.Tensor], B: int, T: int
    ) -> torch.Tensor:
        """
        Compute joint positions using forward kinematics.

        Args:
            pose_params: Dict mapping bone_name -> (B*T, 4, 4) transformation matrices
            B: Batch size
            T: Sequence length

        Returns:
            joints: (B, T, J, 3) joint positions
        """
        if self.human_model is None:
            raise RuntimeError("Human model not initialized. Enable FK in config.")

        _, joints = self._compute_vertices_and_joints(pose_params, B, T)
        return joints

    def _compute_vertices_and_joints(
        self, pose_params: Dict[str, torch.Tensor], B: int, T: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute deformed vertices and joint positions using forward kinematics.

        Returns:
            vertices: (B, T, V, 3)
            joints: (B, T, J, 3)
        """
        if self.human_model is None:
            raise RuntimeError("Human model not initialized. Enable FK in config.")

        vertices_flat, joints_dict = self.human_model(pose_params)
        joints_flat = self.human_model.joint_positions_to_tensor(joints_dict)

        vertices = vertices_flat.reshape(B, T, vertices_flat.shape[1], 3)
        joints = joints_flat.reshape(B, T, joints_flat.shape[1], 3)
        return vertices, joints

    def forward(
        self,
        model_output: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        prefix: Optional[torch.Tensor] = None,
        target: Optional[torch.Tensor] = None,
        obj_points_list: Optional[List[Any]] = None,
        obj_mask: Optional[torch.Tensor] = None,
        metadata: Optional[List[Dict[str, Any]]] = None,
        tfm_processor: Optional[Any] = None,
        tfms_root_global: Optional[torch.Tensor] = None,
        obj_x0: Optional[torch.Tensor] = None,
        train_step: Optional[Any] = None,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute FK and geometric losses from model output.

        Args:
            model_output: (B, D, 1, T) model output in normalized feature space
            mask: (B, 1, 1, T) optional mask for valid frames
            prefix: (B, D, 1, T_prefix) optional prefix frames for velocity transition loss
            target: (B, D, 1, T) target/ground truth in normalized feature space
                   for velocity matching losses
            obj_points_list: Optional list of object point clouds per slot.
                            Each entry should represent a batched (B, N, 3) point cloud
                            in object-local coordinates.
            obj_mask: Optional (B, num_object_slots) boolean mask of active object slots.

        Returns:
            Dict containing:
                - 'joints': (B, T, J, 3) joint positions (if FK enabled)
                - 'root_trans': (B, T, 3) root translation
                - 'joints': (B, T, J, 3) joint positions
                - 'dist_loss', 'dist_approach_loss', 'dist_pull_loss', 'dist_pen_loss'
        """
        results = {}

        if not self.config.enabled:
            return results

        # Convert batched obj_points tensor (B, S, N, 3) → per-slot list, if caller
        # passed obj_points= instead of obj_points_list=.  The HUMOTO dataset collator
        # puts a single (B, S, N, 3) tensor under "obj_points"; gaussian_diffusion.py
        # forwards it as a kwarg.  Without this conversion every contact/approach loss
        # silently skips because obj_points_list is None.
        if obj_points_list is None:
            obj_pts = kwargs.get("obj_points")
            if obj_pts is None:
                # Also check model_y dict if forwarded that way
                model_y = kwargs.get("model_y")
                if isinstance(model_y, dict):
                    obj_pts = model_y.get("obj_points")
            if obj_pts is not None and isinstance(obj_pts, torch.Tensor):
                if obj_pts.ndim == 4:  # (B, S, N, 3) — multi-slot batched
                    obj_points_list = [obj_pts[:, s] for s in range(obj_pts.shape[1])]
                elif obj_pts.ndim == 3:  # (B, N, 3) — single slot
                    obj_points_list = [obj_pts]

        # Resolve per-slot metric scale factors (B, S) from kwargs.
        # obj_scales[b, s] is the max-L2 divisor applied during _sample_points normalisation;
        # multiplying the normalised point cloud by this recovers metric coordinates.
        # Falls back to the global object_point_scale config if not provided.
        _obj_scales: Optional[torch.Tensor] = kwargs.get("obj_scales")
        if _obj_scales is None:
            model_y = kwargs.get("model_y")
            if isinstance(model_y, dict):
                _obj_scales = model_y.get("obj_scales")

        _missing_obj_scales_warned = [False]

        def _slot_scale(slot_idx: int):
            """Return per-sample scale for a slot as a (B,) tensor, or the config fallback scalar.

            Using per-sample tensors avoids the batch-mean approximation: objects of
            different sizes in the same batch each get their own metric scale so that
            dist distance thresholds (tau_approach, tau_contact) are
            correct for every sample, not just the average.
            """
            if _obj_scales is not None and slot_idx < _obj_scales.shape[1]:
                return _obj_scales[:, slot_idx]  # (B,) tensor — one scale per sample
            # Fallback: per-sample scales unavailable (collation bug or old dataset).
            # Warn once so training logs make the issue visible.
            if not _missing_obj_scales_warned[0] and self.config.object_point_scale >= 0.5:
                import warnings
                warnings.warn(
                    "[HumotoFKWrapper._slot_scale] obj_scales missing from batch — "
                    f"falling back to object_point_scale={self.config.object_point_scale}. "
                    "This value is too large for normalised HUMOTO objects and will break "
                    "dist losses. Check that tensors.py:collate() handles 'obj_scales' "
                    "and that the dataset provides it.",
                    stacklevel=3,
                )
                _missing_obj_scales_warned[0] = True
            return self.config.object_point_scale  # float fallback

        # Convert from (B, D, 1, T) to (B, T, D)
        features = model_output.squeeze(2).permute(0, 2, 1)

        # Denormalize using our own buffers (on same device as input).
        if not self._norm_disable:
            features = features * self._norm_std + self._norm_mean

        # Process prefix for velocity transition loss if provided
        prefix_joints = None
        prefix_obj_pose = None
        prefix_root_trans = None
        n_prefix_frames = self.config.prefix_frames_for_velocity
        if prefix is not None and n_prefix_frames > 0:
            prefix_features = prefix.squeeze(2).permute(0, 2, 1)
            if not self._norm_disable:
                prefix_features = prefix_features * self._norm_std + self._norm_mean
            # Take last n_prefix_frames from prefix
            prefix_features = prefix_features[:, -n_prefix_frames:, :]
            prefix_rot6d, prefix_root_trans, prefix_obj_pose = self._split_features(prefix_features)
            prefix_root_trans = self._convert_root_trans_to_absolute(
                prefix_root_trans,
                tfms_root_global=tfms_root_global,
            )
            prefix_obj_pose = self._convert_obj_pose_to_absolute(prefix_obj_pose, obj_x0=obj_x0)
            # Compute joints for prefix frames.
            # When joints_pos_dim > 0 (HIMO/SMPLX), read positions directly from features
            # so we don't need the Mixamo FK model (wrong skeleton for SMPLX data).
            B_prefix, T_prefix = prefix_features.shape[0], prefix_features.shape[1]
            prefix_joints = self._joints_from_features(prefix_features)
            if prefix_joints is None:  # default path: run Mixamo FK
                prefix_pose_params = self._build_pose_matrices(prefix_rot6d, prefix_root_trans)
                prefix_joints = self._compute_joints(prefix_pose_params, B_prefix, T_prefix)
            # For GT prefix: extract global translation directly from free_trans
            # to avoid round-trip errors from mixture encode/decode.
            if self.object_slot_size == SLOT18_SIZE and prefix_obj_pose is not None:
                prefix_obj_pose = resolve_18d_gt_to_9d(prefix_obj_pose)

        # Process target for velocity matching loss if provided
        target_joints = None
        target_obj_pose = None
        target_root_trans = None
        target_rot6d = None
        if target is not None:
            target_features = target.squeeze(2).permute(0, 2, 1)
            if not self._norm_disable:
                target_features = target_features * self._norm_std + self._norm_mean
            target_rot6d, target_root_trans, target_obj_pose = self._split_features(target_features)
            target_root_trans = self._convert_root_trans_to_absolute(
                target_root_trans,
                tfms_root_global=tfms_root_global,
            )
            target_obj_pose = self._convert_obj_pose_to_absolute(target_obj_pose, obj_x0=obj_x0)
            B_target, T_target = target_features.shape[0], target_features.shape[1]
            target_joints = self._joints_from_features(target_features)
            if target_joints is None:  # default path: run Mixamo FK
                target_pose_params = self._build_pose_matrices(target_rot6d, target_root_trans)
                target_joints = self._compute_joints(target_pose_params, B_target, T_target)
            # For GT target: extract global translation directly from free_trans
            # (no mixture decode) and compute GT mixture weights from FK joints.
            if self.object_slot_size == SLOT18_SIZE and target_obj_pose is not None:
                # Keep raw slot for auxiliary losses (wrist-offset/rotation supervision)
                results["target_obj_pose_18d"] = target_obj_pose  # used for offset loss dims 6:12
                # Extract 9D using free_trans — the canonical GT world translation
                target_obj_pose = resolve_18d_gt_to_9d(target_obj_pose)
                # Compute GT mixture weights from target joints + object translation
                target_obj_trans = target_obj_pose[..., 6:9]  # (B, T, S, 3)
                tgt_lwrist = target_joints[:, :, self.left_wrist_ind, :].unsqueeze(2)
                tgt_rwrist = target_joints[:, :, self.right_wrist_ind, :].unsqueeze(2)

                # Use fingertip-to-surface distance when object point clouds
                # are available (more accurate than wrist-center proxy).
                _used_fingertip_weights = False
                if (
                    not self.config.gt_mixture_weights_wrist_center
                    and obj_points_list is not None
                    and self.left_fingertip_inds
                    and self.right_fingertip_inds
                ):
                    try:
                        tgt_ltips = target_joints[:, :, self.left_fingertip_inds, :]   # (B, T, F, 3)
                        tgt_rtips = target_joints[:, :, self.right_fingertip_inds, :]  # (B, T, F, 3)
                        S = target_obj_trans.shape[2]
                        wt_list = []
                        for s in range(S):
                            if s < len(obj_points_list) and obj_points_list[s] is not None:
                                # Transform object points local → world using GT obj pose
                                _tgt_18d = results["target_obj_pose_18d"]  # (B, T, S, 18)
                                from model.body_model_utils.geometry import rotation_6d_to_matrix as _r6d2m
                                _obj_rot = _r6d2m(_tgt_18d[:, :, s, :6])  # (B, T, 3, 3)
                                _obj_t = target_obj_trans[:, :, s, :]     # (B, T, 3)
                                _pc_local = obj_points_list[s][:, :, :3]  # (B, N, 3)
                                # Scale local points by obj_scales if available
                                if _obj_scales is not None and _obj_scales.ndim >= 2:
                                    _sc = _obj_scales[:, s:s+1].unsqueeze(-1)  # (B, 1, 1)
                                    _pc_local = _pc_local * _sc
                                elif self.object_point_scale != 1.0:
                                    _pc_local = _pc_local * self.object_point_scale
                                # (B, T, N, 3) = R @ pc + t
                                _pc_world = torch.einsum(
                                    "btij,bnj->btni", _obj_rot, _pc_local
                                ) + _obj_t.unsqueeze(2)
                                # Per-slot fingertip weights: (B, T, 3)
                                B_w, T_w = _pc_world.shape[:2]
                                _pc_flat = _pc_world.reshape(B_w * T_w, -1, 3)
                                _lt_flat = tgt_ltips.reshape(B_w * T_w, -1, 3)
                                _rt_flat = tgt_rtips.reshape(B_w * T_w, -1, 3)
                                _wt = compute_gt_mixture_weights_fingertip(
                                    _pc_flat, _lt_flat, _rt_flat,
                                ).reshape(B_w, T_w, 3)
                                wt_list.append(_wt)
                            else:
                                # Fallback for this slot
                                wt_list.append(compute_gt_mixture_weights(
                                    target_obj_trans[:, :, s, :],
                                    tgt_lwrist[:, :, 0, :],
                                    tgt_rwrist[:, :, 0, :],
                                ))
                        target_obj_weights = torch.stack(wt_list, dim=2)  # (B, T, S, 3)
                        _used_fingertip_weights = True
                    except Exception:
                        _used_fingertip_weights = False

                if not _used_fingertip_weights:
                    target_obj_weights = compute_gt_mixture_weights(
                        target_obj_trans, tgt_lwrist, tgt_rwrist,
                    )
                results["target_obj_weights_18d"] = target_obj_weights

        # Split features
        human_rot6d, root_trans, obj_pose = self._split_features(features)
        root_trans = self._convert_root_trans_to_absolute(
            root_trans,
            tfms_root_global=tfms_root_global,
        )
        obj_pose = self._convert_obj_pose_to_absolute(obj_pose, obj_x0=obj_x0)
        results["root_trans"] = root_trans
        results["obj_pose"] = obj_pose

        # Compute joints for predicted frames.
        B, T = features.shape[0], features.shape[1]
        joints = self._joints_from_features(features)
        _pred_pose_params = None  # saved for global wrist rot extraction (18D path)
        if joints is None:  # default path: run Mixamo FK
            _pred_pose_params = self._build_pose_matrices(human_rot6d, root_trans)
            joints = self._compute_joints(_pred_pose_params, B, T)

        results["joints"] = joints

        # ── Compute global wrist rotations (stable for rigid-grasp encoding) ──
        # These are the full accumulated bone transforms (rest + pose chain),
        # giving R_wrist_global^T @ R_obj = const when the object is held.
        # Only available in the Mixamo FK path (not HIMO/SMPLX joints-pos-dim).
        _wrist_global_l: Optional[torch.Tensor] = None
        _wrist_global_r: Optional[torch.Tensor] = None
        if (
            _pred_pose_params is not None
            and self.object_slot_size == SLOT18_SIZE
            and self.left_wrist_ind is not None
            and self.right_wrist_ind is not None
        ):
            _wrist_global_l, _wrist_global_r = self._get_global_wrist_rots(
                _pred_pose_params, B, T
            )

        # ── Resolve 18D object slots to 9D ──────────────────────────────────
        if self.object_slot_size == SLOT18_SIZE:
            results["obj_pose_18d"] = obj_pose
            obj_pose, pred_obj_weights = self._resolve_18d_obj_pose(
                obj_pose, joints, human_rot6d,
                wrist_global_rot_left=_wrist_global_l,
                wrist_global_rot_right=_wrist_global_r,
            )
            results["obj_pose"] = obj_pose
            results["pred_obj_weights_18d"] = pred_obj_weights
            raw_slot_key = "obj_pose_18d"
        else:
            pred_obj_weights = None
            raw_slot_key = None

        # ── Prepend prefix frames into all FK loss tensors ───────────────────
        # When apply_losses_to_prefix=True, concatenate [prefix | pred] so every
        # loss (position, velocity, dist, mixture, etc.) covers the full
        # sequence including the context-to-prediction boundary.  Prefix frames
        # carry zero loss for position-style losses (pred == GT by definition)
        # but the transition frame is included in every loss window.
        # prefix_joints/obj/root are then cleared so velocity losses don't
        # double-count the boundary (velocity across the join is now computed
        # naturally from the contiguous concatenated sequence).
        if self.config.apply_losses_to_prefix and prefix_joints is not None:
            joints = torch.cat([prefix_joints, joints], dim=1)
            if target_joints is not None:
                target_joints = torch.cat([prefix_joints, target_joints], dim=1)
            if prefix_obj_pose is not None and target_obj_pose is not None:
                obj_pose    = torch.cat([prefix_obj_pose, obj_pose], dim=1)
                target_obj_pose = torch.cat([prefix_obj_pose, target_obj_pose], dim=1)
            if prefix_root_trans is not None and target_root_trans is not None:
                root_trans       = torch.cat([prefix_root_trans, root_trans], dim=1)
                target_root_trans = torch.cat([prefix_root_trans, target_root_trans], dim=1)
            # Extend mask: prefix frames are all valid (False = not masked).
            # mask may be (B, T) or (B, 1, 1, T) depending on caller — match shape.
            if mask is not None:
                n_pfx = prefix_joints.shape[1]
                pfx_shape = list(mask.shape)
                pfx_shape[-1] = n_pfx  # replace T with n_pfx, keep all other dims
                prefix_valid = torch.zeros(pfx_shape, dtype=mask.dtype, device=mask.device)
                mask = torch.cat([prefix_valid, mask], dim=-1)
            # Clear prefix tensors — velocity losses now use the contiguous sequence
            prefix_joints     = None
            prefix_obj_pose   = None
            prefix_root_trans = None
            results["joints"]    = joints
            results["root_trans"] = root_trans
            results["obj_pose"]   = obj_pose

        # ── Mixture-slot auxiliary losses (18D) ─────────────────────────────
        if self.object_slot_size == SLOT18_SIZE and pred_obj_weights is not None:
            target_18d = results.get("target_obj_pose_18d")

            # 1. Mixture weight supervision
            if self.config.lambda_mixture_weight > 0 and target_obj_pose is not None:
                target_wgts = results.get("target_obj_weights_18d")
                if target_wgts is not None:
                    wgt_loss = (pred_obj_weights - target_wgts).pow(2).mean(dim=-1)
                    results["mixture_weight_loss"] = wgt_loss.mean(dim=(1, 2))

            # 2. Decoded world translation vs GT free_trans
            if self.config.lambda_obj_trans_18d > 0 and target_obj_pose is not None:
                pred_world_trans = obj_pose[..., 6:9]
                gt_world_trans   = target_obj_pose[..., 6:9]
                trans_loss = (pred_world_trans - gt_world_trans).pow(2).sum(dim=-1)
                results["obj_trans_18d_loss"] = trans_loss.mean(dim=(1, 2))

            # 3. Wrist-relative translation offset supervision — contact-gated.
            # Only applied in frames where GT says the hand is near the object
            # (w_free < 1). This prevents rel_l/r from always encoding the
            # wrist-to-object vector, which would cause the decoded translation
            # to track the wrist in non-contact frames and produce unwanted
            # object movement before contact occurs.
            if self.config.lambda_wrist_offset > 0 and target_18d is not None and raw_slot_key:
                raw_slot = results[raw_slot_key]
                raw_off = (
                    (raw_slot[..., 6:9]  - target_18d[..., 6:9] ).pow(2).sum(dim=-1)
                    + (raw_slot[..., 9:12] - target_18d[..., 9:12]).pow(2).sum(dim=-1)
                ) / 2.0                                                    # (B, T, S)
                target_wgts = results.get("target_obj_weights_18d")
                if target_wgts is not None:
                    # contact_gate: 1 - w_free, ≈1 at contact, ≈0 when far
                    contact_gate = (1.0 - target_wgts[..., 2]).clamp(min=0.0)  # (B, T, S)
                    denom = contact_gate.sum(dim=(1, 2)).clamp(min=1e-6)        # (B,)
                    off_loss = (raw_off * contact_gate).sum(dim=(1, 2)) / denom
                else:
                    off_loss = raw_off.mean(dim=(1, 2))
                results["wrist_offset_loss"] = off_loss


        # ── Active geometric losses ────────────────────────────────────────────
        if self.config.lambda_joint_position > 0 and target_joints is not None:
            results["joint_position_loss"] = self._compute_joint_position_loss(
                joints, target_joints, mask
            )
        if self.config.lambda_joint_velocity > 0:
            results["joint_velocity_loss"] = self._compute_joint_velocity_loss(
                joints, mask, prefix_joints=prefix_joints, target_joints=target_joints
            )
        if self.config.lambda_obj_velocity > 0:
            results["obj_velocity_loss"] = self._compute_obj_velocity_loss(
                obj_pose, mask, prefix_obj_pose=prefix_obj_pose, target_obj_pose=target_obj_pose
            )
        if self.config.lambda_obj_rot_velocity > 0:
            results["obj_rot_velocity_loss"] = self._compute_obj_rot_velocity_loss(
                obj_pose, mask, prefix_obj_pose=prefix_obj_pose, target_obj_pose=target_obj_pose
            )
        if self.config.lambda_root_velocity > 0:
            results["root_velocity_loss"] = self._compute_root_velocity_loss(
                root_trans,
                mask,
                prefix_root_trans=prefix_root_trans,
                target_root_trans=target_root_trans,
            )
        if (
            self.config.lambda_boundary_velocity > 0
            and prefix_joints is not None
            and prefix_obj_pose is not None
            and prefix_root_trans is not None
            and target_joints is not None
            and target_obj_pose is not None
            and target_root_trans is not None
        ):
            results["boundary_velocity_loss"] = self._compute_boundary_velocity_loss(
                joints=joints,
                obj_pose=obj_pose,
                root_trans=root_trans,
                prefix_joints=prefix_joints,
                prefix_obj_pose=prefix_obj_pose,
                prefix_root_trans=prefix_root_trans,
                target_joints=target_joints,
                target_obj_pose=target_obj_pose,
                target_root_trans=target_root_trans,
            )
        # HandObjectDistLoss — approach + pull + penetration
        if (
            self.dist_loss is not None
            and target_joints is not None
            and target_obj_pose is not None
            and obj_points_list
        ):
            # Pass full obj_mask (B, S) so all active slots are supervised.
            _dist_scales = [_slot_scale(s) for s in range(len(obj_points_list))]
            dist_out = self.dist_loss.compute(
                pred_joints=joints,
                gt_joints=target_joints,
                obj_pose_pred=obj_pose,
                obj_pose_gt=target_obj_pose,
                obj_points_list=obj_points_list,
                obj_mask=obj_mask,
                frame_mask=mask,
                object_point_scale=_dist_scales,
            )
            results["dist_loss"]            = dist_out["total"]
            results["dist_approach_loss"]   = dist_out["dist"]
            results["dist_pull_loss"]       = dist_out["pull"]
            results["dist_pen_loss"]        = dist_out["penetration"]
            results["dist_obj_static_loss"] = dist_out["obj_static"]

        return results

    def _compute_joint_position_loss(
        self,
        joints: torch.Tensor,
        target_joints: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Global joint position loss: ||pred_joints - gt_joints||_2^2 averaged over
        joints and frames.

        Args:
            joints:        (B, T, J, 3) predicted global joint positions
            target_joints: (B, T, J, 3) GT global joint positions
            mask:          Optional mask — any shape broadcastable to (B, T),
                           e.g. (B, T) or (B, 1, 1, T). True = ignore frame.

        Returns:
            (B,) per-sample loss
        """
        loss = (joints - target_joints).pow(2).sum(dim=-1)  # (B, T, J)
        if mask is not None:
            # Flatten to (B, T) regardless of input shape (B,1,1,T) or (B,T)
            m = mask.reshape(mask.shape[0], -1)[:, :loss.shape[1]].float()
            loss = loss * (1.0 - m.unsqueeze(-1))  # broadcast over J
        return loss.mean(dim=(1, 2))  # (B,)

    def _compute_joint_velocity_loss(
        self,
        joints: torch.Tensor,
        mask: Optional[torch.Tensor],
        prefix_joints: Optional[torch.Tensor] = None,
        target_joints: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute joint velocity matching loss.

        Penalizes deviation of predicted joint velocities from target velocities
        by measuring ||predicted_vel - target_vel||. If prefix_joints is provided,
        also computes velocity at the transition from prefix to prediction.

        Args:
            joints: (B, T, J, 3) joint positions (prediction frames)
            mask: Optional mask
            prefix_joints: (B, T_prefix, J, 3) optional prefix joint positions
                          for computing transition velocity
            target_joints: (B, T, J, 3) target joint positions for velocity matching

        Returns:
            (B,) per-sample loss
        """
        if joints.shape[1] < 2 and prefix_joints is None:
            return torch.zeros(joints.shape[0], device=joints.device)

        # Concatenate prefix and prediction joints for velocity computation
        if prefix_joints is not None:
            # Concatenate: [prefix_joints, joints] -> compute velocity across transition
            combined_joints = torch.cat([prefix_joints, joints], dim=1)
        else:
            combined_joints = joints

        # First-order finite difference (predicted velocity)
        pred_vel = combined_joints[:, 1:] - combined_joints[:, :-1]  # (B, T_combined-1, J, 3)

        # Compute target velocity if target_joints provided
        if target_joints is not None:
            if prefix_joints is not None:
                combined_target = torch.cat([prefix_joints, target_joints], dim=1)
            else:
                combined_target = target_joints
            target_vel = combined_target[:, 1:] - combined_target[:, :-1]  # (B, T_combined-1, J, 3)
            # Velocity difference: ||predicted_vel - target_vel||
            vel_diff = pred_vel - target_vel
            vel_diff_norm = torch.linalg.vector_norm(vel_diff, dim=-1)  # (B, T_combined-1, J)
        else:
            # Fallback: minimise predicted velocity magnitude (smoothness only)
            vel_diff_norm = torch.linalg.vector_norm(pred_vel, dim=-1)  # (B, T_combined-1, J)

        # Scale by fps for physical interpretation (m/s)
        scale = self.config.jitter_fps
        loss = vel_diff_norm.mean(dim=(1, 2)) * scale

        return loss

    def _compute_obj_velocity_loss(
        self,
        obj_pose: torch.Tensor,
        mask: Optional[torch.Tensor],
        prefix_obj_pose: Optional[torch.Tensor] = None,
        target_obj_pose: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute object trajectory velocity matching loss.

        Penalizes deviation of predicted object velocities from target velocities
        by measuring ||predicted_vel - target_vel||. If prefix_obj_pose is provided,
        also computes velocity at the transition from prefix to prediction.

        Note: When no prefix and no target is provided, skips frame 0 velocity
        because in displacement mode with x0_as_condition, frame 0 is zeros and
        vel[0] would be the displacement from x0, not actual velocity.

        Args:
            obj_pose: (B, T, num_objects, obj_slot_size) object poses
                      where last 3 dims of obj_slot_size are translation
            mask: Optional mask
            prefix_obj_pose: (B, T_prefix, num_objects, obj_slot_size) optional
                            prefix object poses for computing transition velocity
            target_obj_pose: (B, T, num_objects, obj_slot_size) target object poses
                            for velocity matching

        Returns:
            (B,) per-sample loss
        """
        # Extract object translations (last 3 dimensions of each slot)
        obj_trans = self._object_translation_from_pose(obj_pose)  # (B, T, num_objects, 3)

        if prefix_obj_pose is not None:
            prefix_trans = self._object_translation_from_pose(prefix_obj_pose)  # (B, T_prefix, num_objects, 3)
            combined_trans = torch.cat([prefix_trans, obj_trans], dim=1)
            # Compute predicted velocity over the entire combined sequence
            pred_vel = combined_trans[:, 1:] - combined_trans[:, :-1]

            # Compute target velocity if target_obj_pose provided
            if target_obj_pose is not None:
                target_trans = self._object_translation_from_pose(target_obj_pose)
                combined_target_trans = torch.cat([prefix_trans, target_trans], dim=1)
                target_vel = combined_target_trans[:, 1:] - combined_target_trans[:, :-1]
                vel_diff = pred_vel - target_vel
                vel_diff_norm = torch.linalg.vector_norm(vel_diff, dim=-1)
            else:
                vel_diff_norm = torch.linalg.vector_norm(pred_vel, dim=-1)
        else:
            # No prefix: skip frame 0 velocity (displacement mode artifact)
            if obj_pose.shape[1] < 3:
                return torch.zeros(obj_pose.shape[0], device=obj_pose.device)
            pred_vel = obj_trans[:, 2:] - obj_trans[:, 1:-1]  # (B, T-2, num_objects, 3)

            # Compute target velocity if target_obj_pose provided
            if target_obj_pose is not None:
                target_trans = self._object_translation_from_pose(target_obj_pose)
                target_vel = target_trans[:, 2:] - target_trans[:, 1:-1]  # (B, T-2, num_objects, 3)
                vel_diff = pred_vel - target_vel
                
                vel_diff_norm = torch.linalg.vector_norm(vel_diff, dim=-1)
            else:
                vel_diff_norm = torch.linalg.vector_norm(pred_vel, dim=-1)  # (B, T-2, num_objects)

        # Scale by fps for physical interpretation (m/s)
        scale = self.config.jitter_fps
        loss = vel_diff_norm.mean(dim=(1, 2)) * scale

        return loss

    def _compute_obj_rot_velocity_loss(
        self,
        obj_pose: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        prefix_obj_pose: Optional[torch.Tensor] = None,
        target_obj_pose: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Object rotation velocity matching loss.

        Mirrors _compute_joint_velocity_loss but operates on the rot6d features
        (dims 0:6) rather than 3D positions.  Frame-to-frame differences are
        computed on the 6D vectors directly and measured with vector_norm.

        Args:
            obj_pose:        (B, T, S, >=6) — rot6d is in dims 0:6 (prediction frames)
            mask:            Optional mask (currently unused, kept for API parity)
            prefix_obj_pose: (B, T_prefix, S, >=6) optional prefix for transition velocity
            target_obj_pose: (B, T, S, >=6) — GT rot6d; if None, smoothness-only mode

        Returns:
            (B,) per-sample loss
        """
        if obj_pose.shape[1] < 2 and prefix_obj_pose is None:
            return torch.zeros(obj_pose.shape[0], device=obj_pose.device, dtype=obj_pose.dtype)

        rot6d_pred = obj_pose[..., :6]  # (B, T, S, 6)

        if prefix_obj_pose is not None:
            rot6d_prefix = prefix_obj_pose[..., :6]  # (B, T_prefix, S, 6)
            combined_pred = torch.cat([rot6d_prefix, rot6d_pred], dim=1)
        else:
            combined_pred = rot6d_pred

        pred_vel = combined_pred[:, 1:] - combined_pred[:, :-1]  # (B, T_comb-1, S, 6)

        if target_obj_pose is not None:
            rot6d_gt = target_obj_pose[..., :6]  # (B, T, S, 6)
            if prefix_obj_pose is not None:
                combined_gt = torch.cat([rot6d_prefix, rot6d_gt], dim=1)
            else:
                combined_gt = rot6d_gt
            target_vel = combined_gt[:, 1:] - combined_gt[:, :-1]  # (B, T_comb-1, S, 6)
            vel_diff_norm = torch.linalg.vector_norm(pred_vel - target_vel, dim=-1)  # (B, T_comb-1, S)
        else:
            # Smoothness-only: minimise magnitude of predicted rotation velocity
            vel_diff_norm = torch.linalg.vector_norm(pred_vel, dim=-1)  # (B, T_comb-1, S)

        return vel_diff_norm.mean(dim=(1, 2)) * self.config.jitter_fps  # (B,)

    def _compute_root_velocity_loss(
        self,
        root_trans: torch.Tensor,
        mask: Optional[torch.Tensor],
        prefix_root_trans: Optional[torch.Tensor] = None,
        target_root_trans: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute root translation velocity matching loss.

        Penalizes deviation of predicted root velocity from target root velocity.
        If prefix_root_trans is provided, includes transition velocity from prefix
        into prediction.
        """
        if root_trans.shape[1] < 2 and prefix_root_trans is None:
            return torch.zeros(root_trans.shape[0], device=root_trans.device)

        if prefix_root_trans is not None:
            combined_root = torch.cat([prefix_root_trans, root_trans], dim=1)
        else:
            combined_root = root_trans

        pred_vel = combined_root[:, 1:] - combined_root[:, :-1]  # (B, T-1, 3)

        if target_root_trans is not None:
            if prefix_root_trans is not None:
                combined_target_root = torch.cat([prefix_root_trans, target_root_trans], dim=1)
            else:
                combined_target_root = target_root_trans
            target_vel = combined_target_root[:, 1:] - combined_target_root[:, :-1]
            vel_diff_norm = torch.linalg.vector_norm(pred_vel - target_vel, dim=-1)  # (B, T-1)
        else:
            vel_diff_norm = torch.linalg.vector_norm(pred_vel, dim=-1)  # (B, T-1)

        scale = self.config.jitter_fps
        return vel_diff_norm.mean(dim=1) * scale

    def _compute_boundary_velocity_loss(
        self,
        joints: torch.Tensor,
        obj_pose: torch.Tensor,
        root_trans: torch.Tensor,
        prefix_joints: torch.Tensor,
        prefix_obj_pose: torch.Tensor,
        prefix_root_trans: torch.Tensor,
        target_joints: torch.Tensor,
        target_obj_pose: torch.Tensor,
        target_root_trans: torch.Tensor,
    ) -> torch.Tensor:
        """
        Penalise mismatch between predicted and GT pose velocity at the
        prefix→prediction boundary.

        Covers all state: world-space joint positions (human pose + trajectory),
        object slot features (rotation + translation, 9D/18D), and root translation.

        For each component the loss is:
            || (pred[0] - prefix[-1]) - (target[0] - prefix[-1]) ||²
          = || pred[0] - target[0] ||²

        Using the detached prefix as the common reference keeps the loss equivalent
        to a single-frame L2 on predicted vs GT first frame, while framing it as a
        velocity ensures the model is not penalised for a globally shifted but
        internally consistent trajectory — it is penalised only for jumping away
        from where the prefix ended up relative to GT.

        Args:
            joints:            (B, T, J, 3)   predicted world-space joint positions
            obj_pose:          (B, T, S, D)   predicted object slot features
            root_trans:        (B, T, 3)      predicted root translation
            prefix_joints:     (B, T_p, J, 3)
            prefix_obj_pose:   (B, T_p, S, D)
            prefix_root_trans: (B, T_p, 3)
            target_joints:     (B, T, J, 3)   GT joint positions
            target_obj_pose:   (B, T, S, D)   GT object slot features
            target_root_trans: (B, T, 3)      GT root translation

        Returns:
            (B,) per-sample loss
        """
        anchor_j = prefix_joints[:, -1].detach()    # (B, J, 3)
        anchor_o = prefix_obj_pose[:, -1].detach()  # (B, S, D)
        anchor_r = prefix_root_trans[:, -1].detach()  # (B, 3)

        # Velocity at the boundary (single-frame delta)
        pred_vel_j = joints[:, 0] - anchor_j          # (B, J, 3)
        gt_vel_j   = target_joints[:, 0] - anchor_j

        pred_vel_r = root_trans[:, 0] - anchor_r      # (B, 3)
        gt_vel_r   = target_root_trans[:, 0] - anchor_r

        # For obj_pose: supervise the full slot (rot6d + translation) so both
        # rotation and translation jumps are penalised.
        pred_vel_o = obj_pose[:, 0] - anchor_o        # (B, S, D)
        gt_vel_o   = target_obj_pose[:, 0] - anchor_o

        scale = self.config.jitter_fps
        loss_j = (pred_vel_j - gt_vel_j).pow(2).mean(dim=(-2, -1)) * scale   # (B,)
        loss_r = (pred_vel_r - gt_vel_r).pow(2).mean(dim=-1) * scale          # (B,)
        loss_o = (pred_vel_o - gt_vel_o).pow(2).mean(dim=(-2, -1)) * scale    # (B,)

        return loss_j + loss_r + loss_o

    def _object_translation_from_pose(self, obj_pose: torch.Tensor) -> torch.Tensor:
        """Extract object world translation from slot representation.

        For 9D slots: dims 6:9 directly.
        For 18D slots: should have been resolved to 9D via _resolve_18d_obj_pose()
        before reaching this point.  If somehow called on raw 18D data, falls
        back to the free_trans branch (dims 12:15) as a safety net.
        """
        D = obj_pose.shape[-1]
        if D == SLOT18_SIZE:
            # Safety fallback — callers should use resolved 9D poses instead.
            return obj_pose[..., 12:15]
        if D >= 9:
            return obj_pose[..., 6:9]
        return obj_pose[..., -3:]

    def _object_rotation_from_pose(self, obj_pose: torch.Tensor) -> torch.Tensor:
        """Extract object rotation matrices from slot representation."""
        rot6d = obj_pose[..., :6]
        B, T, S = rot6d.shape[:3]
        rot = rotation_6d_to_matrix(rot6d.reshape(-1, 6))
        return rot.reshape(B, T, S, 3, 3)

    def _resolve_18d_obj_pose(
        self,
        obj_pose: torch.Tensor,
        joints: torch.Tensor,
        human_rot6d: torch.Tensor,
        wrist_global_rot_left: Optional[torch.Tensor] = None,
        wrist_global_rot_right: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Resolve 18D object slots to 9D by decoding the mixture translation.

        Args:
            obj_pose: (B, T, S, 18)
            joints:   (B, T, J, 3)
            human_rot6d: (B, T, num_bones, 6)
            wrist_global_rot_left:  (B, T, 3, 3) global wrist rotation (preferred).
                Gives stable wrist-relative encoding for rigid grasps. Falls back
                to local rot6d if None.
            wrist_global_rot_right: same for right wrist.

        Returns:
            obj_pose_9d: (B, T, S, 9), weights: (B, T, S, 3)
        """
        B, T, S = obj_pose.shape[:3]

        # --- Wrist positions from FK joints (detached) ---
        # Detach so object-related losses (lambda_fk_obj_trans_18d, obj_velocity)
        # cannot pull the human wrist toward the object through the wrist branch
        # of the decode. Gradients flow only through rel_l/r, weight_logits, and
        # free_trans. Hand attraction via dist/joint losses is handled separately.
        left_wrist_pos  = joints[:, :, self.left_wrist_ind,  :].detach().unsqueeze(2)  # (B, T, 1, 3)
        right_wrist_pos = joints[:, :, self.right_wrist_ind, :].detach().unsqueeze(2)

        # --- Wrist rotations: prefer global for stable rigid-grasp encoding ---
        if wrist_global_rot_left is not None:
            left_wrist_rot  = wrist_global_rot_left.detach().unsqueeze(2)   # (B, T, 1, 3, 3)
            right_wrist_rot = wrist_global_rot_right.detach().unsqueeze(2)
        else:
            left_wrist_rot = rotation_6d_to_matrix(
                human_rot6d[:, :, self.left_wrist_ind, :].detach()
            ).unsqueeze(2)
            right_wrist_rot = rotation_6d_to_matrix(
                human_rot6d[:, :, self.right_wrist_ind, :].detach()
            ).unsqueeze(2)

        # --- Decode world-space translation via mixture ---
        trans_world = decode_obj_translation_18d(
            obj_pose,
            wrist_pos_left=left_wrist_pos,
            wrist_rot_left=left_wrist_rot,
            wrist_pos_right=right_wrist_pos,
            wrist_rot_right=right_wrist_rot,
        )  # (B, T, S, 3)

        # --- Mixture weights (for loss / logging) ---
        weights = decode_obj_weights_18d(obj_pose)  # (B, T, S, 3)

        # --- Assemble canonical 9D slot ---
        rot6d = obj_pose[..., :6]  # (B, T, S, 6)
        obj_pose_9d = torch.cat([rot6d, trans_world], dim=-1)  # (B, T, S, 9)

        return obj_pose_9d, weights

    def _convert_obj_pose_to_absolute(
        self,
        obj_pose: Optional[torch.Tensor],
        obj_x0: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Convert displacement object translations (if enabled) to absolute space.

        Supports 9D, 12D, and 18D slot sizes via the centralized helper.
        """
        if obj_pose is None:
            return None
        if not self.config.use_object_displacement:
            return obj_pose
        if self.object_slot_size not in (SLOT9_SIZE, 12, SLOT18_SIZE):
            return obj_pose

        return convert_obj_pose_displacement_to_absolute(
            obj_pose,
            slot_size=self.object_slot_size,
            obj_x0=obj_x0,
            x0_as_condition=self.config.x0_as_condition,
        )

    def _convert_root_trans_to_absolute(
        self,
        root_trans: Optional[torch.Tensor],
        tfms_root_global: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Convert displacement root translations (if enabled) to absolute space."""
        if root_trans is None:
            return None
        if not self.config.use_root_displacement:
            return root_trans

        root_abs = root_trans.clone()

        if tfms_root_global is None:
            if not self._missing_tfm_root_warned:
                print(
                    "[FK Root] warning: use_root_displacement=True but tfms_root_global is missing; "
                    "using raw root displacement translations."
                )
                self._missing_tfm_root_warned = True
            return root_abs

        tfm = tfms_root_global.to(device=root_abs.device, dtype=root_abs.dtype)
        if tfm.ndim != 3 or tfm.shape[-2:] != (4, 4):
            raise ValueError(
                f"tfms_root_global must have shape (B, 4, 4), got {tuple(tfm.shape)}"
            )
        if tfm.shape[0] != root_abs.shape[0]:
            raise ValueError(
                f"tfms_root_global batch mismatch: expected {root_abs.shape[0]}, got {tfm.shape[0]}"
            )
        x0 = tfm[:, :3, 3]
        return root_abs + x0[:, None, :]

    def compute_total_loss(
        self, fk_results: Dict[str, torch.Tensor], train_step: Optional[Any] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute total weighted loss from FK results.

        Returns:
            total_loss: (B,) weighted sum of active losses
            loss_dict:  per-component detached scalars for logging
        """
        device = next(
            (v.device for v in fk_results.values() if isinstance(v, torch.Tensor)),
            torch.device("cpu"),
        )
        B = next(
            (v.shape[0] for v in fk_results.values() if isinstance(v, torch.Tensor)), 1
        )

        total_loss = torch.zeros(B, device=device)
        loss_dict = {}

        if "joint_position_loss" in fk_results:
            loss = fk_results["joint_position_loss"]
            loss_dict["fk_joint_position"] = loss.detach()
            if self.config.lambda_joint_position > 0:
                total_loss = total_loss + self.config.lambda_joint_position * loss

        if "joint_velocity_loss" in fk_results:
            loss = fk_results["joint_velocity_loss"]
            loss_dict["fk_joint_velocity"] = loss.detach()
            if self.config.lambda_joint_velocity > 0:
                total_loss = total_loss + self.config.lambda_joint_velocity * loss

        if "obj_velocity_loss" in fk_results:
            loss = fk_results["obj_velocity_loss"]
            loss_dict["fk_obj_velocity"] = loss.detach()
            if self.config.lambda_obj_velocity > 0:
                total_loss = total_loss + self.config.lambda_obj_velocity * loss

        if "obj_rot_velocity_loss" in fk_results:
            loss = fk_results["obj_rot_velocity_loss"]
            loss_dict["fk_obj_rot_velocity"] = loss.detach()
            if self.config.lambda_obj_rot_velocity > 0:
                total_loss = total_loss + self.config.lambda_obj_rot_velocity * loss

        if "root_velocity_loss" in fk_results:
            loss = fk_results["root_velocity_loss"]
            loss_dict["fk_root_velocity"] = loss.detach()
            if self.config.lambda_root_velocity > 0:
                total_loss = total_loss + self.config.lambda_root_velocity * loss

        if "boundary_velocity_loss" in fk_results:
            loss = fk_results["boundary_velocity_loss"]
            loss_dict["fk_boundary_velocity"] = loss.detach()
            if self.config.lambda_boundary_velocity > 0:
                total_loss = total_loss + self.config.lambda_boundary_velocity * loss

        if "dist_loss" in fk_results:
            loss = fk_results["dist_loss"]
            loss_dict["fk_dist"] = loss.detach()
            if self.config.lambda_dist > 0:
                total_loss = total_loss + self.config.lambda_dist * loss
        for sub in ("dist_approach_loss", "dist_pull_loss", "dist_pen_loss", "dist_obj_static_loss"):
            if sub in fk_results:
                loss_dict[f"fk_{sub}"] = fk_results[sub].detach()

        if "mixture_weight_loss" in fk_results:
            loss = fk_results["mixture_weight_loss"]
            loss_dict["fk_mixture_weight"] = loss.detach()
            if self.config.lambda_mixture_weight > 0:
                total_loss = total_loss + self.config.lambda_mixture_weight * loss

        if "obj_trans_18d_loss" in fk_results:
            loss = fk_results["obj_trans_18d_loss"]
            loss_dict["fk_obj_trans_18d"] = loss.detach()
            if self.config.lambda_obj_trans_18d > 0:
                total_loss = total_loss + self.config.lambda_obj_trans_18d * loss

        if "wrist_offset_loss" in fk_results:
            loss = fk_results["wrist_offset_loss"]
            loss_dict["fk_wrist_offset"] = loss.detach()
            if self.config.lambda_wrist_offset > 0:
                total_loss = total_loss + self.config.lambda_wrist_offset * loss

        # 18D mixture weight logging
        if "pred_obj_weights_18d" in fk_results:
            w = fk_results["pred_obj_weights_18d"]  # (B, T, S, 3)
            loss_dict["fk_obj_w_left"]  = w[..., 0].mean(dim=(1, 2)).detach()
            loss_dict["fk_obj_w_right"] = w[..., 1].mean(dim=(1, 2)).detach()
            loss_dict["fk_obj_w_free"]  = w[..., 2].mean(dim=(1, 2)).detach()
        if "target_obj_weights_18d" in fk_results:
            wt = fk_results["target_obj_weights_18d"]  # (B, T, S, 3)
            loss_dict["fk_obj_wt_left"]  = wt[..., 0].mean(dim=(1, 2)).detach()
            loss_dict["fk_obj_wt_right"] = wt[..., 1].mean(dim=(1, 2)).detach()
            loss_dict["fk_obj_wt_free"]  = wt[..., 2].mean(dim=(1, 2)).detach()

        return total_loss, loss_dict


def create_fk_wrapper_from_dataset(
    dataset,
    config: Optional[HumotoFKConfig] = None,
    device: str = "cuda",
) -> HumotoFKWrapper:
    """Factory function to create an FK wrapper from a HUMOTO dataset."""
    normalizer = dataset.normalizer
    bone_names = dataset.bone_names
    root_bone = getattr(dataset, "root_bone", "mixamorig:Hips")
    num_object_slots = getattr(dataset, "num_object_slots", 2)
    object_slot_size = getattr(dataset, "object_slot_size", 9)

    return HumotoFKWrapper(
        normalizer=normalizer,
        bone_names=bone_names,
        root_bone=root_bone,
        num_object_slots=num_object_slots,
        object_slot_size=object_slot_size,
        config=config,
        device=device,
    )
