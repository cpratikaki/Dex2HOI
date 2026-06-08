from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Batch as PyGBatch

from model.body_model_utils.geometry import (
    axis_angle_to_matrix,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)
from model.hoi.dist_loss import HandObjectDistLoss
from model.datasets.grab.grab_utils import load_mesh
from model.datasets.smpldata import SmplModelsFK
from model.normalizer import Normalizer
from model.skeletons.smplx_52 import SMPLX_JOINT_NAMES_52
from model.hoi.obj_slot_utils import (
    SLOT18_SIZE,
    compute_gt_mixture_weights,
    compute_gt_mixture_weights_fingertip,
)


@dataclass
class GrabGeomConfig:
    enabled: bool = False
    lambda_joint_velocity: float = 0.0
    lambda_joint_position: float = 0.0
    lambda_obj_velocity: float = 0.0
    lambda_obj_rot_velocity: float = 0.0
    lambda_root_velocity: float = 0.0
    n_simplify_hands: int = 500
    n_simplify_object: int = 2000
    object_translation_relative_to_root: bool = False
    use_object_displacement: bool = False
    use_root_displacement: bool = False
    x0_as_condition: bool = False
    object_point_scale: float = 1.0
    # Object slot size: 9 = legacy [rot6d|trans], 18 = wrist-mixture translation.
    # For 18D the base 9D (rot6d|free_trans) is in the feature_processor
    # slot; extra dims are appended: 18D adds 9 extra.
    object_slot_size: int = 9
    # ── HandObjectDistLoss (new comprehensive dist + pull + penetration) ────
    lambda_dist: float = 0.0              # master weight; 0 = disabled
    dist_tau_approach: float = 0.15       # approach gate radius (m)
    dist_tau_contact: float = 0.02        # contact pull gate radius (m)
    dist_gate_alpha: float = 80.0         # sigmoid sharpness for both gates
    dist_huber_delta: float = 0.05        # Huber delta for approach regression (m)
    dist_penetration_margin: float = 0.005  # surface buffer for penetration (m)
    dist_lambda_pull: float = 1.0         # pull weight inside HandObjectDistLoss
    dist_lambda_penetration: float = 0.5  # penetration weight inside HandObjectDistLoss
    dist_lambda_obj_static: float = 0.0   # no-contact object static loss weight
    # ── 18D mixture auxiliary losses ──────────────────────────────────────────
    # Supervised when object_slot_size=18 and target is available.
    #   mixture_weight: MSE between pred softmax([w_l, w_r, w_f]) and GT proximity weights
    #   obj_trans_18d:  MSE between mixture-decoded world translation and GT free_trans
    #   wrist_offset:   MSE between pred rel_left/rel_right and GT wrist-relative offsets
    lambda_mixture_weight: float = 0.0
    mixture_weight_contact_radius: float = 0.15  # metres — proximity gate for GT weight targets
    lambda_obj_trans_18d: float = 0.0
    lambda_wrist_offset: float = 0.0
    # ── FPS scale used for velocity / acceleration losses ─────────────────────
    jitter_fps: float = 20.0


class GrabGeomWrapper(nn.Module):
    """Training-time geometric losses for GRAB CPHOI."""

    def __init__(
        self,
        normalizer: Normalizer,
        feature_processor,
        pred_len: int,
        config: Optional[GrabGeomConfig] = None,
        device: str = "cuda",
    ):
        super().__init__()
        self.config = config or GrabGeomConfig()
        # Store independent normalization stats so moving this wrapper to CUDA
        # never mutates the dataset normalizer used by DataLoader workers.
        self.register_buffer("_norm_mean", normalizer.mean.clone())
        self.register_buffer("_norm_std", normalizer.std.clone())
        self._norm_disable = normalizer.disable
        self.feature_processor = feature_processor
        self.pred_len = pred_len
        self._device = device

        self.hand_inds = [
            i
            for i, name in enumerate(SMPLX_JOINT_NAMES_52)
            if (
                (name.startswith("left_") or name.startswith("right_"))
                and any(k in name for k in ("wrist", "thumb", "index", "middle", "ring", "pinky"))
            )
        ]
        self.fingertip_inds = [
            i
            for i, name in enumerate(SMPLX_JOINT_NAMES_52)
            if any(
                name.endswith(f"{hand}_{finger}3")
                for hand in ("left", "right")
                for finger in ("thumb", "index", "middle", "ring", "pinky")
            )
        ]
        self.left_fingertip_inds = [
            i for i, name in enumerate(SMPLX_JOINT_NAMES_52)
            if any(name == f"left_{f}3" for f in ("thumb", "index", "middle", "ring", "pinky"))
        ]
        self.right_fingertip_inds = [
            i for i, name in enumerate(SMPLX_JOINT_NAMES_52)
            if any(name == f"right_{f}3" for f in ("thumb", "index", "middle", "ring", "pinky"))
        ]
        self._left_wrist_ind  = SMPLX_JOINT_NAMES_52.index("left_wrist")   # 20
        self._right_wrist_ind = SMPLX_JOINT_NAMES_52.index("right_wrist")  # 21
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

        self._mesh_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._smpl_fk_cache: Dict[int, SmplModelsFK] = {}
        self._warned_missing_contact_targets = False
        self._warned_missing_joint_targets = False
        self._warned_dist_skip = False

        if device:
            self.to(device)

    def _get_smpl_fk(self, seq_len: int) -> SmplModelsFK:
        if seq_len not in self._smpl_fk_cache:
            self._smpl_fk_cache[seq_len] = SmplModelsFK.create(
                "smplx", seq_len, device=self._device
            )
        return self._smpl_fk_cache[seq_len]

    def _get_feature_span(self, feature_name: str) -> Optional[Tuple[int, int]]:
        start = 0
        for feat, size in zip(self.feature_processor.features, self.feature_processor.sizes):
            end = start + int(size)
            if feat.value == feature_name:
                return start, end
            start = end
        return None

    def _restore_absolute_from_displacement(
        self,
        sample_denorm: torch.Tensor,  # (B, T, F)
        tfms_root_global: Optional[torch.Tensor] = None,  # (B, 4, 4) — kept for backward compat
        obj_x0: Optional[torch.Tensor] = None,  # (B, 3) or (B, 1, 3)
        root_x0: Optional[torch.Tensor] = None,  # (B, 3) raw feature value at frame 0
    ) -> torch.Tensor:
        out = sample_denorm.clone()

        if self.config.use_root_displacement:
            root_span = self._get_feature_span("root_trans_global")
            if root_span is not None:
                r0, r1 = root_span
                if self.config.x0_as_condition:
                    # Prefer root_x0 (raw feature, consistent with displacement encoding).
                    # Fall back to tfms_root_global[:, :3, 3] only if root_x0 is unavailable.
                    if root_x0 is not None:
                        _rx0 = root_x0  # (B, 3)
                        out[:, :, r0:r1] = out[:, :, r0:r1] + _rx0[:, None, :]
                    elif tfms_root_global is not None and tfms_root_global.ndim == 3:
                        _rx0 = tfms_root_global[:, :3, 3]  # (B, 3) — legacy path
                        out[:, :, r0:r1] = out[:, :, r0:r1] + _rx0[:, None, :]
                else:
                    x0_root = out[:, 0:1, r0:r1].clone()
                    out[:, 1:, r0:r1] = out[:, 1:, r0:r1] + x0_root
            else:
                # Backward compatibility for root-height-only displacement.
                h_span = self._get_feature_span("root_height")
                if h_span is not None:
                    h0, h1 = h_span
                    if self.config.x0_as_condition:
                        if root_x0 is not None:
                            out[:, :, h0:h1] = out[:, :, h0:h1] + root_x0[:, 2:3]
                        elif tfms_root_global is not None and tfms_root_global.ndim == 3:
                            root_x0_z = tfms_root_global[:, :3, 3][:, 2:3]
                            out[:, :, h0:h1] = out[:, :, h0:h1] + root_x0_z[:, None, :]
                    else:
                        x0_h = out[:, 0:1, h0:h1].clone()
                        out[:, 1:, h0:h1] = out[:, 1:, h0:h1] + x0_h

        if self.config.use_object_displacement:
            obj_span = self._get_feature_span("object_trans_global")
            if obj_span is not None:
                t0, t1 = obj_span
                if self.config.x0_as_condition:
                    if obj_x0 is not None:
                        if obj_x0.ndim == 3 and obj_x0.shape[1] == 1:
                            obj_x0 = obj_x0[:, 0, :]
                        if obj_x0.ndim == 2 and obj_x0.shape[-1] == 3:
                            out[:, :, t0:t1] = out[:, :, t0:t1] + obj_x0[:, None, :]
                else:
                    x0_obj = out[:, 0:1, t0:t1].clone()
                    out[:, 1:, t0:t1] = out[:, 1:, t0:t1] + x0_obj

        return out

    def _decode(
        self,
        motion: torch.Tensor,
        tfm_processor: torch.Tensor,
        tfms_root_global: Optional[torch.Tensor] = None,
        obj_x0: Optional[torch.Tensor] = None,
        root_x0: Optional[torch.Tensor] = None,
    ):
        sample = motion[:, :, 0, :].permute(0, 2, 1)  # (B, T, D)
        if self._norm_disable:
            sample_denorm = sample
        else:
            sample_denorm = sample * self._norm_std + self._norm_mean
        sample_denorm = self._restore_absolute_from_displacement(
            sample_denorm,
            tfms_root_global=tfms_root_global,
            obj_x0=obj_x0,
            root_x0=root_x0,
        )

        # For 18D, compute base feature width and extract extra dims
        base_dim = None
        if self.config.object_slot_size == SLOT18_SIZE:
            base_dim = sum(int(s) for s in self.feature_processor.sizes)

        smpldata_lst = []
        for i in range(sample_denorm.shape[0]):
            tfm = tfm_processor[i] if tfm_processor is not None else None
            smpldata = self.feature_processor.decode(sample_denorm[i], tfm)
            if (
                self.config.object_translation_relative_to_root
                and getattr(smpldata, "trans_obj", None) is not None
                and getattr(smpldata, "trans", None) is not None
            ):
                smpldata.trans_obj = smpldata.trans_obj + smpldata.trans
            # Store extra 18D dims (rel_left, rel_right, weight_logits) for later mixture decode
            if base_dim is not None and sample_denorm.shape[-1] >= base_dim + 9:
                extra = sample_denorm[i, :, base_dim:base_dim + 9]  # (T, 9)
                smpldata._18d_rel_left = extra[:, 0:3]
                smpldata._18d_rel_right = extra[:, 3:6]
                smpldata._18d_weight_logits = extra[:, 6:9]
            smpldata_lst.append(smpldata)
        return smpldata_lst

    def _load_object_mesh(self, object_name: str) -> Tuple[torch.Tensor, torch.Tensor]:
        if object_name in self._mesh_cache:
            return self._mesh_cache[object_name]
        v_np, f_np = load_mesh(
            object_name, n_simplify_faces=self.config.n_simplify_object
        )
        verts = torch.from_numpy(v_np).float().to(self._device)
        faces = torch.from_numpy(f_np).long().to(self._device)
        self._mesh_cache[object_name] = (verts, faces)
        return verts, faces

    def forward(
        self,
        model_output: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        prefix: Optional[torch.Tensor] = None,
        target: Optional[torch.Tensor] = None,
        obj_points_list: Optional[List[Any]] = None,
        obj_points: Optional[Any] = None,
        obj_mask: Optional[torch.Tensor] = None,
        metadata: Optional[List[Dict[str, Any]]] = None,
        tfm_processor: Optional[torch.Tensor] = None,
        tfms_root_global: Optional[torch.Tensor] = None,
        obj_x0: Optional[torch.Tensor] = None,
        root_x0: Optional[torch.Tensor] = None,
        model_y: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> Dict[str, torch.Tensor]:
        results: Dict[str, torch.Tensor] = {}
        if not self.config.enabled:
            return results

        B = model_output.shape[0]
        z = torch.zeros(B, device=model_output.device, dtype=model_output.dtype)
        # Decide what computations are required by the currently active FK terms.
        need_joint_velocity = self.config.lambda_joint_velocity > 0
        need_joint_position = self.config.lambda_joint_position > 0
        need_obj_velocity = self.config.lambda_obj_velocity > 0
        need_obj_rot_velocity = self.config.lambda_obj_rot_velocity > 0
        need_root_velocity = self.config.lambda_root_velocity > 0
        need_dist_loss = self.dist_loss is not None
        need_18d_losses = (
            self.config.object_slot_size == SLOT18_SIZE
            and target is not None
            and (
                self.config.lambda_mixture_weight > 0
                or self.config.lambda_obj_trans_18d > 0
                or self.config.lambda_wrist_offset > 0
            )
        )

        need_any = (
            need_joint_velocity
            or need_obj_velocity
            or need_obj_rot_velocity
            or need_root_velocity
            or need_dist_loss
            or need_18d_losses
        )
        if not need_any:
            results["joint_velocity_loss"] = z
            results["obj_velocity_loss"] = z
            results["root_velocity_loss"] = z
            results["dist_loss"] = z
            return results

        # Decode is required for every active term.
        if tfm_processor is None:
            results["joint_velocity_loss"] = z
            results["obj_velocity_loss"] = z
            results["root_velocity_loss"] = z
            results["dist_loss"] = z
            return results
        pred_smpl = self._decode(
            model_output,
            tfm_processor,
            tfms_root_global=tfms_root_global,
            obj_x0=obj_x0,
            root_x0=root_x0,
        )
        seq_len = len(pred_smpl[0])

        need_18d_decode = self.config.object_slot_size == SLOT18_SIZE
        need_joints = need_joint_velocity or need_joint_position or need_dist_loss or need_18d_decode
        pred_joints = None
        if need_joints:
            smpl_fk = self._get_smpl_fk(seq_len)
            pred_smpl_out = smpl_fk.smpldata_to_smpl_output_batch(pred_smpl)
            pred_joints = torch.stack([so.joints for so in pred_smpl_out], dim=0)

            # ── 18D wrist-mixture decode: override trans_obj on predicted smpldata ─
            if self.config.object_slot_size == SLOT18_SIZE and pred_joints is not None:
                for b in range(B):
                    sd = pred_smpl[b]
                    if not hasattr(sd, "_18d_weight_logits"):
                        continue
                    # Detach wrist position/rotation so object-related losses
                    # (lambda_fk_obj_trans_18d) cannot pull the human pose toward
                    # the object through the wrist branches of the decode.
                    # Gradients flow only through rel_l/r, weight_logits, and free_trans.
                    wrist_pos_l = pred_joints[b, :, self._left_wrist_ind, :].detach()   # (T, 3)
                    wrist_pos_r = pred_joints[b, :, self._right_wrist_ind, :].detach()  # (T, 3)
                    # Local wrist rotations (consistent with dataset encoding)
                    wrist_rot_l = axis_angle_to_matrix(sd.poses[:, self._left_wrist_ind * 3:(self._left_wrist_ind + 1) * 3]).detach()
                    wrist_rot_r = axis_angle_to_matrix(sd.poses[:, self._right_wrist_ind * 3:(self._right_wrist_ind + 1) * 3]).detach()
                    weights = torch.softmax(sd._18d_weight_logits, dim=-1)  # (T, 3)
                    cand_l = wrist_pos_l + torch.einsum("tij,tj->ti", wrist_rot_l, sd._18d_rel_left)
                    cand_r = wrist_pos_r + torch.einsum("tij,tj->ti", wrist_rot_r, sd._18d_rel_right)
                    free_trans = sd.trans_obj  # currently = free_trans from feature_processor
                    sd.trans_obj = (
                        weights[:, 0:1] * cand_l
                        + weights[:, 1:2] * cand_r
                        + weights[:, 2:3] * free_trans
                    )

                pred_obj_weights_18d = self._stack_18d_weights(pred_smpl)
                if pred_obj_weights_18d is not None:
                    results["pred_obj_weights_18d"] = pred_obj_weights_18d

        target_smpl = None
        if (
            target is not None
            and (need_joint_velocity or need_obj_velocity or need_obj_rot_velocity or need_root_velocity or need_dist_loss or need_18d_losses)
        ):
            target_smpl = self._decode(
                target,
                tfm_processor,
                tfms_root_global=tfms_root_global,
                obj_x0=obj_x0,
                root_x0=root_x0,
            )

        target_joints_all = (
            self._decode_smpl_joints(target_smpl)
            if target_smpl is not None and (need_joint_velocity or need_dist_loss or need_18d_losses)
            else None
        )
        target_obj_weights_18d = self._compute_gt_obj_mixture_weights(
            target_smpl,
            target_joints_all,
            obj_points_list=obj_points_list,
            obj_points=obj_points,
        )
        if target_obj_weights_18d is not None:
            results["target_obj_weights_18d"] = target_obj_weights_18d

        prefix_smpl = None
        if (
            prefix is not None
            and (need_joint_velocity or need_obj_velocity or need_root_velocity or need_obj_rot_velocity)
        ):
            prefix_smpl = self._decode(
                prefix,
                tfm_processor,
                tfms_root_global=tfms_root_global,
                obj_x0=obj_x0,
                root_x0=root_x0,
            )

        if need_joint_velocity:
            target_joints = target_joints_all
            prefix_joints = self._decode_smpl_joints(prefix_smpl) if prefix_smpl else None
            results["joint_velocity_loss"] = self._compute_joint_velocity_loss(
                pred_joints, prefix_joints=prefix_joints, target_joints=target_joints
            )
        else:
            results["joint_velocity_loss"] = z

        if need_joint_position and pred_joints is not None and target_joints_all is not None:
            results["joint_position_loss"] = self._compute_joint_position_loss(
                pred_joints, target_joints_all, mask=None
            )
        else:
            results["joint_position_loss"] = z

        if need_obj_velocity:
            pred_obj_trans = self._stack_attr(pred_smpl, "trans_obj")
            target_obj_trans = (
                self._stack_attr(target_smpl, "trans_obj") if target_smpl else None
            )
            prefix_obj_trans = (
                self._stack_attr(prefix_smpl, "trans_obj") if prefix_smpl else None
            )
            results["obj_velocity_loss"] = self._compute_obj_velocity_loss(
                pred_obj_trans,
                prefix_obj_trans=prefix_obj_trans,
                target_obj_trans=target_obj_trans,
            )
        else:
            results["obj_velocity_loss"] = z

        if need_obj_rot_velocity:
            results["obj_rot_velocity_loss"] = self._compute_obj_rot_velocity_loss(
                pred_smpl, target_smpl=target_smpl, prefix_smpl=prefix_smpl
            )
        else:
            results["obj_rot_velocity_loss"] = z

        if need_root_velocity:
            pred_root_trans = self._stack_attr(pred_smpl, "trans")
            target_root_trans = (
                self._stack_attr(target_smpl, "trans") if target_smpl else None
            )
            prefix_root_trans = (
                self._stack_attr(prefix_smpl, "trans") if prefix_smpl else None
            )
            results["root_velocity_loss"] = self._compute_root_velocity_loss(
                pred_root_trans,
                prefix_root_trans=prefix_root_trans,
                target_root_trans=target_root_trans,
            )
        else:
            results["root_velocity_loss"] = z

        # ── 18D auxiliary losses ───────────────────────────────────────────────
        if need_18d_losses and target_smpl is not None:
            mw_loss    = z.clone()
            trans_loss = z.clone()
            off_loss   = z.clone()
            rot_loss   = z.clone()
            for b in range(B):
                pd  = pred_smpl[b]
                tgt = target_smpl[b]
                if not hasattr(pd, "_18d_weight_logits"):
                    continue
                # 1. Mixture weight supervision
                if self.config.lambda_mixture_weight > 0 and target_obj_weights_18d is not None:
                    gt_weights    = target_obj_weights_18d[b, :, 0, :]                      # (T, 3)
                    pred_weights  = torch.softmax(pd._18d_weight_logits, dim=-1)            # (T, 3)
                    mw_loss[b]    = (pred_weights - gt_weights).pow(2).mean()
                # 2. Mixture-decoded world translation vs GT free_trans
                if self.config.lambda_obj_trans_18d > 0:
                    if pd.trans_obj is not None and tgt.trans_obj is not None:
                        trans_loss[b] = (pd.trans_obj - tgt.trans_obj).pow(2).sum(dim=-1).mean()
                # 3. Wrist-relative offset supervision — contact-gated.
                # Only apply when GT says the hand is near the object (w_free < 1).
                # Using (1 - w_free) = w_left + w_right as a soft contact gate
                # prevents rel_l/r from being pushed toward obj_center on every
                # frame and stops the wrist-branch from encoding object position
                # in non-contact frames.
                if self.config.lambda_wrist_offset > 0 and hasattr(tgt, "_18d_rel_left"):
                    raw_off = (
                        (pd._18d_rel_left  - tgt._18d_rel_left ).pow(2).sum(dim=-1)
                        + (pd._18d_rel_right - tgt._18d_rel_right).pow(2).sum(dim=-1)
                    ) / 2.0                                                  # (T,)
                    if target_obj_weights_18d is not None:
                        # w_free close to 1 → far from contact → gate ≈ 0
                        contact_gate = (1.0 - target_obj_weights_18d[b, :, 0, 2]).clamp(min=0.0)  # (T,)
                        denom = contact_gate.sum().clamp(min=1e-6)
                        off_loss[b] = (raw_off * contact_gate).sum() / denom
                    else:
                        off_loss[b] = raw_off.mean()
            results["mixture_weight_loss"] = mw_loss
            results["obj_trans_18d_loss"]  = trans_loss
            results["wrist_offset_loss"]   = off_loss

        # ── HandObjectDistLoss (dist approach + contact pull + penetration) ──
        if need_dist_loss:
            points_slots = obj_points_list
            if points_slots is None and obj_points is not None:
                points_slots = [obj_points]

            pred_obj_pose  = self._smpl_obj_pose_to_slot9(pred_smpl)
            tgt_obj_pose   = self._smpl_obj_pose_to_slot9(target_smpl)
            target_joints  = target_joints_all

            if (
                pred_obj_pose is not None
                and tgt_obj_pose is not None
                and pred_joints is not None
                and target_joints is not None
                and points_slots
            ):
                slot_mask = (
                    obj_mask[:, :1].bool()
                    if obj_mask is not None
                    else torch.ones((B, 1), device=pred_joints.device, dtype=torch.bool)
                )
                dist_out = self.dist_loss.compute(
                    pred_joints=pred_joints,
                    gt_joints=target_joints,
                    obj_pose_pred=pred_obj_pose,
                    obj_pose_gt=tgt_obj_pose,
                    obj_points_list=points_slots,
                    obj_mask=slot_mask,
                    frame_mask=mask,
                    object_point_scale=self.config.object_point_scale,
                )
                # Store sub-terms for logging and the weighted total for training
                results["dist_loss"]            = dist_out["total"]
                results["dist_approach_loss"]   = dist_out["dist"]
                results["dist_pull_loss"]       = dist_out["pull"]
                results["dist_pen_loss"]        = dist_out["penetration"]
                results["dist_obj_static_loss"] = dist_out["obj_static"]
            else:
                results["dist_loss"]            = z
                results["dist_approach_loss"]   = z
                results["dist_pull_loss"]       = z
                results["dist_pen_loss"]        = z
                results["dist_obj_static_loss"] = z
        else:
            results["dist_loss"]            = z
            results["dist_approach_loss"]   = z
            results["dist_pull_loss"]       = z
            results["dist_pen_loss"]        = z
            results["dist_obj_static_loss"] = z

        return results

    def _decode_smpl_joints(self, smpl_list) -> Optional[torch.Tensor]:
        if smpl_list is None or len(smpl_list) == 0:
            return None

        has_explicit_joint_channels = any(
            getattr(f, "value", None) == "joints"
            for f in getattr(self.feature_processor, "features", [])
        )

        # Reduced representations (e.g. "humoto") may carry placeholder joints
        # in decoded SmplData. In that case, always recompute joints via SMPL FK.
        if not has_explicit_joint_channels:
            seq_len = len(smpl_list[0])
            smpl_fk = self._get_smpl_fk(seq_len)
            smpl_out = smpl_fk.smpldata_to_smpl_output_batch(smpl_list)
            return torch.stack([so.joints for so in smpl_out], dim=0)

        first_j = getattr(smpl_list[0], "joints", None)
        if first_j is not None:
            try:
                return torch.stack([sd.joints for sd in smpl_list], dim=0)
            except Exception:
                pass

        seq_len = len(smpl_list[0])
        smpl_fk = self._get_smpl_fk(seq_len)
        smpl_out = smpl_fk.smpldata_to_smpl_output_batch(smpl_list)
        return torch.stack([so.joints for so in smpl_out], dim=0)

    def _stack_attr(self, smpl_list, attr: str) -> Optional[torch.Tensor]:
        if smpl_list is None or len(smpl_list) == 0:
            return None
        vals = [getattr(sd, attr, None) for sd in smpl_list]
        if any(v is None for v in vals):
            return None
        try:
            return torch.stack(vals, dim=0)
        except Exception:
            return None

    def _obj_points_to_tensor(
        self, obj_points: Any, B: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Convert object point representation to (B, N, 3) tensor."""
        if isinstance(obj_points, torch.Tensor):
            pts = obj_points.to(device=device, dtype=dtype)
        elif isinstance(obj_points, PyGBatch) or (
            hasattr(obj_points, "pos") and hasattr(obj_points, "ptr")
        ):
            counts = (obj_points.ptr[1:] - obj_points.ptr[:-1]).tolist()
            pts = torch.stack(torch.split(obj_points.pos, counts, dim=0), dim=0)
            pts = pts.to(device=device, dtype=dtype)
        else:
            raise ValueError("Unsupported obj_points type for dist loss.")

        if pts.ndim == 2:
            pts = pts.unsqueeze(0).expand(B, -1, -1)
        if pts.shape[0] != B:
            raise ValueError(
                f"Object points batch mismatch: expected {B}, got {pts.shape[0]}"
            )
        if pts.shape[-1] != 3:
            raise ValueError(f"Object points must have xyz last dim, got {pts.shape}")
        return pts

    def _obj_normals_to_tensor(
        self, obj_points: Any, B: int, device: torch.device, dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        """
        Extract surface normals from object point representation → (B, N, 3).
        Returns None if the data has no normal attribute.
        """
        if isinstance(obj_points, PyGBatch) or (
            hasattr(obj_points, "normal") and hasattr(obj_points, "ptr")
        ):
            if not hasattr(obj_points, "normal") or obj_points.normal is None:
                return None
            counts = (obj_points.ptr[1:] - obj_points.ptr[:-1]).tolist()
            nrm = torch.stack(torch.split(obj_points.normal, counts, dim=0), dim=0)
            nrm = nrm.to(device=device, dtype=dtype)
        elif isinstance(obj_points, torch.Tensor):
            # Plain tensor — no normals available
            return None
        else:
            return None

        if nrm.ndim == 2:
            nrm = nrm.unsqueeze(0).expand(B, -1, -1)
        if nrm.shape[0] != B:
            return None
        return nrm   # (B, N, 3)

    def _smpl_obj_pose_to_slot9(self, smpl_list: Sequence[Any]) -> Optional[torch.Tensor]:
        """Convert decoded SmplData object pose to (B, T, 1, 9) [rot6d+trans]."""
        if smpl_list is None or len(smpl_list) == 0:
            return None
        if any(
            getattr(sd, "poses_obj", None) is None or getattr(sd, "trans_obj", None) is None
            for sd in smpl_list
        ):
            return None

        rot6d_list = []
        trans_list = []
        for sd in smpl_list:
            rotmat = axis_angle_to_matrix(sd.poses_obj)
            rot6d = matrix_to_rotation_6d(rotmat)
            rot6d_list.append(rot6d)
            trans_list.append(sd.trans_obj)
        rot6d_bt = torch.stack(rot6d_list, dim=0)  # (B, T, 6)
        trans_bt = torch.stack(trans_list, dim=0)  # (B, T, 3)
        return torch.cat([rot6d_bt, trans_bt], dim=-1).unsqueeze(2)  # (B, T, 1, 9)

    def _stack_18d_weights(self, smpl_list: Sequence[Any]) -> Optional[torch.Tensor]:
        """Return decoded 18D mixture weights as (B, T, 1, 3)."""
        if smpl_list is None or len(smpl_list) == 0:
            return None

        weights = []
        for sd in smpl_list:
            logits = getattr(sd, "_18d_weight_logits", None)
            if logits is None:
                return None
            weights.append(torch.softmax(logits, dim=-1))

        return torch.stack(weights, dim=0).unsqueeze(2)

    def _compute_gt_obj_mixture_weights(
        self,
        smpl_list: Sequence[Any],
        joints: Optional[torch.Tensor],
        obj_points_list: Optional[List[Any]] = None,
        obj_points: Optional[Any] = None,
    ) -> Optional[torch.Tensor]:
        """Compute GT hand/free weights as (B, T, 1, 3).

        Uses fingertip-to-surface distances when object points are available and
        falls back to the legacy wrist-center proxy otherwise.
        """
        if (
            joints is None
            or smpl_list is None
            or len(smpl_list) == 0
            or self.config.object_slot_size != SLOT18_SIZE
        ):
            return None

        tgt_obj_pose = self._smpl_obj_pose_to_slot9(smpl_list)
        if tgt_obj_pose is None:
            return None

        tgt_obj_trans = tgt_obj_pose[:, :, 0, 6:9]  # (B, T, 3)
        tgt_wrist_l = joints[:, :, self._left_wrist_ind, :]
        tgt_wrist_r = joints[:, :, self._right_wrist_ind, :]

        points_slots = obj_points_list
        if points_slots is None and obj_points is not None:
            points_slots = [obj_points]

        gt_weights = None
        if points_slots and self.left_fingertip_inds and self.right_fingertip_inds:
            try:
                B, T = tgt_obj_trans.shape[:2]
                device, dtype = tgt_obj_trans.device, tgt_obj_trans.dtype
                pts_local = self._obj_points_to_tensor(points_slots[0], B, device, dtype)
                if self.config.object_point_scale != 1.0:
                    pts_local = pts_local * self.config.object_point_scale

                rot_gt = rotation_6d_to_matrix(
                    tgt_obj_pose[:, :, 0, :6].reshape(-1, 6)
                ).reshape(B, T, 3, 3)
                pts_world = (
                    torch.einsum("btij,bnj->btni", rot_gt, pts_local)
                    + tgt_obj_trans.unsqueeze(2)
                )

                tgt_ltips = joints[:, :, self.left_fingertip_inds, :]
                tgt_rtips = joints[:, :, self.right_fingertip_inds, :]
                gt_weights = compute_gt_mixture_weights_fingertip(
                    pts_world.reshape(B * T, -1, 3),
                    tgt_ltips.reshape(B * T, -1, 3),
                    tgt_rtips.reshape(B * T, -1, 3),
                    contact_radius=self.config.mixture_weight_contact_radius,
                ).reshape(B, T, 3)
            except Exception:
                gt_weights = None

        if gt_weights is None:
            gt_weights = compute_gt_mixture_weights(
                tgt_obj_trans,
                tgt_wrist_l,
                tgt_wrist_r,
                contact_radius=self.config.mixture_weight_contact_radius,
            )

        return gt_weights.unsqueeze(2)

    def _compute_joint_velocity_loss(
        self,
        joints: Optional[torch.Tensor],
        prefix_joints: Optional[torch.Tensor] = None,
        target_joints: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if joints is None:
            bs = (
                prefix_joints.shape[0]
                if prefix_joints is not None
                else (target_joints.shape[0] if target_joints is not None else 1)
            )
            device = (
                prefix_joints.device
                if prefix_joints is not None
                else (target_joints.device if target_joints is not None else self._norm_mean.device)
            )
            return torch.zeros(bs, device=device)

        if joints.shape[1] < 2 and prefix_joints is None:
            return torch.zeros(joints.shape[0], device=joints.device, dtype=joints.dtype)

        combined_joints = (
            torch.cat([prefix_joints, joints], dim=1)
            if prefix_joints is not None
            else joints
        )
        pred_vel = combined_joints[:, 1:] - combined_joints[:, :-1]

        if target_joints is not None:
            combined_target = (
                torch.cat([prefix_joints, target_joints], dim=1)
                if prefix_joints is not None
                else target_joints
            )
            target_vel = combined_target[:, 1:] - combined_target[:, :-1]
            vel_norm = torch.sqrt((pred_vel - target_vel).square().sum(dim=-1) + 1e-10)
        else:
            vel_norm = torch.sqrt(pred_vel.square().sum(dim=-1) + 1e-10)

        return vel_norm.mean(dim=(1, 2)) * self.config.jitter_fps

    def _compute_joint_position_loss(self, joints, target_joints, mask):
        loss = (joints - target_joints).pow(2).sum(dim=-1)  # (B, T, J)
        if mask is not None:
            m = mask.reshape(mask.shape[0], -1)[:, :loss.shape[1]].float()
            loss = loss * (1.0 - m.unsqueeze(-1))
        return loss.mean(dim=(1, 2))  # (B,)

    def _compute_obj_velocity_loss(
        self,
        obj_trans: Optional[torch.Tensor],
        prefix_obj_trans: Optional[torch.Tensor] = None,
        target_obj_trans: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if obj_trans is None:
            bs = (
                prefix_obj_trans.shape[0]
                if prefix_obj_trans is not None
                else (target_obj_trans.shape[0] if target_obj_trans is not None else 1)
            )
            device = (
                prefix_obj_trans.device
                if prefix_obj_trans is not None
                else (target_obj_trans.device if target_obj_trans is not None else self._norm_mean.device)
            )
            return torch.zeros(bs, device=device)

        if obj_trans.shape[1] < 2 and prefix_obj_trans is None:
            return torch.zeros(obj_trans.shape[0], device=obj_trans.device, dtype=obj_trans.dtype)

        if prefix_obj_trans is not None:
            combined_trans = torch.cat([prefix_obj_trans, obj_trans], dim=1)
        else:
            combined_trans = obj_trans
        pred_vel = combined_trans[:, 1:] - combined_trans[:, :-1]

        if target_obj_trans is not None:
            combined_target = (
                torch.cat([prefix_obj_trans, target_obj_trans], dim=1)
                if prefix_obj_trans is not None
                else target_obj_trans
            )
            target_vel = combined_target[:, 1:] - combined_target[:, :-1]
            vel_norm = torch.sqrt((pred_vel - target_vel).square().sum(dim=-1) + 1e-10)
        else:
            vel_norm = torch.sqrt(pred_vel.square().sum(dim=-1) + 1e-10)

        return vel_norm.mean(dim=1) * self.config.jitter_fps

    def _compute_obj_rot_velocity_loss(
        self,
        pred_smpl: Sequence[Any],
        target_smpl: Optional[Sequence[Any]] = None,
        prefix_smpl: Optional[Sequence[Any]] = None,
    ) -> torch.Tensor:
        """Object rotation velocity matching loss.

        Supervises the frame-to-frame change in the predicted object rotation
        matrix to match the GT change.  Uses squared Frobenius norm of
        (ΔR_pred − ΔR_gt) averaged over time and scaled by fps.

        Works with both 9D (legacy) and 18D slots; after mixture decode
        sd.poses_obj holds the final axis-angle rotation, so the supervision
        is always on the fully decoded world-frame object rotation.

        When prefix_smpl is provided, the last prefix frame is prepended to
        cover the boundary between prefix and prediction for AR generation.
        """
        if not pred_smpl or any(getattr(sd, "poses_obj", None) is None for sd in pred_smpl):
            bs = len(pred_smpl) if pred_smpl else 1
            return torch.zeros(bs, device=self._norm_mean.device)

        R_pred = torch.stack(
            [axis_angle_to_matrix(sd.poses_obj) for sd in pred_smpl], dim=0
        )  # (B, T, 3, 3)

        # Prepend last prefix frame to cover the boundary between prefix and prediction.
        if prefix_smpl is not None and all(getattr(sd, "poses_obj", None) is not None for sd in prefix_smpl):
            R_prefix = torch.stack(
                [axis_angle_to_matrix(sd.poses_obj) for sd in prefix_smpl], dim=0
            )  # (B, T_pre, 3, 3)
            R_pred = torch.cat([R_prefix[:, -1:], R_pred], dim=1)   # (B, T+1, 3, 3)

        dR_pred = R_pred[:, 1:] - R_pred[:, :-1]  # (B, T-1 or T, 3, 3)

        if (
            target_smpl is not None
            and all(getattr(sd, "poses_obj", None) is not None for sd in target_smpl)
        ):
            R_gt = torch.stack(
                [axis_angle_to_matrix(sd.poses_obj) for sd in target_smpl], dim=0
            )  # (B, T, 3, 3)
            if prefix_smpl is not None and all(getattr(sd, "poses_obj", None) is not None for sd in prefix_smpl):
                R_gt = torch.cat([R_prefix[:, -1:].detach(), R_gt], dim=1)
            dR_gt = R_gt[:, 1:] - R_gt[:, :-1]
            diff = (dR_pred - dR_gt).pow(2).sum(dim=(-1, -2))  # (B, T-1)
        else:
            diff = dR_pred.pow(2).sum(dim=(-1, -2))  # (B, T-1) — smoothness only

        return diff.mean(dim=1) * self.config.jitter_fps  # (B,)

    def _compute_root_velocity_loss(
        self,
        root_trans: Optional[torch.Tensor],
        prefix_root_trans: Optional[torch.Tensor] = None,
        target_root_trans: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if root_trans is None:
            bs = (
                prefix_root_trans.shape[0]
                if prefix_root_trans is not None
                else (target_root_trans.shape[0] if target_root_trans is not None else 1)
            )
            device = (
                prefix_root_trans.device
                if prefix_root_trans is not None
                else (target_root_trans.device if target_root_trans is not None else self._norm_mean.device)
            )
            return torch.zeros(bs, device=device)

        if root_trans.shape[1] < 2 and prefix_root_trans is None:
            return torch.zeros(root_trans.shape[0], device=root_trans.device, dtype=root_trans.dtype)

        combined_root = (
            torch.cat([prefix_root_trans, root_trans], dim=1)
            if prefix_root_trans is not None
            else root_trans
        )
        pred_vel = combined_root[:, 1:] - combined_root[:, :-1]

        if target_root_trans is not None:
            combined_target = (
                torch.cat([prefix_root_trans, target_root_trans], dim=1)
                if prefix_root_trans is not None
                else target_root_trans
            )
            target_vel = combined_target[:, 1:] - combined_target[:, :-1]
            vel_norm = torch.sqrt((pred_vel - target_vel).square().sum(dim=-1) + 1e-10)
        else:
            vel_norm = torch.sqrt(pred_vel.square().sum(dim=-1) + 1e-10)

        return vel_norm.mean(dim=1) * self.config.jitter_fps

    def compute_total_loss(
        self,
        fk_results: Dict[str, torch.Tensor],
        train_step: Optional[int] = None,
        **_: Any,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        device = next(
            (v.device for v in fk_results.values() if isinstance(v, torch.Tensor)),
            torch.device("cpu"),
        )
        B = next(
            (v.shape[0] for v in fk_results.values() if isinstance(v, torch.Tensor)),
            1,
        )
        total = torch.zeros(B, device=device)
        loss_dict: Dict[str, torch.Tensor] = {}

        if "joint_velocity_loss" in fk_results:
            loss = fk_results["joint_velocity_loss"]
            loss_dict["fk_joint_velocity"] = loss.detach()
            if self.config.lambda_joint_velocity > 0:
                total = total + self.config.lambda_joint_velocity * loss

        if "joint_position_loss" in fk_results:
            loss = fk_results["joint_position_loss"]
            loss_dict["fk_joint_position"] = loss.detach()
            if self.config.lambda_joint_position > 0:
                total = total + self.config.lambda_joint_position * loss

        if "obj_velocity_loss" in fk_results:
            loss = fk_results["obj_velocity_loss"]
            loss_dict["fk_obj_velocity"] = loss.detach()
            if self.config.lambda_obj_velocity > 0:
                total = total + self.config.lambda_obj_velocity * loss

        if "obj_rot_velocity_loss" in fk_results:
            loss = fk_results["obj_rot_velocity_loss"]
            loss_dict["fk_obj_rot_velocity"] = loss.detach()
            if self.config.lambda_obj_rot_velocity > 0:
                total = total + self.config.lambda_obj_rot_velocity * loss

        if "root_velocity_loss" in fk_results:
            loss = fk_results["root_velocity_loss"]
            loss_dict["fk_root_velocity"] = loss.detach()
            if self.config.lambda_root_velocity > 0:
                total = total + self.config.lambda_root_velocity * loss

        if "dist_loss" in fk_results:
            loss_dict["fk_dist"]          = fk_results["dist_loss"].detach()
            loss_dict["fk_dist_approach"] = fk_results["dist_approach_loss"].detach()
            loss_dict["fk_dist_pull"]     = fk_results["dist_pull_loss"].detach()
            loss_dict["fk_dist_pen"]      = fk_results["dist_pen_loss"].detach()
            if "dist_obj_static_loss" in fk_results:
                loss_dict["fk_dist_obj_static"] = fk_results["dist_obj_static_loss"].detach()
            if self.config.lambda_dist > 0:
                total = total + self.config.lambda_dist * fk_results["dist_loss"]

        # ── 18D mixture auxiliary losses ──────────────────────────────────────
        if "mixture_weight_loss" in fk_results:
            loss_dict["fk_mixture_weight"] = fk_results["mixture_weight_loss"].detach()
            if self.config.lambda_mixture_weight > 0:
                total = total + self.config.lambda_mixture_weight * fk_results["mixture_weight_loss"]

        if "obj_trans_18d_loss" in fk_results:
            loss_dict["fk_obj_trans_18d"] = fk_results["obj_trans_18d_loss"].detach()
            if self.config.lambda_obj_trans_18d > 0:
                total = total + self.config.lambda_obj_trans_18d * fk_results["obj_trans_18d_loss"]

        if "wrist_offset_loss" in fk_results:
            loss_dict["fk_wrist_offset"] = fk_results["wrist_offset_loss"].detach()
            if self.config.lambda_wrist_offset > 0:
                total = total + self.config.lambda_wrist_offset * fk_results["wrist_offset_loss"]

        if "pred_obj_weights_18d" in fk_results:
            w = fk_results["pred_obj_weights_18d"]
            loss_dict["fk_obj_w_left"] = w[..., 0].mean(dim=(1, 2)).detach()
            loss_dict["fk_obj_w_right"] = w[..., 1].mean(dim=(1, 2)).detach()
            loss_dict["fk_obj_w_free"] = w[..., 2].mean(dim=(1, 2)).detach()

        if "target_obj_weights_18d" in fk_results:
            wt = fk_results["target_obj_weights_18d"]
            loss_dict["fk_obj_wt_left"] = wt[..., 0].mean(dim=(1, 2)).detach()
            loss_dict["fk_obj_wt_right"] = wt[..., 1].mean(dim=(1, 2)).detach()
            loss_dict["fk_obj_wt_free"] = wt[..., 2].mean(dim=(1, 2)).detach()

        return total, loss_dict
