"""
Simple inference script for GRAB single-stream 

Usage:
    python -m model.hoi.grab_inference \
        model_path=/path/to/model.pt out_dir=/path/to/output
"""
from __future__ import annotations

import glob
import json
import os
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import List, Optional

import hydra
import torch
import torch.nn.functional as F
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from model.diffusion_planner.utils import dist_util
from model.diffusion_planner.utils.model_util import (
    create_gaussian_diffusion,
    load_saved_model,
)
from model.diffusion_planner.utils.sampler_util import ClassifierFreeSampleModel
from model.datasets.grab.grab_dataset import get_cphoi_dataloader
from model.hoi.hoi_model import HOIModel
from model.hoi.hoi_utils import smpldata_to_contact_pairs
from model.hoi.obj_slot_utils import SLOT18_SIZE

from model.datasets.smpldata import SmplModelsFK
from model.general_utils import get_least_busy_device
from model.inference_utils import auto_regressive_sampler
from model.model_utils import model_kwargs_to_device
from model.normalizer import Normalizer
from model.objects_fk import ObjectModel
from model.paths import GRAB_DATA_PATH
from model.skeletons.smplx_52 import SMPLX_JOINT_NAMES_52

# Optional Blender imports
try:
    import bpy  # type: ignore
    from model.blender_utils.general_blender_utils import reset_blender
    from model.blender_utils.visualize_hoi_animation import (
        AnimationSetup,
        visualize_hoi_animation,
    )
    from model.blender_utils.visualize_stick_figure_blender import save_blender_file
    _HAS_BPY = True
except ImportError:
    _HAS_BPY = False


@dataclass
class _TrainSubConfig:
    """Populated at runtime from args.json for auto_regressive_sampler compat."""
    context_len: int = 0
    pred_len: int = 0


@dataclass
class GrabSimpleInferenceConfig:
    model_path: str = ""
    out_dir: str = ""
    grab_dataset_path: str = GRAB_DATA_PATH

    grab_split: str = "test"
    grab_seq_paths_csv: str = ""
    grab_seq_paths_file: str = ""
    feature_names: Optional[str] = "humoto"
    drop_grab_joints_contact: bool = False
    deterministic_overfit: bool = False
    start_from_first_contact: bool = False
    contact_threshold: float = 0.0
    batch_size: int = 1
    guidance_param: float = 2.5
    seed: Optional[int] = 42
    device: Optional[int] = None
    n_simplify_object: int = 3000
    limit_batches: Optional[int] = 115
    use_ema: bool = True
    pcd_n_points: Optional[int] = 512
    save_smpldata: bool = True
    save_tensors: bool = False
    save_animation: bool = False
    save_animations: Optional[bool] = None
    obj_trans_decode_mode: str = "abs"
    obj_trans_decode_ema_alpha: float = 0.2
    obj_trans_decode_vel_corr_beta: float = 0.1
    use_object_displacement: Optional[bool] = True
    object_translation_relative_to_root: Optional[bool] = False
    use_root_displacement: Optional[bool] = True
    x0_as_condition: Optional[bool] = True
    obj_encoder_type: Optional[str] = "bps"
    object_slot_size: Optional[int] = 18

    # AR rounds: 1 = single pass (context_len + pred_len frames);
    # N > 1 → required_frames = context_len + N * pred_len
    n_ar_rounds: int = 1

    # When set, override the context_len / pred_len read from args.json.
    context_len: Optional[int] = None
    pred_len: Optional[int] = None

    # Populated at runtime from args.json
    train: _TrainSubConfig = field(default_factory=_TrainSubConfig)
    autoregressive_include_prefix: bool = True


cs = ConfigStore.instance()
cs.store(name="grab_simple_inference_cfg", node=GrabSimpleInferenceConfig)

COLORS_PER_PHASE = {
    "phase0": {"stick_figure": (127 / 255, 88 / 255, 175 / 255, 1)},
}


def _load_train_args(model_path: str) -> dict:
    experiment_dir = os.path.dirname(model_path)
    args_path = os.path.join(experiment_dir, "args.json")
    if os.path.exists(args_path):
        with open(args_path, "r") as f:
            return json.load(f)
    return {}


def _resolve_grab_seq_paths(cfg: GrabSimpleInferenceConfig) -> Optional[List[str]]:
    if cfg.grab_seq_paths_csv and cfg.grab_seq_paths_file:
        raise ValueError("Set only one of grab_seq_paths_csv or grab_seq_paths_file.")

    if cfg.grab_seq_paths_csv:
        csv_text = cfg.grab_seq_paths_csv.strip().strip("'\"")
        paths = [p.strip().strip("'\"") for p in csv_text.split(",") if p.strip()]
        return paths or None

    if cfg.grab_seq_paths_file:
        with open(cfg.grab_seq_paths_file, "r", encoding="utf-8") as f:
            paths = []
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                paths.append(line.strip("'\""))
        return paths or None

    return None


def _pre_encode_objects(model, model_kwargs):
    base_model = model.model if hasattr(model, "model") else model
    with torch.no_grad():
        y = model_kwargs["y"]
        if "obj_points_list" in y:
            y["obj_emb"] = base_model.object_encoder(y["obj_points_list"][0])
        elif "obj_points" in y:
            y["obj_emb"] = base_model.object_encoder(y["obj_points"])


def _get_feature_span(feature_processor, feature_name: str):
    if (
        getattr(feature_processor, "features", None) is None
        or getattr(feature_processor, "sizes", None) is None
    ):
        return None
    start = 0
    for feat, feat_size in zip(feature_processor.features, feature_processor.sizes):
        end = start + int(feat_size)
        if getattr(feat, "value", str(feat)) == feature_name:
            return start, end
        start = end
    return None


def _to_cpu_if_tensor(x):
    return x.detach().cpu() if isinstance(x, torch.Tensor) else x


def _select_sample_tfm(tfm_processor, idx: int):
    if tfm_processor is None:
        return None
    if isinstance(tfm_processor, torch.Tensor):
        if tfm_processor.ndim == 3:
            # (B, 4, 4) -> per-sample (4, 4)
            return tfm_processor[idx]
        if tfm_processor.ndim == 2:
            # already a single (4, 4) matrix
            return tfm_processor
        raise ValueError(f"Unsupported tfm_processor tensor shape: {tuple(tfm_processor.shape)}")
    if isinstance(tfm_processor, (list, tuple)):
        return tfm_processor[idx]
    return tfm_processor


def _restore_absolute_from_displacement(
    features_denorm: torch.Tensor,
    feature_processor,
    use_object_displacement: bool,
    use_root_displacement: bool,
    x0_as_condition: bool,
    root_x0: Optional[torch.Tensor],
    obj_x0: Optional[torch.Tensor],
) -> torch.Tensor:
    out = features_denorm.clone()

    if use_root_displacement:
        # Preferred path for "humoto" features.
        span_root_trans = _get_feature_span(feature_processor, "root_trans_global")
        if span_root_trans is not None:
            r0, r1 = span_root_trans
            if x0_as_condition:
                if root_x0 is not None and root_x0.ndim == 2 and root_x0.shape[-1] == 3:
                    out[:, :, r0:r1] = out[:, :, r0:r1] + root_x0[:, None, :]
            else:
                x0_r = out[:, 0:1, r0:r1].clone()
                out[:, 1:, r0:r1] = out[:, 1:, r0:r1] + x0_r
        else:
            # Backward compatibility for velocity/root-height representation.
            span = _get_feature_span(feature_processor, "root_height")
            if span is not None:
                h0, h1 = span
                if x0_as_condition:
                    if root_x0 is not None and root_x0.ndim == 2 and root_x0.shape[-1] == 3:
                        out[:, :, h0:h1] = out[:, :, h0:h1] + root_x0[:, None, 2:3]
                else:
                    x0_h = out[:, 0:1, h0:h1].clone()
                    out[:, 1:, h0:h1] = out[:, 1:, h0:h1] + x0_h

    if use_object_displacement:
        span = _get_feature_span(feature_processor, "object_trans_global")
        if span is not None:
            t0, t1 = span
            if x0_as_condition:
                if obj_x0 is not None:
                    if obj_x0.ndim == 3 and obj_x0.shape[1] == 1:
                        obj_x0 = obj_x0[:, 0, :]
                    if obj_x0.ndim == 2 and obj_x0.shape[-1] == 3:
                        out[:, :, t0:t1] = out[:, :, t0:t1] + obj_x0[:, None, :]
            else:
                x0_t = out[:, 0:1, t0:t1].clone()
                out[:, 1:, t0:t1] = out[:, 1:, t0:t1] + x0_t

    return out


def _restore_object_translation_from_root_relative(smpldata) -> None:
    if (
        getattr(smpldata, "trans_obj", None) is not None
        and getattr(smpldata, "trans", None) is not None
    ):
        smpldata.trans_obj = smpldata.trans_obj + smpldata.trans


def _apply_18d_mixture_decode(
    smpldata,
    raw_feats: torch.Tensor,
    feature_processor,
    smpl_fk,
    sample_idx: int = 0,
    batch_idx: int = 0,
):
    """Override smpldata.trans_obj with 18D mixture-decoded translation.

    For predicted (not GT) samples, the ``object_trans_global`` feature span
    contains ``free_trans``, but the true world translation should be the
    weighted mixture of left-wrist-relative, right-wrist-relative, and
    free-trans branches.

    The extra 9 dims (rel_left, rel_right, weight_logits) are appended at
    the end of the feature vector, beyond the feature processor's known span.

    Args:
        smpldata: decoded SmplData (modified in-place)
        raw_feats: (T, D) denormalized feature tensor (D = 324 + 9 = 333)
        feature_processor: the feature processor (to find known feature width)
        smpl_fk: SmplxFK instance for forward kinematics
    """
    from model.body_model_utils.geometry import axis_angle_to_matrix

    base_dim = sum(int(s) for s in feature_processor.sizes)
    if raw_feats.shape[-1] < base_dim + 9:
        return  # not 18D

    # Extract extra 18D dims from end of feature vector
    extra = raw_feats[:, base_dim:base_dim + 9]  # (T, 9)
    rel_left = extra[:, 0:3]      # (T, 3)
    rel_right = extra[:, 3:6]     # (T, 3)
    weight_logits = extra[:, 6:9] # (T, 3)
    weights = torch.softmax(weight_logits, dim=-1)  # (T, 3)
    free_trans = smpldata.trans_obj  # (T, 3) — from object_trans_global

    # Run FK to get wrist positions (return_verts=True to avoid cancel_offset crash)
    smpl_out = smpl_fk.smpldata_to_smpl_output(smpldata)
    joints = smpl_out.joints  # (T, 52, 3)
    wrist_pos_left = joints[:, 20, :]   # (T, 3)
    wrist_pos_right = joints[:, 21, :]  # (T, 3)

    # Wrist LOCAL rotations (consistent with dataset encoding convention)
    poses = smpldata.poses  # (T, n_joints*3)
    wrist_rot_left = axis_angle_to_matrix(poses[:, 20 * 3:21 * 3])    # (T, 3, 3)
    wrist_rot_right = axis_angle_to_matrix(poses[:, 21 * 3:22 * 3])   # (T, 3, 3)

    # Mixture decode
    cand_left = wrist_pos_left + torch.einsum(
        "tij,tj->ti", wrist_rot_left, rel_left
    )
    cand_right = wrist_pos_right + torch.einsum(
        "tij,tj->ti", wrist_rot_right, rel_right
    )
    w_l = weights[:, 0:1]
    w_r = weights[:, 1:2]
    w_f = weights[:, 2:3]
    trans_world = w_l * cand_left + w_r * cand_right + w_f * free_trans

    smpldata.trans_obj = trans_world


def _compute_mse(samples, motion, prefix, context_len, feature_processor=None):
    """Compute MSE between generated samples and GT.

    samples: (bs, n_feats, 1, context_len + pred_len)
    motion:  (bs, n_feats, 1, pred_len) — GT prediction part
    prefix:  (bs, n_feats, 1, context_len) — GT context part
    """
    gt_full = torch.cat([prefix, motion], dim=-1)
    # When n_ar_rounds > 1, samples is longer than gt_full — compare only the GT window.
    T_gt = gt_full.shape[-1]
    mse_full = F.mse_loss(samples[..., :T_gt], gt_full, reduction='none').mean(dim=(1, 2, 3))
    T_pred = motion.shape[-1]
    pred_err = (samples[..., context_len:context_len + T_pred] - motion) ** 2  # (B, C, 1, Tpred)
    mse_pred = pred_err.mean(dim=(1, 2, 3))

    metrics = {
        "mse_full": mse_full,
        "mse_pred": mse_pred,
    }

    if (
        feature_processor is not None
        and getattr(feature_processor, "features", None) is not None
        and getattr(feature_processor, "sizes", None) is not None
    ):
        human_feature_names = {
            "root_height",
            "root_lin_vel",
            "root_rot_vel",
            "poses",
            "joints",
            "joints_global",
        }
        contact_feature_names = {"contact", "any_contact"}

        human_intervals = []
        object_intervals = []
        contact_intervals = []
        feat_start = 0
        for feat, feat_size in zip(feature_processor.features, feature_processor.sizes):
            feat_end = feat_start + int(feat_size)
            feat_name = getattr(feat, "value", str(feat))
            if feat_name in human_feature_names:
                human_intervals.append((feat_start, feat_end))
            elif feat_name in contact_feature_names:
                contact_intervals.append((feat_start, feat_end))
            else:
                object_intervals.append((feat_start, feat_end))
            feat_start = feat_end

        def _group_mse(intervals):
            if not intervals:
                return None
            numer = torch.zeros(pred_err.shape[0], device=pred_err.device)
            denom = torch.zeros(pred_err.shape[0], device=pred_err.device)
            for s, e in intervals:
                group_err = pred_err[:, s:e]
                numer = numer + group_err.sum(dim=(1, 2, 3))
                denom = denom + torch.tensor(
                    group_err.shape[1] * group_err.shape[2] * group_err.shape[3],
                    device=pred_err.device,
                    dtype=pred_err.dtype,
                )
            return numer / denom.clamp_min(1e-8)

        mse_human = _group_mse(human_intervals)
        mse_object = _group_mse(object_intervals)
        mse_contact = _group_mse(contact_intervals)
        if mse_human is not None:
            metrics["mse_human"] = mse_human
        if mse_object is not None:
            metrics["mse_object"] = mse_object
        if mse_contact is not None:
            metrics["mse_contact"] = mse_contact

    return metrics


def _save_animation(
    cfg,
    out_dir,
    batch_idx,
    smpldata_lst,
    texts,
    metadata,
    contact_pairs_seq_lst,
    mat_lst_lst,
):
    """Save Blender .blend animation for each sample."""
    if not _HAS_BPY:
        return
    for i, smpldata in enumerate(smpldata_lst):
        meta = metadata[i] if i < len(metadata) else {}
        text = texts[i] if i < len(texts) else ""
        obj_name = meta.get("object_name", "unknown")
        grab_path = meta.get("grab_seq_path", "")
        start_frame = meta.get("range", (0, None))[0]
        contact_pairs_seq = (
            contact_pairs_seq_lst[i] if i < len(contact_pairs_seq_lst) else None
        )
        mat_lst = mat_lst_lst[i] if i < len(mat_lst_lst) else None

        # Build a descriptive tag from the grab sequence path
        _seq_tag = ""
        if grab_path:
            _seq_id = os.path.splitext(os.path.basename(os.path.dirname(grab_path)) + "_" + os.path.basename(grab_path))[0]
            _seq_tag = f"_{_seq_id}"
        blend_path = os.path.join(out_dir, f"anim_{batch_idx:04d}_{i:02d}{_seq_tag}.blend")
        if os.path.exists(blend_path):
            print(f"    Skipping already-done animation: {os.path.basename(blend_path)}")
            continue
        reset_blender()
        bpy.ops.outliner.orphans_purge(do_recursive=True)
        visualize_hoi_animation(
            [smpldata],
            object_path_or_name=obj_name,
            grab_seq_path=grab_path if grab_path else None,
            start_frame=start_frame,
            translation_obj=None,
            text=text,
            anim_setup=AnimationSetup.NO_MESH,
            contact_pairs_seq=contact_pairs_seq,
            n_simplify_object=cfg.n_simplify_object,
            colors_dict=COLORS_PER_PHASE["phase0"],
            mat_lst=mat_lst,
            unq_id="phase0",
            reset_blender=False,
            save=False,
        )
        save_blender_file(blend_path)
        print(f"    Saved animation to {blend_path}")


def _save_batch(cfg, batch_idx, samples, motion, texts, metadata,
                feature_processor, normalizer_cpu, model_kwargs, context_len,
                smpl_fk=None):
    bs = samples.shape[0]

    # Print MSE
    prefix = model_kwargs["y"]["prefix"]
    metrics = _compute_mse(
        samples, motion, prefix, context_len, feature_processor=feature_processor
    )
    mse_full = metrics["mse_full"]
    mse_pred = metrics["mse_pred"]
    mse_human = metrics.get("mse_human")
    mse_object = metrics.get("mse_object")
    mse_contact = metrics.get("mse_contact")
    for i in range(bs):
        meta = metadata[i] if i < len(metadata) else {}
        text = texts[i] if i < len(texts) else ""
        print(f"  [{batch_idx}:{i}] {meta.get('object_name', '?')} | {text[:50]}")

    # Lightweight object-trajectory diagnostics to pinpoint jitter source.
    if (
        getattr(feature_processor, "features", None) is not None
        and getattr(feature_processor, "sizes", None) is not None
    ):
        feat_start = 0
        trans_interval = None
        vel_interval = None
        for feat, feat_size in zip(feature_processor.features, feature_processor.sizes):
            feat_end = feat_start + int(feat_size)
            feat_name = getattr(feat, "value", str(feat))
            if feat_name == "object_trans_global":
                trans_interval = (feat_start, feat_end)
            elif feat_name == "object_velocity_global":
                vel_interval = (feat_start, feat_end)
            feat_start = feat_end

        if trans_interval is not None and vel_interval is not None:
            samples_denorm = normalizer_cpu.denormalize(
                samples.detach().cpu().squeeze(2).permute(0, 2, 1)
            )
            gt_full = torch.cat([model_kwargs["y"]["prefix"], motion], dim=-1)
            gt_denorm = normalizer_cpu.denormalize(
                gt_full.detach().cpu().squeeze(2).permute(0, 2, 1)
            )
            root_x0_dbg = _to_cpu_if_tensor(model_kwargs["y"].get("root_x0"))
            obj_x0_dbg = _to_cpu_if_tensor(model_kwargs["y"].get("obj_x0"))
            samples_denorm = _restore_absolute_from_displacement(
                samples_denorm,
                feature_processor=feature_processor,
                use_object_displacement=bool(cfg.use_object_displacement),
                use_root_displacement=bool(cfg.use_root_displacement),
                x0_as_condition=bool(cfg.x0_as_condition),
                root_x0=root_x0_dbg,
                obj_x0=obj_x0_dbg,
            )
            gt_denorm = _restore_absolute_from_displacement(
                gt_denorm,
                feature_processor=feature_processor,
                use_object_displacement=bool(cfg.use_object_displacement),
                use_root_displacement=bool(cfg.use_root_displacement),
                x0_as_condition=bool(cfg.x0_as_condition),
                root_x0=root_x0_dbg,
                obj_x0=obj_x0_dbg,
            )

            s_t0, s_t1 = trans_interval
            s_v0, s_v1 = vel_interval
            pred_abs = samples_denorm[:, :, s_t0:s_t1]
            gt_abs = gt_denorm[:, :, s_t0:s_t1]
            pred_vel = samples_denorm[:, :, s_v0:s_v1]

            if pred_abs.shape[1] > 2:
                pred_jitter = (pred_abs[:, 2:] - 2 * pred_abs[:, 1:-1] + pred_abs[:, :-2]).norm(dim=-1).mean(dim=1)
                gt_jitter = (gt_abs[:, 2:] - 2 * gt_abs[:, 1:-1] + gt_abs[:, :-2]).norm(dim=-1).mean(dim=1)
            else:
                pred_jitter = torch.zeros(pred_abs.shape[0])
                gt_jitter = torch.zeros(gt_abs.shape[0])
            if pred_abs.shape[1] > 1:
                pred_abs_vel = pred_abs[:, 1:] - pred_abs[:, :-1]
                vel_consistency = (pred_abs_vel - pred_vel[:, :-1]).pow(2).mean(dim=(1, 2))
            else:
                vel_consistency = torch.zeros(pred_abs.shape[0])

            print(
                "  ObjDiag: "
                f"jitter_pred={pred_jitter.mean():.6f} "
                f"jitter_gt={gt_jitter.mean():.6f} "
                f"vel_consistency_mse={vel_consistency.mean():.6f} "
                f"decode_mode={cfg.obj_trans_decode_mode}"
            )
            if pred_abs.shape[1] > context_len:
                pred_boundary_step = (
                    pred_abs[:, context_len] - pred_abs[:, context_len - 1]
                ).norm(dim=-1)
                gt_boundary_step = (
                    gt_abs[:, context_len] - gt_abs[:, context_len - 1]
                ).norm(dim=-1)
                first_pred_bias = (
                    pred_abs[:, context_len] - gt_abs[:, context_len]
                ).norm(dim=-1)
                print(
                    "  ObjBoundary: "
                    f"step_pred={pred_boundary_step.mean():.6f} "
                    f"step_gt={gt_boundary_step.mean():.6f} "
                    f"first_pred_bias={first_pred_bias.mean():.6f} "
                    f"context_len={context_len}"
                )

    if cfg.save_tensors:
        out_path = os.path.join(cfg.out_dir, f"batch_{batch_idx:04d}.pt")
        torch.save({
            "samples": samples.cpu(),
            "gt_motion": motion.cpu(),
            "texts": texts,
            "metadata": metadata,
            "mse_pred": mse_pred.cpu(),
            "mse_full": mse_full.cpu(),
            "mse_human": mse_human.cpu() if mse_human is not None else None,
            "mse_object": mse_object.cpu() if mse_object is not None else None,
            "mse_contact": mse_contact.cpu() if mse_contact is not None else None,
        }, out_path)

    if cfg.save_smpldata or cfg.save_animation:
        samples_cpu = samples.detach().cpu()
        root_x0 = _to_cpu_if_tensor(model_kwargs["y"].get("root_x0"))
        obj_x0 = _to_cpu_if_tensor(model_kwargs["y"].get("obj_x0"))
        tfm_processor = model_kwargs["y"].get("tfm_processor", [None] * bs)
        if isinstance(tfm_processor, torch.Tensor):
            tfm_processor = tfm_processor.detach().cpu()
        elif isinstance(tfm_processor, list):
            tfm_processor = [
                t.detach().cpu() if isinstance(t, torch.Tensor) else t
                for t in tfm_processor
            ]
        try:
            feats_bt = samples_cpu[:, :, 0, :].permute(0, 2, 1)  # (B, T, F)
            feats_bt = normalizer_cpu.denormalize(feats_bt)
            feats_bt = _restore_absolute_from_displacement(
                feats_bt,
                feature_processor=feature_processor,
                use_object_displacement=bool(cfg.use_object_displacement),
                use_root_displacement=bool(cfg.use_root_displacement),
                x0_as_condition=bool(cfg.x0_as_condition),
                root_x0=root_x0,
                obj_x0=obj_x0,
            )
            smpldata_lst = []
            for i in range(feats_bt.shape[0]):
                tfm_i = _select_sample_tfm(tfm_processor, i)
                smpldata = feature_processor.decode(feats_bt[i], tfm_i)
                if bool(cfg.object_translation_relative_to_root):
                    _restore_object_translation_from_root_relative(smpldata)
                if cfg.object_slot_size == SLOT18_SIZE and smpl_fk is not None:
                    _apply_18d_mixture_decode(
                        smpldata, feats_bt[i], feature_processor, smpl_fk,
                        sample_idx=i, batch_idx=batch_idx,
                    )
                smpldata_lst.append(smpldata)
            if cfg.save_smpldata:
                for i, smpldata in enumerate(smpldata_lst):
                    meta = metadata[i] if i < len(metadata) else {}
                    _gpath = meta.get("grab_seq_path", "")
                    _seq_tag = ""
                    if _gpath:
                        _seq_id = os.path.splitext(os.path.basename(os.path.dirname(_gpath)) + "_" + os.path.basename(_gpath))[0]
                        _seq_tag = f"_{_seq_id}"
                    name = f"sample_{batch_idx:04d}_{i:02d}{_seq_tag}"
                    out_path = os.path.join(cfg.out_dir, f"{name}.pt")
                    torch.save({
                        "smpldata_poses": smpldata.poses.cpu(),
                        "smpldata_trans": smpldata.trans.cpu(),
                        "smpldata_poses_obj": smpldata.poses_obj.cpu() if smpldata.poses_obj is not None else None,
                        "smpldata_trans_obj": smpldata.trans_obj.cpu() if smpldata.trans_obj is not None else None,
                        "text": texts[i] if i < len(texts) else "",
                        "object_name": meta.get("object_name", "unknown"),
                        "grab_seq_path": meta.get("grab_seq_path", ""),
                    }, out_path)
            if cfg.save_animation:
                can_build_contact_pairs = True
                for smpldata in smpldata_lst:
                    if (
                        getattr(smpldata, "local_object_points", None) is None
                        or getattr(smpldata, "contact", None) is None
                    ):
                        can_build_contact_pairs = False
                        break
                if can_build_contact_pairs:
                    contact_pairs_seq_lst = smpldata_to_contact_pairs(smpldata_lst)
                else:
                    # Reduced representations (e.g. cphoi_hoidini, 328-dim) do not
                    # contain local-object-points/contact features.
                    contact_pairs_seq_lst = [None] * len(smpldata_lst)
                    print(
                        "  Info: skipping contact-pair visualization for this batch "
                        "(decoded SmplData has no contact/local_object_points)."
                    )
                mat_lst_all = model_kwargs["y"].get("mat_lst", None)
                if mat_lst_all is None:
                    mat_lst_lst = [None] * len(smpldata_lst)
                else:
                    mat_lst_lst = [
                        mat_lst_all[i] if i < len(mat_lst_all) else None
                        for i in range(len(smpldata_lst))
                    ]
                _save_animation(
                    cfg,
                    cfg.out_dir,
                    batch_idx,
                    smpldata_lst,
                    texts,
                    metadata,
                    contact_pairs_seq_lst,
                    mat_lst_lst,
                )
        except Exception as e:
            print(f"  Warning: could not decode SmplData for batch {batch_idx}: {e}")

    return metrics


class GrabFeaturesDecoderWrapper:
    """Decoder wrapper for GRAB that handles displacement restoration (needed for DNO)."""

    def __init__(
        self,
        feature_processor,
        normalizer,
        tfm_processor,
        use_object_displacement: bool,
        object_translation_relative_to_root: bool,
        use_root_displacement: bool,
        x0_as_condition: bool,
        root_x0,
        obj_x0,
        object_slot_size: int = 9,
        smpl_fk=None,
    ):
        self.feature_processor = feature_processor
        self.normalizer = normalizer
        self.tfm_processor = tfm_processor
        self.use_object_displacement = use_object_displacement
        self.object_translation_relative_to_root = object_translation_relative_to_root
        self.use_root_displacement = use_root_displacement
        self.x0_as_condition = x0_as_condition
        self.root_x0 = root_x0
        self.obj_x0 = obj_x0
        self.object_slot_size = object_slot_size
        self.smpl_fk = smpl_fk

    def decode(self, features):
        feats_bt = features[:, :, 0, :].permute(0, 2, 1)  # (B, T, F)
        feats_bt = self.normalizer.denormalize(feats_bt)
        feats_bt = _restore_absolute_from_displacement(
            feats_bt,
            feature_processor=self.feature_processor,
            use_object_displacement=self.use_object_displacement,
            use_root_displacement=self.use_root_displacement,
            x0_as_condition=self.x0_as_condition,
            root_x0=self.root_x0,
            obj_x0=self.obj_x0,
        )
        smpldata_lst = []
        for i in range(feats_bt.shape[0]):
            tfm_i = _select_sample_tfm(self.tfm_processor, i)
            smpldata = self.feature_processor.decode(feats_bt[i], tfm_i)
            if self.object_translation_relative_to_root:
                _restore_object_translation_from_root_relative(smpldata)
            if self.object_slot_size == SLOT18_SIZE and self.smpl_fk is not None:
                _apply_18d_mixture_decode(
                    smpldata, feats_bt[i], self.feature_processor, self.smpl_fk, sample_idx=i,
                )
            smpldata_lst.append(smpldata)
        return smpldata_lst






def _generate_batch(
    cfg, model, diffusion, motion_shape, model_kwargs, required_frames,
):
    bs = motion_shape[0]
    _pre_encode_objects(model, model_kwargs)

    if cfg.guidance_param != 1.0:
        model_kwargs["y"]["scale"] = torch.full(
            (bs,), cfg.guidance_param, device=dist_util.dev()
        )

    # No DNO: use full diffusion (p_sample_loop)
    samples, _ = auto_regressive_sampler(
        cfg, model,
        required_frames=required_frames,
        sample_fn=diffusion.p_sample_loop,
        shape=motion_shape,
        model_kwargs=model_kwargs,
        seed=cfg.seed,
    )
    return samples


def run_inference(cfg: GrabSimpleInferenceConfig) -> None:
    if cfg.save_animations is not None:
        cfg.save_animation = cfg.save_animations

    device_ind = cfg.device if cfg.device is not None else get_least_busy_device().index
    dist_util.setup_dist(device_ind)

    if not cfg.model_path:
        raise ValueError("model_path must be specified")

    if cfg.save_animation and not _HAS_BPY:
        raise RuntimeError(
            "save_animation=True requires Blender Python (bpy), but bpy is not available "
            "in this runtime. Run this script from Blender's Python environment."
        )

    # Load training config from args.json
    train_args = _load_train_args(cfg.model_path)
    experiment_dir = os.path.dirname(cfg.model_path)

    context_len = cfg.context_len if cfg.context_len is not None else train_args.get("context_len", 15)
    pred_len = cfg.pred_len if cfg.pred_len is not None else train_args.get("pred_len", 70)
    layers = train_args.get("layers", 8)
    diffusion_steps = train_args.get("diffusion_steps", 100)
    noise_schedule = train_args.get("noise_schedule", "cosine")
    sigma_small = train_args.get("sigma_small", True)
    cond_mask_prob = train_args.get("cond_mask_prob", 0.1)
    pcd_n_points = (
        cfg.pcd_n_points
        if cfg.pcd_n_points is not None
        else train_args.get("pcd_n_points", 512)
    )
    feature_names = (
        cfg.feature_names
        if cfg.feature_names not in (None, "")
        else train_args.get("feature_names", "cphoi")
    )
    use_reduced_grab_features = bool(train_args.get("drop_grab_joints_contact", False))
    if train_args.get("feature_names", None) == "humoto":
        use_reduced_grab_features = True
    if cfg.drop_grab_joints_contact:
        use_reduced_grab_features = True
    if use_reduced_grab_features:
        if feature_names not in (None, "", "cphoi", "cphoi_hoidini", "humoto"):
            raise ValueError(
                "drop_grab_joints_contact=True expects feature_names to be unset/'cphoi' "
                "or already reduced ('humoto' / 'cphoi_hoidini')."
            )
        feature_names = "humoto"
        print(
            "Using reduced GRAB representation 'humoto' "
            "(root trajectory + poses + object pose + object translation): 324 dims."
        )
    fps = train_args.get("fps", 20)  # GRAB dataset is always 20fps
    train_use_object_displacement = bool(train_args.get("use_object_displacement", False))
    train_object_translation_relative_to_root = bool(
        train_args.get("object_translation_relative_to_root", False)
    )
    train_use_root_displacement = bool(train_args.get("use_root_displacement", False))
    train_x0_as_condition = bool(train_args.get("x0_as_condition", False))
    if cfg.use_object_displacement is None:
        cfg.use_object_displacement = train_use_object_displacement
    if cfg.object_translation_relative_to_root is None:
        cfg.object_translation_relative_to_root = train_object_translation_relative_to_root
    if cfg.use_root_displacement is None:
        cfg.use_root_displacement = train_use_root_displacement
    if cfg.x0_as_condition is None:
        cfg.x0_as_condition = train_x0_as_condition
    obj_encoder_type = cfg.obj_encoder_type or train_args.get("obj_encoder_type", "pointwise")
    if cfg.object_slot_size is None:
        cfg.object_slot_size = int(train_args.get("object_slot_size", 9))
    required_frames = context_len + max(1, cfg.n_ar_rounds) * pred_len

    # Populate train sub-config for auto_regressive_sampler
    OmegaConf.set_struct(cfg, False)
    cfg.train.context_len = context_len
    cfg.train.pred_len = pred_len

    # Normalizer: GPU for model, CPU for decoding
    normalizer_gpu = Normalizer.from_dir(experiment_dir, device=dist_util.dev())
    normalizer_cpu = Normalizer.from_dir(experiment_dir, device="cpu")
    print(f"Loaded normalizer: n_feats={normalizer_gpu.n_feats}")

    # Diffusion
    class _DA:
        pass
    da = _DA()
    da.diffusion_steps = diffusion_steps
    da.noise_schedule = noise_schedule
    da.sigma_small = sigma_small
    da.lambda_fc = da.lambda_rcxyz = da.lambda_target_loc = da.lambda_vel = 0.0
    diffusion = create_gaussian_diffusion(da)

    # Model
    print("Creating HOIModel...")
    model = HOIModel(
        pred_len=pred_len, context_len=context_len,
        n_feats=normalizer_gpu.n_feats, num_layers=layers,
        cond_mask_prob=cond_mask_prob,
        x0_as_condition=bool(cfg.x0_as_condition),
        obj_encoder_type=obj_encoder_type,
    )
    print(f"Loading model from {cfg.model_path}...")
    load_saved_model(model, cfg.model_path, use_avg=cfg.use_ema)
    if cfg.guidance_param != 1.0:
        model = ClassifierFreeSampleModel(model)
    model.to(dist_util.dev())
    model.eval()

    # SmplModelsFK needed for 18D mixture decode at save time (on CPU).
    need_smpl_fk = cfg.object_slot_size == SLOT18_SIZE
    smpl_fk = (
        SmplModelsFK.create("smplx", pred_len + 1, device=dist_util.dev())
        if need_smpl_fk else None
    )
    # CPU FK for 18D decode in _save_batch (FK on CPU-resident smpldata)
    smpl_fk_cpu = (
        SmplModelsFK.create("smplx", required_frames, device="cpu")
        if cfg.object_slot_size == SLOT18_SIZE else None
    )

    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, "inference_args.json"), "w") as f:
        json.dump(OmegaConf.to_container(cfg, resolve=True), f, indent=2)

    # Dataloader
    grab_seq_paths = _resolve_grab_seq_paths(cfg)
    split = cfg.grab_split if cfg.grab_split != "all" else None
    if grab_seq_paths is not None:
        split = None
        print(f"Using explicit GRAB sequence list ({len(grab_seq_paths)} sequences).")
    dataloader = get_cphoi_dataloader(
        grab_dataset_path=cfg.grab_dataset_path,
        batch_size=cfg.batch_size,
        experiment_dir=experiment_dir,
        is_training=False,
        context_len=context_len, pred_len=pred_len,
        n_points=pcd_n_points, seed=cfg.seed, fps=fps,
        feature_names=feature_names, grab_split=split, grab_seq_paths=grab_seq_paths,
        pcd_augment_rot_z=False, pcd_augment_jitter=False,
        deterministic_overfit=cfg.deterministic_overfit,
        start_from_first_contact=cfg.start_from_first_contact,
        contact_threshold=cfg.contact_threshold,
        use_object_displacement=bool(cfg.use_object_displacement),
        object_translation_relative_to_root=bool(cfg.object_translation_relative_to_root),
        use_root_displacement=bool(cfg.use_root_displacement),
        x0_as_condition=bool(cfg.x0_as_condition),
        object_slot_size=cfg.object_slot_size,
    )
    feature_processor = dataloader.dataset.feature_processor
    if hasattr(feature_processor, "decode_global_trans_mode"):
        feature_processor.decode_global_trans_mode = cfg.obj_trans_decode_mode
    if hasattr(feature_processor, "decode_global_trans_ema_alpha"):
        feature_processor.decode_global_trans_ema_alpha = cfg.obj_trans_decode_ema_alpha
    if hasattr(feature_processor, "decode_global_trans_vel_corr_beta"):
        feature_processor.decode_global_trans_vel_corr_beta = cfg.obj_trans_decode_vel_corr_beta
    print(
        "Object trans decode: "
        f"mode={getattr(feature_processor, 'decode_global_trans_mode', 'n/a')} "
        f"ema_alpha={getattr(feature_processor, 'decode_global_trans_ema_alpha', 'n/a')} "
        f"vel_corr_beta={getattr(feature_processor, 'decode_global_trans_vel_corr_beta', 'n/a')}"
    )
    dl_normalizer_cpu = deepcopy(dataloader.dataset.normalizer)
    if cfg.object_slot_size == SLOT18_SIZE:
        print(
            f"18D wrist-mixture object slot enabled. "
            f"n_feats={dataloader.dataset.n_feats} "
            f"(base {sum(int(s) for s in feature_processor.sizes)} + 9 extra)"
        )

    # Inference loop
    print("Starting inference...")
    all_metrics = []
    batch_idx = 0

    for motion, model_kwargs in dataloader:
        if cfg.limit_batches is not None and batch_idx >= cfg.limit_batches:
            break
        batch_idx += 1

        # Skip batches where all requested outputs already exist (resume support).
        batch_pt_path = os.path.join(cfg.out_dir, f"batch_{batch_idx:04d}.pt")
        existing_blends = glob.glob(
            os.path.join(cfg.out_dir, f"anim_{batch_idx:04d}_*.blend")
        )
        existing_smpldata = glob.glob(
            os.path.join(cfg.out_dir, f"sample_{batch_idx:04d}_*.pt")
        )
        batch_pt_done = not cfg.save_tensors or os.path.exists(batch_pt_path)
        batch_smpldata_done = not cfg.save_smpldata or len(existing_smpldata) > 0
        batch_anim_done = not cfg.save_animation or len(existing_blends) > 0
        if batch_pt_done and batch_smpldata_done and batch_anim_done:
            print(f"Batch {batch_idx}: already done, skipping.")
            continue

        motion = motion.to(dist_util.dev())
        model_kwargs_to_device(model_kwargs, dist_util.dev())

        motion_shape = list(motion.shape)
        motion_shape[-1] = required_frames

        samples = _generate_batch(
            cfg, model, diffusion, motion_shape, model_kwargs, required_frames,
        )

        texts = model_kwargs["y"].get("text", [""] * motion.shape[0])
        metadata = model_kwargs["y"].get("metadata", [{} for _ in range(motion.shape[0])])

        metrics = _save_batch(
            cfg,
            batch_idx,
            samples,
            motion,
            texts,
            metadata,
            feature_processor,
            dl_normalizer_cpu,
            model_kwargs,
            context_len,
            smpl_fk=smpl_fk_cpu,
        )
        if metrics is not None:
            all_metrics.append({k: v.cpu() for k, v in metrics.items()})

    print(f"Inference complete! {batch_idx} batches.")
    print(f"Results saved to: {cfg.out_dir}")
    # bpy crashes on interpreter shutdown; exit cleanly before that happens
    os._exit(0)


@hydra.main(version_base=None, config_name="grab_simple_inference_cfg")
def main(cfg: GrabSimpleInferenceConfig) -> None:
    run_inference(cfg)


if __name__ == "__main__":
    main()
