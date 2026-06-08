from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from typing import Optional

import hydra
from hydra.core.config_store import ConfigStore

from model.diffusion_planner.train.training_loop import TrainLoop
from model.diffusion_planner.train.train_platforms import (
    ClearmlPlatform,
    NoPlatform,
    TensorboardPlatform,
    WandBPlatform,
)
from model.diffusion_planner.utils import dist_util
from model.diffusion_planner.utils.fixseed import fixseed
from model.diffusion_planner.utils.model_util import create_gaussian_diffusion
from model.hoi.hoi_model import HOIModel
from model.hoi.hoi_motion_fusion import HOIMotionFusion, TwoObjInterGenConfig
from model.hoi.humoto_fk_wrapper import HumotoFKWrapper, HumotoFKConfig
from model.hoi.humoto_dataset_multiobj import get_humoto_multiobj_dataloader
from human_model.bone_names import MIXAMO_BONE_NAMES
from model.general_utils import get_least_busy_device


PLATFORM_REGISTRY = {
    "WandBPlatform": WandBPlatform,
    "TensorboardPlatform": TensorboardPlatform,
    "ClearmlPlatform": ClearmlPlatform,
    "NoPlatform": NoPlatform,
}


@dataclass
class HumotoTrainConfig:
    # Experiment
    save_dir: str = "outputs/humoto"
    overwrite: bool = False
    seed: Optional[int] = 42
    sequence_limit: Optional[int] = None
    device: int = 0
    debug_mode: bool = False
    train_platform_type: str = "NoPlatform"
    wandb_project: str = "humoto_cphoi"
    resume_checkpoint: str = ""

    # Dataset
    humoto_seq_root: str = ""
    humoto_seq_paths_file: str = ""
    object_model_path: str = ""
    batch_size: int = 8
    context_len: int = 15
    pred_len: int = 70
    fps: int = 30
    num_workers: int = 4
    seq_len: Optional[int] = None
    normalizer_sample_size: int = 2000
    num_object_slots: int = 2
    object_n_points: int = 128
    bone_names: Optional[str] = None
    single_object_only: bool = False
    deterministic_overfit: bool = False
    skip_large_objects: bool = True
    data_y_up: bool = True
    gt_mixture_weights_wrist_center: bool = False

    # Optimisation
    num_steps: int = 200000
    lr: float = 1e-4
    adam_beta2: float = 0.999
    lr_anneal_steps: int = 0
    log_interval: int = 100
    save_interval: int = 2000
    weight_decay: float = 0.0
    use_ema: bool = True
    avg_model_beta: float = 0.9999
    max_grad_norm: Optional[float] = None

    # Diffusion
    diffusion_steps: int = 500
    noise_schedule: str = "cosine"
    sigma_small: bool = True

    # Model
    model_type: str = "twoobj"  # "twoobj" | "single"
    layers: int = 8
    cond_mask_prob: float = 0.1
    guidance_param: float = 7.5
    single_obj_slot_size: int = 9
    use_object_displacement: bool = True
    object_translation_relative_to_root: bool = False
    use_root_displacement: Optional[bool] = None
    x0_as_condition: bool = True

    # Two-object model
    obj_a_slot: int = 0
    obj_b_slot: int = 1
    obj_slot_size: int = 9
    cross_attn_layers: int = 4
    input_process_hidden_dim: Optional[int] = 1024
    fusion_type: str = "transformer"
    fusion_transformer_num_heads: int = 3
    grab_lr_scale: float = 1.0

    # FK losses
    fk_enabled: bool = False
    fk_bone_model: str = "mixamo_bone"
    fk_y_up: bool = True
    lambda_fk_joint_position: float = 0.0
    lambda_fk_joint_velocity: float = 0.0
    lambda_fk_obj_velocity: float = 0.0
    lambda_fk_obj_rot_velocity: float = 0.0
    lambda_fk_root_velocity: float = 0.0
    lambda_fk_boundary_velocity: float = 0.0
    fk_apply_losses_to_prefix: bool = False
    obj_encoder_type: str = "bps"
    bps_radius: float = 0.3
    fk_object_point_scale: float = 0.10
    lambda_fk_mixture_weight: float = 0.0
    lambda_fk_obj_trans_18d: float = 0.0
    lambda_fk_wrist_offset: float = 0.0
    lambda_fk_dist: float = 2.0
    fk_dist_tau_approach: float = 0.15
    fk_dist_tau_contact: float = 0.03
    fk_dist_gate_alpha: float = 80.0
    fk_dist_huber_delta: float = 0.05
    fk_dist_penetration_margin: float = 0.005
    fk_dist_lambda_pull: float = 1.0
    fk_dist_lambda_penetration: float = 2.0
    lambda_obj_loss: float = 1.0

    # Misc
    dataset: str = "humoto"
    feature_names: Optional[str] = None
    autoregressive_include_prefix: bool = True
    mask_frames: bool = True
    zero_prefix_prob: float = 0.0
    cond_mask_prob_train: Optional[float] = None
    lambda_target_loc: float = 0.0
    lambda_vel: float = 0.0
    eval_during_training: bool = False
    keyframe_cond_type: str = ""
    spatial_condition: Optional[str] = None
    multi_target_cond: bool = False
    gen_during_training: bool = False
    augment_xy_plane_prob: float = 0.0
    freeze_text_encoder: bool = True


cs = ConfigStore.instance()
cs.store(name="humoto_hoi_train_cfg", node=HumotoTrainConfig)


def _prepare_save_dir(cfg: HumotoTrainConfig) -> None:
    if cfg.save_dir is None:
        raise FileNotFoundError("save_dir was not specified")
    if os.path.exists(cfg.save_dir):
        if cfg.overwrite:
            shutil.rmtree(cfg.save_dir, ignore_errors=True)
        else:
            raise FileExistsError(f"save_dir [{cfg.save_dir}] already exists")
    os.makedirs(cfg.save_dir, exist_ok=True)
    args_path = os.path.join(cfg.save_dir, "args.json")
    with open(args_path, "w", encoding="utf-8") as fw:
        json.dump(dict(cfg), fw, indent=2)


def _parse_bone_names(bone_names: Optional[str]) -> list[str]:
    if bone_names:
        return [b.strip() for b in bone_names.split(",") if b.strip()]
    return list(MIXAMO_BONE_NAMES)


def _configure_train_mode(model) -> None:
    """Enable all parameters; freeze CLIP text encoder."""
    for p in model.parameters():
        p.requires_grad = True
    clip_attr = next((a for a in ("clip_model", "text_encoder") if hasattr(model, a)), None)
    if clip_attr:
        for p in getattr(model, clip_attr).parameters():
            p.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Train mode: all except text encoder ({trainable:,}/{total:,} params trainable)")


def train(cfg: HumotoTrainConfig) -> None:
    if cfg.seed is not None:
        fixseed(cfg.seed)

    object_model_path = cfg.object_model_path or os.environ.get("HUMOTO_OBJECT_DIR", "")
    if object_model_path:
        os.environ["HUMOTO_OBJECT_DIR"] = object_model_path

    TrainPlatform = PLATFORM_REGISTRY[cfg.train_platform_type]
    train_platform = TrainPlatform(cfg.save_dir, project=cfg.wandb_project)
    train_platform.report_args(dict(cfg), name="Args")

    if cfg.use_root_displacement is None:
        cfg.use_root_displacement = bool(cfg.use_object_displacement)

    _prepare_save_dir(cfg)
    dist_util.setup_dist(cfg.device)

    print("Creating HUMOTO dataloader...")
    bone_names = _parse_bone_names(cfg.bone_names)
    object_slot_size = cfg.obj_slot_size if cfg.model_type == "twoobj" else cfg.single_obj_slot_size
    _seq_paths = None
    if cfg.humoto_seq_paths_file:
        with open(cfg.humoto_seq_paths_file) as _f:
            _seq_paths = [l.strip() for l in _f if l.strip()]
    dataloader = get_humoto_multiobj_dataloader(
        data_root=cfg.humoto_seq_root or None,
        sequence_paths=_seq_paths,
        batch_size=cfg.batch_size,
        experiment_dir=cfg.save_dir,
        is_training=True,
        context_len=cfg.context_len,
        pred_len=cfg.pred_len,
        seq_len=cfg.seq_len,
        num_object_slots=cfg.num_object_slots,
        n_points=cfg.object_n_points,
        object_model_path=object_model_path or None,
        num_workers=cfg.num_workers,
        sequence_limit=cfg.sequence_limit,
        seed=cfg.seed,
        sample_size_for_stats=cfg.normalizer_sample_size,
        bone_names=bone_names,
        only_single_object=cfg.single_object_only,
        deterministic_overfit=cfg.deterministic_overfit,
        object_slot_size=object_slot_size,
        skip_large_objects=cfg.skip_large_objects,
        use_object_displacement=cfg.use_object_displacement,
        object_translation_relative_to_root=cfg.object_translation_relative_to_root,
        use_root_displacement=cfg.use_root_displacement,
        x0_as_condition=cfg.x0_as_condition,
        y_up=cfg.data_y_up,
        gt_mixture_weights_wrist_center=cfg.gt_mixture_weights_wrist_center,
    )

    print("Creating model and diffusion...")
    diffusion = create_gaussian_diffusion(cfg)
    if cfg.model_type == "twoobj":
        if cfg.num_object_slots < 2:
            raise ValueError("twoobj model requires num_object_slots >= 2")
        twoobj_cfg = TwoObjInterGenConfig(
            num_objects=cfg.num_object_slots,
            obj_slot_size=cfg.obj_slot_size,
            obj_a_slot=cfg.obj_a_slot,
            obj_b_slot=cfg.obj_b_slot,
            cross_attn_layers=cfg.cross_attn_layers,
            x0_as_condition=cfg.x0_as_condition,
            input_process_hidden_dim=cfg.input_process_hidden_dim,
            fusion_type=cfg.fusion_type,
            fusion_transformer_num_heads=cfg.fusion_transformer_num_heads,
        )
        model = HOIMotionFusion(
            pred_len=cfg.pred_len,
            context_len=cfg.context_len,
            n_feats_multi=dataloader.dataset.n_feats,
            num_layers=cfg.layers,
            cond_mask_prob=cfg.cond_mask_prob,
            config=twoobj_cfg,
            obj_encoder_type=cfg.obj_encoder_type,
            bps_radius=cfg.bps_radius,
        )
    else:
        model = HOIModel(
            pred_len=cfg.pred_len,
            context_len=cfg.context_len,
            n_feats=dataloader.dataset.n_feats,
            num_layers=cfg.layers,
            cond_mask_prob=cfg.cond_mask_prob,
            x0_as_condition=cfg.x0_as_condition,
            obj_encoder_type=cfg.obj_encoder_type,
            bps_radius=cfg.bps_radius,
        )

    _configure_train_mode(model)
    model.to(dist_util.dev())

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters_wo_clip()) / 1e6
    print(f"Total params: {total_params:.2f}M  |  Trainable (non-CLIP): {trainable_params:.2f}M")

    fk_wrapper = None
    if cfg.fk_enabled:
        print("Creating FK wrapper for geometric losses...")
        fk_config = HumotoFKConfig(
            enabled=True,
            bone_model=cfg.fk_bone_model,
            y_up=cfg.fk_y_up,
            use_object_displacement=cfg.use_object_displacement,
            use_root_displacement=cfg.use_root_displacement,
            x0_as_condition=cfg.x0_as_condition,
            lambda_joint_position=cfg.lambda_fk_joint_position,
            lambda_joint_velocity=cfg.lambda_fk_joint_velocity,
            lambda_obj_velocity=cfg.lambda_fk_obj_velocity,
            lambda_obj_rot_velocity=cfg.lambda_fk_obj_rot_velocity,
            lambda_root_velocity=cfg.lambda_fk_root_velocity,
            lambda_boundary_velocity=cfg.lambda_fk_boundary_velocity,
            lambda_mixture_weight=cfg.lambda_fk_mixture_weight,
            lambda_obj_trans_18d=cfg.lambda_fk_obj_trans_18d,
            lambda_wrist_offset=cfg.lambda_fk_wrist_offset,
            lambda_dist=cfg.lambda_fk_dist,
            dist_tau_approach=cfg.fk_dist_tau_approach,
            dist_tau_contact=cfg.fk_dist_tau_contact,
            dist_gate_alpha=cfg.fk_dist_gate_alpha,
            dist_huber_delta=cfg.fk_dist_huber_delta,
            dist_penetration_margin=cfg.fk_dist_penetration_margin,
            dist_lambda_pull=cfg.fk_dist_lambda_pull,
            dist_lambda_penetration=cfg.fk_dist_lambda_penetration,
            object_point_scale=cfg.fk_object_point_scale,
            gt_mixture_weights_wrist_center=cfg.gt_mixture_weights_wrist_center,
            apply_losses_to_prefix=cfg.fk_apply_losses_to_prefix,
        )
        fk_wrapper = HumotoFKWrapper(
            normalizer=dataloader.dataset.normalizer,
            bone_names=bone_names,
            root_bone="mixamorig:Hips",
            num_object_slots=cfg.num_object_slots,
            object_slot_size=object_slot_size,
            config=fk_config,
            device=str(dist_util.dev()),
        )

    param_groups = None
    if (
        cfg.model_type == "twoobj"
        and cfg.grab_lr_scale != 1.0
        and hasattr(model, "param_groups_with_lr_scale")
    ):
        param_groups = model.param_groups_with_lr_scale(cfg.lr, cfg.grab_lr_scale)

    print("Starting training loop...")
    TrainLoop(cfg, train_platform, model, diffusion, dataloader, fk_wrapper=fk_wrapper,
              param_groups=param_groups).run_loop()
    train_platform.close()


@hydra.main(version_base=None, config_name="humoto_hoi_train_cfg")
def main(cfg: HumotoTrainConfig) -> None:
    dist_util.setup_dist(cfg.device)
    if cfg.debug_mode:
        device = get_least_busy_device()
        cfg.device = device.index
        dist_util.setup_dist(device.index)
        cfg.train_platform_type = "NoPlatform"
        cfg.save_dir = os.path.join(cfg.save_dir, "debug_run")
        cfg.batch_size = min(cfg.batch_size, 4)
        cfg.num_workers = 0
        cfg.normalizer_sample_size = 64
        if os.path.exists(cfg.save_dir):
            shutil.rmtree(cfg.save_dir)
    train(cfg)


if __name__ == "__main__":
    main()
