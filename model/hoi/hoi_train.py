# This code is based on https://github.com/openai/guided-diffusion
from dataclasses import dataclass
from typing import List, Optional
import hydra
from hydra.core.config_store import ConfigStore
import os
import json
import shutil
import torch
from omegaconf import OmegaConf
from model.diffusion_planner.train.training_loop import TrainLoop
from model.diffusion_planner.utils import dist_util
from model.diffusion_planner.utils.fixseed import fixseed
from model.diffusion_planner.utils.model_util import create_gaussian_diffusion
from model.datasets.grab.grab_dataset import get_cphoi_dataloader
from model.hoi.hoi_model import HOIModel
from model.hoi.grab_fk_wrapper import GrabGeomConfig, GrabGeomWrapper
from model.general_utils import get_least_busy_device
from model.paths import GRAB_DATA_PATH
from model.diffusion_planner.train.train_platforms import (
    ClearmlPlatform,
    TensorboardPlatform,
    NoPlatform,
    WandBPlatform,
)

os.environ["WANDB__SERVICE_WAIT"] = "300"


PLATFORM_REGISTRY = {
    "WandBPlatform": WandBPlatform,
    "TensorboardPlatform": TensorboardPlatform,
    "ClearmlPlatform": ClearmlPlatform,
    "NoPlatform": NoPlatform,
}


@dataclass
class HoiTrainConfig:
    # training parameters
    debug_mode: bool = True
    save_dir: str = "outputs/grab_train"
    grab_dataset_path: str = GRAB_DATA_PATH
    save_interval: int = 20000
    num_steps: int = 200000
    lr: float = 0.0001
    adam_beta2: float = 0.999
    lr_anneal_steps: int = 0
    log_interval: int = 1000
    overwrite: bool = False
    seed: int = 42
    device: int = 0
    train_platform_type: str = "WandBPlatform"
    wandb_project: str = "grab"
    resume_checkpoint: str = ""
    weight_decay: float = 0.0
    max_grad_norm: Optional[float] = None
    use_ema: bool = True
    avg_model_beta: float = 0.9999
    unconstrained: bool = False

    # data parameters
    dataset: str = ""  # required by training loop
    batch_size: int = 16
    data_load_lim: Optional[int] = None
    pcd_n_points: int = 512
    pcd_augment_rot_z: bool = True
    pcd_augment_jitter: bool = True
    fps: int = 20
    feature_names: Optional[str] = "cphoi"
    grab_split: Optional[str] = "train"
    grab_seq_paths_csv: str = ""
    grab_seq_paths_file: str = ""
    deterministic_overfit: bool = False
    use_object_displacement: bool = False
    object_translation_relative_to_root: bool = False
    use_root_displacement: bool = False
    x0_as_condition: bool = False
    object_slot_size: int = 9  # 9 = legacy global, 18 = wrist-relative mixture

    # diffusion parameters
    diffusion_steps: int = 40
    noise_schedule: str = "cosine"
    sigma_small: bool = True

    # model parameters
    context_len: int = 15
    pred_len: int = 70
    layers: int = 8
    obj_encoder_type: str = "pointwise"  # "pointwise" (PointNet2) | "bps"

    # Generation parameters
    guidance_param: float = 2.5
    autoregressive_include_prefix: bool = True

    zero_prefix_prob: float = 0.0
    mask_frames: bool = True
    cond_mask_prob: Optional[float] = 0.1

    lambda_fc: float = 0.0
    lambda_rcxyz: float = 0.0
    lambda_target_loc: float = 0.0
    lambda_vel: float = 0.0
    lambda_obj_loss: float = 10.0

    # Training-time geometric losses for GRAB
    fk_enabled: bool = False
    lambda_fk_joint_velocity: float = 0.0
    lambda_fk_joint_position: float = 0.0
    lambda_fk_obj_velocity: float = 0.0
    lambda_fk_obj_rot_velocity: float = 0.0
    lambda_fk_root_velocity: float = 0.0
    fk_n_simplify_hands: int = 400
    fk_n_simplify_object: int = 1500
    fk_object_point_scale: float = 1.0
    lambda_fk_dist: float = 2.0
    fk_dist_tau_approach: float = 0.18
    fk_dist_tau_contact: float = 0.02
    fk_dist_gate_alpha: float = 80.0
    fk_dist_huber_delta: float = 0.05
    fk_dist_penetration_margin: float = 0.003
    fk_dist_lambda_pull: float = 2.0
    fk_dist_lambda_penetration: float = 10.0
    # ── 18D mixture auxiliary losses (only active when object_slot_size=18) ──
    lambda_fk_mixture_weight: float = 0.0     # MSE on softmax weights vs GT proximity targets
    fk_mixture_weight_contact_radius: float = 0.15  # proximity gate radius for GT weight targets (m)
    lambda_fk_obj_trans_18d: float = 0.0      # MSE on mixture-decoded world translation vs GT free_trans
    lambda_fk_wrist_offset: float = 0.0       # MSE on predicted vs GT wrist-relative offsets (rel_l, rel_r)

    # ############################################################
    # Non relevant parameters required by the training loop --->
    # ############################################################
    eval_during_training: bool = False
    keyframe_cond_type: str = ""
    spatial_condition: Optional[str] = None
    multi_target_cond: bool = False
    gen_during_training: bool = False

    augment_xy_plane_prob: float = 0.0


cs = ConfigStore.instance()
cs.store(name="hoi_train_cfg", node=HoiTrainConfig)


def _resolve_grab_seq_paths(args: HoiTrainConfig) -> Optional[List[str]]:
    if args.grab_seq_paths_csv and args.grab_seq_paths_file:
        raise ValueError(
            "Set only one of grab_seq_paths_csv or grab_seq_paths_file."
        )

    if args.grab_seq_paths_csv:
        csv_text = args.grab_seq_paths_csv.strip().strip("'\"")
        paths = []
        for p in csv_text.split(","):
            cleaned = p.strip().strip("'\"")
            if cleaned:
                paths.append(cleaned)
        return paths or None

    if args.grab_seq_paths_file:
        with open(args.grab_seq_paths_file, "r") as f:
            paths = []
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                paths.append(line.strip("'\""))
        return paths or None

    return None


def train(args: HoiTrainConfig):
    if args.seed is not None:
        fixseed(args.seed)

    # Initialise distributed FIRST so we can use get_rank() / get_world_size()
    # throughout the rest of train().
    dist_util.setup_dist(args.device)

    import torch.distributed as _dist
    _is_ddp = _dist.is_initialized() and _dist.get_world_size() > 1
    _is_rank0 = (not _is_ddp) or _dist.get_rank() == 0

    # Only rank 0 creates the save directory and writes args.json / starts WandB.
    if args.save_dir is None:
        raise FileNotFoundError("save_dir was not specified.")
    if _is_rank0:
        if os.path.exists(args.save_dir) and not args.overwrite:
            raise FileExistsError("save_dir [{}] already exists.".format(args.save_dir))
        elif not os.path.exists(args.save_dir):
            os.makedirs(args.save_dir)
        args_path = os.path.join(args.save_dir, "args.json")
        with open(args_path, "w") as fw:
            json.dump(
                OmegaConf.to_container(args, resolve=True), fw, indent=4, sort_keys=True
            )
    if _is_ddp:
        _dist.barrier()  # other ranks wait until save_dir exists

    TrainPlatform = PLATFORM_REGISTRY[args.train_platform_type]
    if _is_rank0:
        train_platform = TrainPlatform(args.save_dir, project=args.wandb_project)
        train_platform.report_args(dict(args), name="Args")
    else:
        # Non-rank-0 processes use a no-op platform
        train_platform = NoPlatform(args.save_dir)

    print("Creating data loader...")

    grab_seq_paths = _resolve_grab_seq_paths(args)
    lim = None if grab_seq_paths is not None else args.data_load_lim
    grab_split = None if grab_seq_paths is not None else args.grab_split
    if grab_seq_paths is not None:
        print(f"Using explicit GRAB sequence list ({len(grab_seq_paths)} sequences).")

    import torch.distributed as _dist
    _distributed = _dist.is_initialized() and _dist.get_world_size() > 1

    data = get_cphoi_dataloader(
        grab_dataset_path=args.grab_dataset_path,
        batch_size=args.batch_size,
        experiment_dir=args.save_dir,
        is_training=True,
        context_len=args.context_len,
        pred_len=args.pred_len,
        lim=lim,
        n_points=args.pcd_n_points,
        fps=args.fps,
        pcd_augment_rot_z=args.pcd_augment_rot_z,
        pcd_augment_jitter=args.pcd_augment_jitter,
        feature_names=args.feature_names,
        grab_split=grab_split,
        grab_seq_paths=grab_seq_paths,
        augment_xy_plane_prob=args.augment_xy_plane_prob,
        deterministic_overfit=args.deterministic_overfit,
        use_object_displacement=args.use_object_displacement,
        object_translation_relative_to_root=args.object_translation_relative_to_root,
        use_root_displacement=args.use_root_displacement,
        x0_as_condition=args.x0_as_condition,
        object_slot_size=args.object_slot_size,
        distributed=_distributed,
    )

    print("creating model and diffusion...")
    diffusion = create_gaussian_diffusion(args)
    model = HOIModel(
            pred_len=args.pred_len,
            context_len=args.context_len,
            n_feats=data.dataset.n_feats,
            num_layers=args.layers,
            cond_mask_prob=args.cond_mask_prob,
            x0_as_condition=args.x0_as_condition,
            obj_encoder_type=args.obj_encoder_type,
        )
    model.to(dist_util.dev())

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    clip_params = sum(p.numel() for p in model.clip_model.parameters()) / 1e6
    print(f"Total params: {total_params:.2f}M  |  Trainable (non-CLIP): {trainable_params:.2f}M  |  CLIP (frozen): {clip_params:.2f}M")
    fk_wrapper = None
    if args.fk_enabled:
        print("Creating GRAB FK wrapper...")
        fk_cfg = GrabGeomConfig(
            enabled=True,
            lambda_joint_velocity=args.lambda_fk_joint_velocity,
            lambda_joint_position=args.lambda_fk_joint_position,
            lambda_obj_velocity=args.lambda_fk_obj_velocity,
            lambda_obj_rot_velocity=args.lambda_fk_obj_rot_velocity,
            lambda_root_velocity=args.lambda_fk_root_velocity,
            n_simplify_hands=args.fk_n_simplify_hands,
            n_simplify_object=args.fk_n_simplify_object,
            object_translation_relative_to_root=args.object_translation_relative_to_root,
            use_object_displacement=args.use_object_displacement,
            use_root_displacement=args.use_root_displacement,
            x0_as_condition=args.x0_as_condition,
            object_point_scale=args.fk_object_point_scale,
            lambda_dist=args.lambda_fk_dist,
            dist_tau_approach=args.fk_dist_tau_approach,
            dist_tau_contact=args.fk_dist_tau_contact,
            dist_gate_alpha=args.fk_dist_gate_alpha,
            dist_huber_delta=args.fk_dist_huber_delta,
            dist_penetration_margin=args.fk_dist_penetration_margin,
            dist_lambda_pull=args.fk_dist_lambda_pull,
            dist_lambda_penetration=args.fk_dist_lambda_penetration,
            object_slot_size=args.object_slot_size,
            # ── 18D mixture auxiliary losses ──────────────────────────────────
            lambda_mixture_weight=args.lambda_fk_mixture_weight,
            mixture_weight_contact_radius=args.fk_mixture_weight_contact_radius,
            lambda_obj_trans_18d=args.lambda_fk_obj_trans_18d,
            lambda_wrist_offset=args.lambda_fk_wrist_offset,
            jitter_fps=float(args.fps),
        )
        fk_wrapper = GrabGeomWrapper(
            normalizer=data.dataset.normalizer,
            feature_processor=data.dataset.feature_processor,
            pred_len=args.pred_len,
            config=fk_cfg,
            device=str(dist_util.dev()),
        )

    print("Training...")
    TrainLoop(args, train_platform, model, diffusion, data, fk_wrapper=fk_wrapper).run_loop()
    train_platform.close()


@hydra.main(version_base=None, config_name="hoi_train_cfg")
def main(cfg: HoiTrainConfig):
    dist_util.setup_dist(cfg.device)
    assert torch.cuda.is_available()
    if cfg.debug_mode:
        device = get_least_busy_device()
        cfg.device = device.index
        dist_util.setup_dist(device.index)
        print("Debug mode ⚠️")
        cfg.train_platform_type = "NoPlatform"
        cfg.save_dir = os.path.join(os.path.expanduser("~"), "Experiments", "cphoi_debug")
        cfg.augment_xy_plane_prob = 0.1
        cfg.data_load_lim = 16
        cfg.batch_size = 16
        cfg.save_interval = 1000
        cfg.context_len = 5
        cfg.pred_len = 10
        # cfg.augment_xy_plane = True
        # cfg.motion_suffix_prob = 0.2
        # cfg.motion_suffix_max_len = 4

        if os.path.exists(cfg.save_dir):
            shutil.rmtree(cfg.save_dir)
    train(cfg)


if __name__ == "__main__":
    main()


