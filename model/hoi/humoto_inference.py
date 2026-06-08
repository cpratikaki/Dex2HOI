
from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
import numpy as np
import torch

from model.diffusion_planner.utils import dist_util
from model.diffusion_planner.utils.model_util import (
    create_gaussian_diffusion,
    load_saved_model,
)
from model.diffusion_planner.utils.sampler_util import ClassifierFreeSampleModel
from model.hoi.hoi_motion_fusion import HOIMotionFusion, TwoObjInterGenConfig
from model.hoi.humoto_dataset_multiobj import (
    get_humoto_multiobj_dataloader,
    displacement_to_absolute,
    displacement_to_absolute_x0_cond,
)
from model.hoi.obj_slot_utils import (
    SLOT18_SIZE,
    decode_obj_translation_18d,
    resolve_18d_gt_to_9d,
)
from model.hoi.humoto_train import HumotoTrainConfig as HumotoHoiTrainConfig
from model.general_utils import get_least_busy_device
from model.inference_utils import auto_regressive_sampler
from model.model_utils import model_kwargs_to_device
from human_model.bone_names import MIXAMO_BONE_NAMES
from human_model.human_model import HUMAN_MODEL_DIR, HumanModelDifferentiable
from utils.load_humoto import get_transformed_object, load_object_model
from utils.np_torch_conversion import dict_to_torch
from utils.pytorch3d_render_helper import (
    create_chessboard_mesh,
    render_sequence,
)
from utils.rotation_helper import quaternion_to_matrix
from model.body_model_utils.geometry import rotation_6d_to_matrix, matrix_to_quaternion


def _sanitize_text_for_filename(text: str, max_len: int = 80) -> str:
    """Convert free text into a compact filesystem-safe slug."""
    if not text:
        return "notext"
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return (text[:max_len].rstrip("_") or "notext")


def _build_render_video_name(sample_index: int, num_object_slots: int, text: str) -> str:
    obj_tag = "1obj" if int(num_object_slots) == 1 else "2obj"
    text_slug = _sanitize_text_for_filename(text)
    return f"sample{sample_index:04d}_{obj_tag}_{text_slug}"


@dataclass
class HumotoInferenceConfig:
    """Configuration for Humoto two-object inference."""

    # Model and training
    model_path: str
    train_run_dir: str

    # Dataset
    humoto_seq_root: str = ""
    humoto_seq_paths_file: str = ""
    sequence_paths: Optional[list[str]] = None
    object_model_path: str = ""

    # Generation parameters
    batch_size_gen: int = 1
    context_len: int = 10
    pred_len: int = 60
    seq_len: Optional[int] = None
    fps: int = 30
    num_workers: int = 2
    limit_batches: Optional[int] = 180
    seed: Optional[int] = 42
    guidance_param: float = 2.5
    autoregressive_include_prefix: bool = True
    total_gen_frames: Optional[int] = 70
    device: Optional[int] = None

    # Model architecture
    num_object_slots: int = 2
    object_n_points: int = 128
    bone_names: Optional[str] = None
    obj_slot_size: int = 18
    obj_a_slot: int = 0
    obj_b_slot: int = 1
    cross_attn_layers: int = 8
    disable_object_conditioning: bool = False
    root_bone: Optional[str] = None

    # Displacement mode
    use_object_displacement: bool = True
    object_translation_relative_to_root: bool = False
    use_root_displacement: Optional[bool] = True
    x0_as_condition: bool = True
    data_y_up: bool = True

    # Output options
    out_dir: str = "checkpoints/humoto/inference"
    save_humoto_sequence: bool = True
    save_fbx: bool = True
    save_fbx_character_template: str = ""  # Path to character FBX template; auto-detected if empty
    visualize: bool = False
    visualize_max: int = 4000
    visualize_image_size: Tuple[int, int] = (900, 1600)
    visualize_render_batch_size: int = 50
    visualize_y_up: bool = True
    visualize_bone_model: str = "mixamo_bone"
    visualize_ground_size: int = 10
    visualize_ground_square: float = 1.0
    visualize_include_text: bool = True

    # Training config (loaded from checkpoint)
    train: HumotoHoiTrainConfig = field(default_factory=HumotoHoiTrainConfig)


cs = ConfigStore.instance()
cs.store(name="humoto_inference_cfg", node=HumotoInferenceConfig)


def _parse_bone_names(bone_names: Optional[str]) -> list[str]:
    """Parse bone names from comma-separated string or return default."""
    if bone_names:
        return [b.strip() for b in bone_names.split(",") if b.strip()]
    return list(MIXAMO_BONE_NAMES)


def _prepare_cfg(cfg: HumotoInferenceConfig) -> None:
    """Prepare config by syncing with training config."""
    if cfg.use_root_displacement is None:
        train_flag = getattr(cfg.train, "use_root_displacement", None)
        cfg.use_root_displacement = (
            bool(train_flag) if train_flag is not None else bool(cfg.use_object_displacement)
        )
    cfg.train.save_dir = cfg.train_run_dir
    cfg.train.context_len = cfg.context_len
    cfg.train.pred_len = cfg.pred_len
    cfg.train.fps = cfg.fps
    cfg.train.humoto_seq_root = cfg.humoto_seq_root
    cfg.train.autoregressive_include_prefix = cfg.autoregressive_include_prefix
    cfg.train.num_object_slots = cfg.num_object_slots
    cfg.train.object_n_points = cfg.object_n_points
    cfg.train.obj_slot_size = cfg.obj_slot_size
    cfg.train.obj_a_slot = cfg.obj_a_slot
    cfg.train.obj_b_slot = cfg.obj_b_slot
    cfg.train.cross_attn_layers = cfg.cross_attn_layers
    cfg.train.use_root_displacement = cfg.use_root_displacement


def _load_train_args(cfg: HumotoInferenceConfig) -> dict[str, Any]:
    args_path = os.path.join(cfg.train_run_dir, "args.json")
    if not os.path.exists(args_path):
        print(f"Warning: training args.json not found at {args_path}")
        return {}
    with open(args_path, "r", encoding="utf-8") as fh:
        train_args = json.load(fh)
    for key, val in train_args.items():
        if hasattr(cfg.train, key):
            setattr(cfg.train, key, val)
    return train_args


def _split_features(
    features: torch.Tensor, num_bones: int, num_object_slots: int, object_slot_size: int = 9
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Split feature tensor into human rotation, root translation, and object poses.

    Args:
        features: (seq_len, n_feats) - normalized features
        num_bones: Number of bones in human skeleton
        num_object_slots: Number of object slots
        object_slot_size: Size of each object slot (9 = no velocity, 12 = with velocity)

    Returns:
        human_rot6d: (seq_len, num_bones, 6)
        root_trans: (seq_len, 3)
        obj_pose: (seq_len, num_object_slots, object_slot_size)
    """
    base_dim = num_bones * 6
    if features.shape[1] < base_dim + 3 + num_object_slots * object_slot_size:
        raise ValueError(
            f"Feature dimension {features.shape[1]} too small for "
            f"{num_bones} bones + 3 trans + {num_object_slots}*{object_slot_size} objects"
        )

    human_rot6d = features[:, :base_dim].reshape(features.shape[0], num_bones, 6)
    root_trans = features[:, base_dim : base_dim + 3]
    obj_flat = features[:, base_dim + 3 : base_dim + 3 + num_object_slots * object_slot_size]
    obj_pose = obj_flat.reshape(features.shape[0], num_object_slots, object_slot_size)

    return human_rot6d, root_trans, obj_pose


def _decode_pose_params(
    features: torch.Tensor,
    bone_names: Sequence[str],
    root_bone: str,
    num_object_slots: int,
    metadata: dict,
    object_slot_size: int = 9,
    use_object_displacement: bool = False,
    object_translation_relative_to_root: bool = False,
    use_root_displacement: bool = False,
    x0_as_condition: bool = False,
    root_x0: Optional[torch.Tensor] = None,
    obj_x0: Optional[torch.Tensor] = None,
    fk_model: Optional[Any] = None,
    context_len: int = 0,
) -> Tuple[dict, dict, list[str]]:
    """
    Decode normalized features into pose parameters.

    Args:
        features: (seq_len, n_feats) denormalized features
        bone_names: List of bone names
        root_bone: Name of root bone
        num_object_slots: Number of object slots
        metadata: Metadata dict with object names and masks
        object_slot_size: Size of each object slot (9 = no velocity, 12 = with velocity)
        use_object_displacement: If True, convert displacement representation back to
            absolute positions for visualization.
        x0_as_condition: If True, use external x0 values for reconstruction.
        root_x0: (3,) tensor with root initial position (required if x0_as_condition=True)
        obj_x0: (num_slots, 3) tensor with object initial positions (required if x0_as_condition=True)
    Returns:
        armature_pose_params: {bone_name: (seq_len, 7)} - quat + trans
        object_pose_params: {obj_name: (seq_len, object_slot_size)} - rot6d + trans [+ velocity]
        object_names: List of object names
    """
    human_rot6d, root_trans, obj_pose = _split_features(
        features, len(bone_names), num_object_slots, object_slot_size
    )

    # Convert root displacement to absolute positions if needed
    if use_root_displacement:
        if x0_as_condition:
            if root_x0 is not None:
                root_trans = root_trans + root_x0  # (seq_len, 3) + (3,) broadcasts
            else:
                print(
                    "[Inference] warning: use_root_displacement=True with x0_as_condition=True "
                    "but root_x0 is missing; keeping predicted root displacement."
                )
        else:
            # Legacy mode: frame 0 contains absolute position
            root_x0 = root_trans[0:1, :].clone()  # (1, 3)
            root_trans[1:, :] = root_trans[1:, :] + root_x0  # Add x0 to get absolute positions

    # Convert object displacement to absolute positions if needed
    if use_object_displacement:
        if object_slot_size == SLOT18_SIZE:
            # 18D: displacement is only on free_trans (dims 12:15)
            for slot_idx in range(obj_pose.shape[1]):
                slot_data = obj_pose[:, slot_idx, :]  # (T, 18)
                if x0_as_condition:
                    if obj_x0 is None:
                        raise ValueError("obj_x0 must be provided when x0_as_condition=True")
                    slot_x0 = obj_x0[slot_idx]  # (3,)
                    free = slot_data[:, 12:15].clone()
                    slot_data[0, 12:15] = slot_x0
                    slot_data[1:, 12:15] = free[1:] + slot_x0
                else:
                    x0_val = slot_data[0:1, 12:15].clone()
                    slot_data[1:, 12:15] = slot_data[1:, 12:15] + x0_val
                obj_pose[:, slot_idx, :] = slot_data
        else:
            if x0_as_condition:
                if obj_x0 is None:
                    raise ValueError("obj_x0 must be provided when x0_as_condition=True")
                for slot_idx in range(obj_pose.shape[1]):
                    slot_x0 = obj_x0[slot_idx]  # (3,)
                    obj_pose[:, slot_idx, :] = displacement_to_absolute_x0_cond(
                        obj_pose[:, slot_idx, :], slot_x0
                    )
            else:
                for slot_idx in range(obj_pose.shape[1]):
                    obj_pose[:, slot_idx, :] = displacement_to_absolute(obj_pose[:, slot_idx, :])

    # Recover global object translation from root-relative representation if requested.
    if object_translation_relative_to_root:
        if object_slot_size == SLOT18_SIZE:
            # For 18D: only free_trans (dims 12:15) is in root-relative space
            obj_pose[:, :, 12:15] = obj_pose[:, :, 12:15] + root_trans.unsqueeze(1)
        elif object_slot_size in (9, 12):
            trans_slice = slice(6, 9)
            obj_pose[:, :, trans_slice] = obj_pose[:, :, trans_slice] + root_trans.unsqueeze(1)
        elif object_slot_size == 7:
            trans_slice = slice(4, 7)
            obj_pose[:, :, trans_slice] = obj_pose[:, :, trans_slice] + root_trans.unsqueeze(1)
        else:
            raise ValueError(
                f"Unsupported object_slot_size={object_slot_size} for translation recovery."
            )

    # Convert rotation 6D to quaternions
    human_quats = matrix_to_quaternion(rotation_6d_to_matrix(human_rot6d))

    # Build armature pose params
    armature_pose_params = {}
    zeros = torch.zeros_like(root_trans)
    for idx, bone_name in enumerate(bone_names):
        trans = root_trans if bone_name == root_bone else zeros
        armature_pose_params[bone_name] = torch.cat(
            [human_quats[:, idx, :], trans], dim=1
        )

    # ── Resolve 18D → 9D using FK-derived wrist transforms ─────────────
    if object_slot_size == SLOT18_SIZE and fk_model is not None:
        # Build pose matrices for FK (same format as humoto_fk_wrapper)
        T_seq = human_rot6d.shape[0]
        pose_params_fk = {}
        zeros_fk = torch.zeros(T_seq, 3, device=human_rot6d.device)
        for idx_b, bone_name in enumerate(bone_names):
            rot = rotation_6d_to_matrix(human_rot6d[:, idx_b, :])  # (T, 3, 3)
            trans_b = root_trans if bone_name == root_bone else zeros_fk
            tfm = torch.eye(4, device=human_rot6d.device).unsqueeze(0).expand(T_seq, -1, -1).clone()
            tfm[:, :3, :3] = rot
            tfm[:, :3, 3] = trans_b
            pose_params_fk[bone_name] = tfm

        with torch.no_grad():
            bone_transforms = fk_model.compute_bone_transforms(pose_params_fk)
            joint_positions = fk_model.compute_joint_positions(pose_params_fk, bone_transforms)
        # Find wrist bone names & extract transforms
        left_wrist_name = right_wrist_name = None
        for name in bone_names:
            if left_wrist_name is None and "LeftHand" in name and "Finger" not in name and "Thumb" not in name:
                left_wrist_name = name
            if right_wrist_name is None and "RightHand" in name and "Finger" not in name and "Thumb" not in name:
                right_wrist_name = name
        if left_wrist_name is None or right_wrist_name is None:
            for name in bone_names:
                if "LeftWrist" in name and left_wrist_name is None:
                    left_wrist_name = name
                if "RightWrist" in name and right_wrist_name is None:
                    right_wrist_name = name

        if left_wrist_name is not None and right_wrist_name is not None:
            left_wrist_pos = joint_positions[left_wrist_name].unsqueeze(1)    # (T, 1, 3)
            right_wrist_pos = joint_positions[right_wrist_name].unsqueeze(1)  # (T, 1, 3)
            # Use GLOBAL bone rotation from accumulated FK chain (bone_transforms),
            # matching the convention used by both the dataset encoding
            # (humoto_dataset_multiobj._compute_wrist_data) and the training FK
            # wrapper (humoto_fk_wrapper._get_global_wrist_rots).  The previous
            # code incorrectly used LOCAL per-bone rot6d, producing wrong world
            # positions whenever parent bones (shoulder/elbow) rotated the chain.
            left_wrist_rot = bone_transforms[left_wrist_name][:, :3, :3].unsqueeze(1)   # (T, 1, 3, 3)
            right_wrist_rot = bone_transforms[right_wrist_name][:, :3, :3].unsqueeze(1)  # (T, 1, 3, 3)

            # Decode mixture translation for each slot
            trans_world = decode_obj_translation_18d(
                obj_pose,                          # (T, S, 18)
                wrist_pos_left=left_wrist_pos,     # (T, 3)
                wrist_rot_left=left_wrist_rot,     # (T, 3, 3)
                wrist_pos_right=right_wrist_pos,   # (T, 3)
                wrist_rot_right=right_wrist_rot,   # (T, 3, 3)
            )  # (T, S, 3)

            # Bug 2 fix: for GT prefix frames, use free_trans directly instead
            # of mixture decode to match the training convention (see
            # resolve_18d_gt_to_9d).  The mixture can shift the object when
            # learned weight logits assign non-trivial wrist branch weights.
            if context_len > 0:
                gt_9d = resolve_18d_gt_to_9d(obj_pose[:context_len])  # (C, S, 9)
                trans_world[:context_len] = gt_9d[..., 6:9]

            # Build 9D slots [rot6d(6) | trans(3)]
            obj_pose = torch.cat([obj_pose[:, :, :6], trans_world], dim=-1)  # (T, S, 9)
            # Note: object_slot_size stays 18 for the function's return type,
            # but the actual obj_pose tensor is now 9D.
        else:
            print("[Inference] Warning: Could not find wrist bones; "
                  "falling back to free_trans branch for 18D decode.")
            obj_pose = torch.cat([obj_pose[:, :, :6], obj_pose[:, :, 12:15]], dim=-1)

    # Extract object names and masks from metadata
    object_names = list(metadata.get("object_names") or [])
    object_mask = list(metadata.get("object_mask") or [])
    while len(object_mask) < num_object_slots:
        object_mask.append(True)
    while len(object_names) < num_object_slots:
        object_names.append(f"object_{len(object_names)}")

    # Build object pose params
    object_pose_params = {}
    for slot_idx in range(num_object_slots):
        name = object_names[slot_idx]
        if not object_mask[slot_idx]:
            continue
        object_pose_params[name] = obj_pose[:, slot_idx, :]

    return armature_pose_params, object_pose_params, object_names


def _build_humoto_sequence(
    armature_pose_params: dict, object_pose_params: dict
) -> dict:
    """
    Build HUMOTO sequence format from pose parameters.

    Args:
        armature_pose_params: {bone_name: (seq_len, 7)}
        object_pose_params: {obj_name: (seq_len, 9)}

    Returns:
        Sequence dict in HUMOTO format
    """
    bone_names = list(armature_pose_params.keys())
    seq_len = next(iter(armature_pose_params.values())).shape[0]

    # Build armature (per-frame dicts)
    armature = []
    for t in range(seq_len):
        frame = {
            bone: armature_pose_params[bone][t].tolist() for bone in bone_names
        }
        armature.append(frame)

    # Build objects (per-object lists)
    # Object pose_params are (seq_len, 9) = [rot6d(6), trans(3)] in Y-up space.
    # HUMOTO pkl format expects [qw, qx, qy, qz, tx, ty, tz] in Z-up (Blender) space.
    # During dataset loading, objects are converted Z-up → Y-up via Z_UP_TO_Y_UP @ T.
    # Here we apply the inverse: Y_UP_TO_Z_UP @ T.
    Y_UP_TO_Z_UP = torch.tensor(
        [[1, 0, 0, 0],
         [0, 0, -1, 0],
         [0, 1, 0, 0],
         [0, 0, 0, 1]],
        dtype=torch.float32,
    )

    objects = {}
    for name, pose in object_pose_params.items():
        rot6d = pose[:, :6]   # (seq_len, 6)
        trans = pose[:, 6:9]  # (seq_len, 3)
        rot_mat = rotation_6d_to_matrix(rot6d)      # (seq_len, 3, 3)
        quat = matrix_to_quaternion(rot_mat)         # (seq_len, 4) [w, x, y, z]
        obj_7d = torch.cat([quat, trans], dim=1)     # (seq_len, 7)

        # Convert Y-up → Z-up using 4x4 homogeneous transform
        obj_4x4 = quaternion_to_matrix(obj_7d)       # (seq_len, 4, 4)
        obj_4x4_zup = Y_UP_TO_Z_UP @ obj_4x4        # (seq_len, 4, 4)
        rot_3x3_zup = obj_4x4_zup[:, :3, :3]        # (seq_len, 3, 3)
        trans_zup = obj_4x4_zup[:, :3, 3]            # (seq_len, 3)
        quat_zup = matrix_to_quaternion(rot_3x3_zup) # (seq_len, 4)
        obj_7d_zup = torch.cat([quat_zup, trans_zup], dim=1)  # (seq_len, 7)

        objects[name] = [obj_7d_zup[t].tolist() for t in range(seq_len)]

    return {"armature": armature, "objects": objects}


def _save_humoto_sequence(
    out_dir: str, sample_name: str, seq_data: dict, text: str
) -> None:
    """Save sequence in HUMOTO format (pickle + YAML)."""
    import pickle

    os.makedirs(out_dir, exist_ok=True)
    seq_dir = os.path.join(out_dir, sample_name)
    os.makedirs(seq_dir, exist_ok=True)

    # Save pickle
    pkl_path = os.path.join(seq_dir, f"{sample_name}.pkl")
    with open(pkl_path, "wb") as fh:
        pickle.dump(seq_data, fh)

    # Save YAML with text
    if text:
        try:
            import yaml
        except ImportError:
            return
        yaml_path = os.path.join(seq_dir, f"{sample_name}.yaml")
        with open(yaml_path, "w", encoding="utf-8") as fh:
            yaml.safe_dump({"short_script": text}, fh)



def _export_fbx(
    out_dir: str,
    sample_name: str,
    seq_data: dict,
    object_model_path: str,
    cfg: HumotoInferenceConfig,
) -> None:
    """
    Export sequence as FBX by invoking Blender headlessly.

    Requires the HUMOTO sequence pickle to already be saved (``save_humoto_sequence``
    must also be enabled, or the pickle must be written beforehand).

    Args:
        out_dir: Output directory (contains ``sample_name/sample_name.pkl``).
        sample_name: Name of the sample.
        seq_data: HUMOTO sequence dict (written to pkl if not already saved).
        object_model_path: Path to the object models root directory.
        cfg: Inference config.
    """
    import subprocess
    import sys

    # Ensure the pickle exists
    seq_dir = os.path.join(out_dir, sample_name)
    pkl_path = os.path.join(seq_dir, f"{sample_name}.pkl")
    if not os.path.exists(pkl_path):
        # Save it now so the Blender script can read it
        import pickle as _pickle
        os.makedirs(seq_dir, exist_ok=True)
        with open(pkl_path, "wb") as fh:
            _pickle.dump(seq_data, fh)

    # Resolve character template FBX
    character_fbx = cfg.save_fbx_character_template
    if not character_fbx:
        # Auto-detect from human_model directory
        character_fbx = os.path.join(
            HUMAN_MODEL_DIR, "human_model_with_texture_mixamo_bone.fbx"
        )
        if not os.path.exists(character_fbx):
            character_fbx = os.path.join(
                HUMAN_MODEL_DIR, "human_model_without_texture_mixamo_bone.fbx"
            )
    if not os.path.exists(character_fbx):
        print(f"  Warning: Character template FBX not found at {character_fbx}, skipping FBX export.")
        return

    # Locate the pkl_to_fbx.py script
    scripts_dir = os.path.join(os.path.dirname(__file__), "..", "..", "scripts")
    blender_script = os.path.normpath(os.path.join(scripts_dir, "pkl_to_fbx.py"))
    if not os.path.exists(blender_script):
        print(f"  Warning: pkl_to_fbx.py not found at {blender_script}, skipping FBX export.")
        return

    fbx_output = os.path.join(out_dir, f"{sample_name}.fbx")

    cmd = [
        sys.executable, blender_script,
        "--pkl", pkl_path,
        "--character_fbx", character_fbx,
        "--object_dir", object_model_path or "",
        "--output", fbx_output,
        "--fps", str(cfg.fps),
    ]

    print(f"  Exporting FBX for {sample_name}...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            print(f"  FBX export failed (exit {result.returncode}):")
            for line in result.stderr.strip().splitlines()[-10:]:
                print(f"    {line}")
        else:
            print(f"  Saved FBX: {fbx_output}")
    except subprocess.TimeoutExpired:
        print("  Warning: FBX export timed out.")


def _visualize_sequence(
    out_dir: str,
    sample_name: str,
    armature_pose_params: dict,
    object_pose_params: dict,
    object_model_path: str,
    text: str,
    cfg: HumotoInferenceConfig,
) -> None:
    """
    Render sequence to video with human and two objects.

    Args:
        out_dir: Output directory
        sample_name: Name for output file
        armature_pose_params: Human pose parameters
        object_pose_params: Object pose parameters
        object_model_path: Path to object models
        text: Text description
        cfg: Inference config
    """
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("cv2 is required for visualization.") from exc

    device = dist_util.dev()
    y_up = cfg.visualize_y_up
    bone_model = cfg.visualize_bone_model
    y_up_tag = "yup" if y_up else "zup"
    human_model_path = os.path.join(
        HUMAN_MODEL_DIR, f"human_model_{bone_model}_{y_up_tag}.json"
    )

    # Load and forward human model
    human_model = HumanModelDifferentiable(
        character_data_path=human_model_path, device=str(device)
    )
    pose_params = {
        bone: armature_pose_params[bone].to(device) for bone in armature_pose_params
    }
    pose_params_matrix = {
        bone: quaternion_to_matrix(pose_params[bone]) for bone in pose_params
    }
    human_verts, human_joints = human_model(pose_params_matrix)
    human_faces = human_model.triangulated_faces_torch

    obj_models = {}
    if object_model_path:
        os.environ["HUMOTO_OBJECT_DIR"] = object_model_path
        for name in object_pose_params:
            obj_name = name.split(".")[0]
            obj_path = os.path.join(object_model_path, obj_name, f"{obj_name}.obj")
            model = load_object_model(obj_path)
            if model:
                obj_models[name] = dict_to_torch(model, device=device)

    # Transform objects and prepare for rendering
    seq_len = human_verts.shape[0]
    # Custom object colors (muted): obj1=muted purple, obj2=muted steel blue
    _obj_colors = [
        torch.tensor([0.52, 0.38, 0.60], device=device, dtype=torch.float32),          # muted purple
        torch.tensor([0.48, 0.58, 0.70], device=device, dtype=torch.float32),           # muted steel blue
    ]
    object_transformed = {}

    for idx, (name, pose) in enumerate(object_pose_params.items()):
        if name not in obj_models:
            continue
        transformed = get_transformed_object(obj_models[name], pose.to(device))
        if "mesh" not in transformed:
            continue

        obj_verts, obj_faces = transformed["mesh"]
        obj_color = _obj_colors[idx % len(_obj_colors)]

        # Store in format expected by render_sequence: (verts, faces, color)
        object_transformed[name] = (obj_verts, obj_faces, obj_color)

    # Create ground plane mesh
    ground = create_chessboard_mesh(
        board_size=cfg.visualize_ground_size,
        square_size=cfg.visualize_ground_square,
        device=device,
        y_up=y_up,
    )

    # Render frames
    image_size = tuple(cfg.visualize_image_size)
    frames = render_sequence(
        human_joints,
        human_verts,
        human_faces,
        object_transformed,
        image_size=image_size,
        render_batch_size=cfg.visualize_render_batch_size,
        device=device,
        ground=ground,
        y_up=y_up,
    )

    # Write video (mp4v first, then re-encode to H.264 for VS Code compatibility)
    tmp_path = os.path.join(out_dir, f"{sample_name}_tmp.mp4")
    out_path = os.path.join(out_dir, f"{sample_name}.mp4")
    height, width, _ = frames[0].shape
    writer = cv2.VideoWriter(
        tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), cfg.fps, (width, height)
    )
    for frame in frames:
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        if cfg.visualize_include_text and text:
            cv2.putText(
                bgr,
                text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                1,
            )
        writer.write(bgr)
    writer.release()
    # Re-encode to H.264 so VS Code and browsers can play it
    import subprocess
    subprocess.run(
        ["ffmpeg", "-y", "-i", tmp_path, "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "23", "-preset", "fast", "-an", out_path],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        os.remove(tmp_path)
    else:
        # ffmpeg failed, keep the mp4v version
        os.rename(tmp_path, out_path)
    print(f"  Saved video: {out_path}")




def run_inference(cfg: HumotoInferenceConfig) -> None:
    """Main inference loop."""
    device_ind = cfg.device if cfg.device is not None else get_least_busy_device().index
    dist_util.setup_dist(device_ind)
    train_args = _load_train_args(cfg)
    _prepare_cfg(cfg)

    if train_args:
        mismatches = []
        if "context_len" in train_args and cfg.context_len != train_args["context_len"]:
            mismatches.append(("context_len", train_args["context_len"], cfg.context_len))
        if "pred_len" in train_args and cfg.pred_len != train_args["pred_len"]:
            mismatches.append(("pred_len", train_args["pred_len"], cfg.pred_len))
        if "diffusion_steps" in train_args and cfg.train.diffusion_steps != train_args["diffusion_steps"]:
            mismatches.append(("diffusion_steps", train_args["diffusion_steps"], cfg.train.diffusion_steps))
        if "noise_schedule" in train_args and cfg.train.noise_schedule != train_args["noise_schedule"]:
            mismatches.append(("noise_schedule", train_args["noise_schedule"], cfg.train.noise_schedule))
        if "sigma_small" in train_args and cfg.train.sigma_small != train_args["sigma_small"]:
            mismatches.append(("sigma_small", train_args["sigma_small"], cfg.train.sigma_small))
        if "num_object_slots" in train_args and cfg.num_object_slots != train_args["num_object_slots"]:
            mismatches.append(("num_object_slots", train_args["num_object_slots"], cfg.num_object_slots))
        _ta_slot_size = train_args.get("obj_slot_size") or train_args.get("intergen_obj_slot_size")
        if _ta_slot_size is not None and cfg.obj_slot_size != _ta_slot_size:
            mismatches.append(("obj_slot_size", _ta_slot_size, cfg.obj_slot_size))
        _ta_cross = train_args.get("cross_attn_layers") or train_args.get("intergen_cross_attn_layers")
        if _ta_cross is not None and cfg.cross_attn_layers != _ta_cross:
            mismatches.append(("cross_attn_layers", _ta_cross, cfg.cross_attn_layers))
        if "use_object_displacement" in train_args and cfg.use_object_displacement != train_args["use_object_displacement"]:
            mismatches.append(("use_object_displacement", train_args["use_object_displacement"], cfg.use_object_displacement))
        if (
            "object_translation_relative_to_root" in train_args
            and cfg.object_translation_relative_to_root != train_args["object_translation_relative_to_root"]
        ):
            mismatches.append(
                (
                    "object_translation_relative_to_root",
                    train_args["object_translation_relative_to_root"],
                    cfg.object_translation_relative_to_root,
                )
            )
        if "use_root_displacement" in train_args and cfg.use_root_displacement != train_args["use_root_displacement"]:
            mismatches.append(("use_root_displacement", train_args["use_root_displacement"], cfg.use_root_displacement))
        if "x0_as_condition" in train_args and cfg.x0_as_condition != train_args["x0_as_condition"]:
            mismatches.append(("x0_as_condition", train_args["x0_as_condition"], cfg.x0_as_condition))
        if mismatches:
            print("\n=== WARNING: Inference config mismatches training args.json ===")
            for name, train_val, infer_val in mismatches:
                print(f"  {name}: train={train_val} vs infer={infer_val}")
            print("=" * 60 + "\n")

    if cfg.total_gen_frames is not None and cfg.total_gen_frames > cfg.context_len + cfg.pred_len:
        required_frames = cfg.total_gen_frames
        print(f"Autoregressive mode: generating {required_frames} total frames "
              f"({(required_frames - cfg.context_len) // cfg.pred_len} AR iterations of {cfg.pred_len} frames)")
    else:
        required_frames = cfg.context_len + cfg.pred_len
    object_model_path = cfg.object_model_path or os.environ.get("HUMOTO_OBJECT_DIR", "")
    if object_model_path:
        os.environ["HUMOTO_OBJECT_DIR"] = object_model_path

    bone_names = _parse_bone_names(cfg.bone_names)
    root_bone = cfg.root_bone or (
        "mixamorig:Hips" if "mixamorig:Hips" in bone_names else bone_names[0]
    )

    # Lazy FK model for 18D → 9D object slot resolution at decode time.
    _inference_fk_model: Optional[HumanModelDifferentiable] = None
    if cfg.obj_slot_size == SLOT18_SIZE:
        y_up_tag = "yup" if cfg.data_y_up else "zup"
        fk_path = os.path.join(HUMAN_MODEL_DIR, f"human_model_mixamo_bone_{y_up_tag}.json")
        if not os.path.isfile(fk_path):
            fk_path = os.path.join(HUMAN_MODEL_DIR, "human_model_data_yup.json")
        _inference_fk_model = HumanModelDifferentiable(
            character_data_path=fk_path, device="cpu",
        )
        print(f"[Inference] Loaded FK model for 18D decode from {fk_path}")

    # Load dataset
    print("Loading HUMOTO dataloader...")
    _seq_paths = cfg.sequence_paths
    if not _seq_paths and cfg.humoto_seq_paths_file:
        with open(cfg.humoto_seq_paths_file) as _f:
            _seq_paths = [l.strip() for l in _f if l.strip()]
    dataloader = get_humoto_multiobj_dataloader(
        data_root=cfg.humoto_seq_root or None,
        sequence_paths=_seq_paths,
        batch_size=cfg.batch_size_gen,
        experiment_dir=cfg.train_run_dir,
        is_training=False,
        context_len=cfg.context_len,
        pred_len=cfg.pred_len,
        seq_len=cfg.seq_len,
        num_object_slots=cfg.num_object_slots,
        n_points=cfg.object_n_points,
        object_model_path=object_model_path or None,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
        shuffle=False,
        bone_names=bone_names,
        object_slot_size=cfg.obj_slot_size,
        sequence_limit=cfg.train.sequence_limit,
        deterministic_overfit=cfg.train.deterministic_overfit,
        skip_large_objects=cfg.train.skip_large_objects,
        only_single_object=cfg.train.single_object_only,
        use_object_displacement=cfg.use_object_displacement,
        object_translation_relative_to_root=cfg.object_translation_relative_to_root,
        use_root_displacement=bool(cfg.use_root_displacement),
        x0_as_condition=cfg.x0_as_condition,
        y_up=cfg.data_y_up,
    )

    # Create diffusion
    diffusion = create_gaussian_diffusion(cfg.train)

    # Create model
    print("Creating two-object HOI model...")
    # Read fusion_type / hidden_dim from saved training args for correct architecture reconstruction
    _fusion_type = (train_args.get("fusion_type") or train_args.get("intergen_fusion_type", "transformer")) if train_args else "transformer"
    _fusion_heads = int((train_args.get("fusion_transformer_num_heads") or train_args.get("intergen_fusion_transformer_num_heads", 3))) if train_args else 3
    _hidden_dim = (train_args.get("input_process_hidden_dim") or train_args.get("intergen_input_process_hidden_dim", 1024)) if train_args else 1024
    _bps_radius = (
        float(train_args.get("bps_radius", getattr(cfg.train, "bps_radius", 0.3)))
        if train_args
        else float(getattr(cfg.train, "bps_radius", 0.3))
    )
    if _hidden_dim is not None:
        _hidden_dim = int(_hidden_dim)
    twoobj_cfg = TwoObjInterGenConfig(
        num_objects=cfg.num_object_slots,
        obj_slot_size=cfg.obj_slot_size,
        obj_a_slot=cfg.obj_a_slot,
        obj_b_slot=cfg.obj_b_slot,
        cross_attn_layers=cfg.cross_attn_layers,
        x0_as_condition=cfg.x0_as_condition,
        fusion_type=_fusion_type,
        fusion_transformer_num_heads=_fusion_heads,
        input_process_hidden_dim=_hidden_dim,
    )

    model = HOIMotionFusion(
        pred_len=cfg.pred_len,
        context_len=cfg.context_len,
        n_feats_multi=dataloader.dataset.n_feats,
        num_layers=cfg.train.layers,
        cond_mask_prob=cfg.train.cond_mask_prob,
        config=twoobj_cfg,
        obj_encoder_type=cfg.train.obj_encoder_type,
        bps_radius=_bps_radius,
    )

    # Load weights
    print(f"Loading model from {cfg.model_path}...")
    load_saved_model(model, cfg.model_path, use_avg=cfg.train.use_ema)

    # Wrap with classifier-free guidance if needed
    if cfg.guidance_param != 1.0:
        model = ClassifierFreeSampleModel(model)

    model.to(dist_util.dev())
    model.eval()

    # Save config
    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, "inference_args.json"), "w", encoding="utf-8") as fh:
        json.dump(OmegaConf.to_container(cfg, resolve=True), fh, indent=2)

    # Get normalizer
    dataset_normalizer_cpu = dataloader.dataset.normalizer
    assert dataset_normalizer_cpu is not None, "HUMOTO dataloader must have normalizer"
    dataset_normalizer = deepcopy(dataset_normalizer_cpu).to(dist_util.dev())

    # Inference loop
    print("Starting inference...")
    batch_counter = 0
    vis_counter = 0

    for motion, model_kwargs in dataloader:
        if cfg.limit_batches is not None and batch_counter >= cfg.limit_batches:
            break
        batch_counter += 1

        bs = motion.shape[0]
        motion = motion.to(dist_util.dev())
        model_kwargs_to_device(model_kwargs, dist_util.dev())
        y = model_kwargs["y"]
        root_x0_batch = y.get("root_x0")  # (batch, 3) or None
        obj_x0_batch = y.get("obj_x0")    # (batch, num_slots, 3) or None
        if root_x0_batch is None and cfg.x0_as_condition and bool(cfg.use_root_displacement):
            tfms_root_global = y.get("tfms_root_global")
            if isinstance(tfms_root_global, torch.Tensor) and tfms_root_global.ndim >= 3:
                root_x0_batch = tfms_root_global[:, :3, 3]
        base_model = model.model if hasattr(model, "model") else model

        # Pre-encode objects
        with torch.no_grad():
            if cfg.disable_object_conditioning:
                y["disable_object_conditioning"] = True
            elif "obj_points_list" in y:
                y["obj_emb_list"] = [
                    base_model.object_encoder(obj) for obj in y["obj_points_list"]
                ]

        # Set guidance scale
        if cfg.guidance_param != 1.0:
            model_kwargs["y"]["scale"] = torch.full(
                (bs,), cfg.guidance_param, device=dist_util.dev()
            )

        # Generate samples
        motion_shape = list(motion.shape)
        motion_shape[-1] = required_frames
        samples, _ = auto_regressive_sampler(
            cfg,
            model,
            required_frames=required_frames,
            sample_fn=diffusion.ddim_sample_loop,
            shape=motion_shape,
            model_kwargs=model_kwargs,
            seed=cfg.seed,
        )
            
        print(samples.shape)
        if not torch.isfinite(samples).all():
            print(
                f"[Inference] warning: non-finite normalized samples in batch {batch_counter}; "
                "sanitizing before decode/export."
            )
            samples = torch.nan_to_num(samples, nan=0.0, posinf=1e4, neginf=-1e4)

        # Denormalize and save
        sequences_normalized = samples.squeeze(2).permute(0, 2, 1)  # Keep normalized for debug
        sequences = dataset_normalizer.denormalize(sequences_normalized).cpu()
        if not torch.isfinite(sequences).all():
            print(
                f"[Inference] warning: non-finite denormalized sequences in batch {batch_counter}; "
                "sanitizing before save/export."
            )
            sequences = torch.nan_to_num(sequences, nan=0.0, posinf=1e4, neginf=-1e4)
        texts = model_kwargs["y"].get("text", [""] * bs)
        metadata = model_kwargs["y"].get("metadata", [{} for _ in range(bs)])

       
        out_path = os.path.join(cfg.out_dir, f"batch_{batch_counter:04d}.pt")
        torch.save(
            {"motions": sequences, "texts": texts, "metadata": metadata}, out_path
        )
        print(f"Saved batch {batch_counter} to {out_path}")

        # Per-sample processing — decode pose params and save .pt for every sample.
        for local_idx, seq in enumerate(sequences):
            if not torch.isfinite(seq).all():
                print(
                    f"[Inference] warning: skipping sample {batch_counter:04d}_{local_idx:02d} "
                    "due to non-finite features."
                )
                continue
            meta = metadata[local_idx] if local_idx < len(metadata) else {}

            # Extract x0 for this sample if available
            root_x0 = root_x0_batch[local_idx].cpu() if root_x0_batch is not None else None
            obj_x0 = obj_x0_batch[local_idx].cpu() if obj_x0_batch is not None else None

            armature_pose_params, object_pose_params, object_names = (
                _decode_pose_params(
                    seq, bone_names, root_bone, cfg.num_object_slots, meta,
                    cfg.obj_slot_size,
                    use_object_displacement=cfg.use_object_displacement,
                    object_translation_relative_to_root=cfg.object_translation_relative_to_root,
                    use_root_displacement=bool(cfg.use_root_displacement),
                    x0_as_condition=cfg.x0_as_condition,
                    root_x0=root_x0,
                    obj_x0=obj_x0,
                    fk_model=_inference_fk_model,
                    context_len=cfg.context_len,
                )
            )
            sample_name = f"sample_{batch_counter:04d}_{local_idx:02d}"
            render_name = _build_render_video_name(
                batch_counter * bs + local_idx,
                cfg.num_object_slots,
                texts[local_idx],
            )
            out_sample_path = os.path.join(cfg.out_dir, f"{sample_name}.pt")
            torch.save(
                {
                    "features": seq,
                    "text": texts[local_idx],
                    "metadata": meta,
                    "armature_pose_params": armature_pose_params,
                    "object_pose_params": object_pose_params,
                    "bone_names": bone_names,
                    "root_bone": root_bone,
                    "object_names": object_names,
                },
                out_sample_path,
            )

            if cfg.visualize or cfg.save_humoto_sequence or cfg.save_fbx:
                # Build HUMOTO sequence data (needed for pkl save and FBX export)
                seq_data = None
                if cfg.save_humoto_sequence or cfg.save_fbx:
                    seq_data = _build_humoto_sequence(
                        armature_pose_params, object_pose_params
                    )

                # Save HUMOTO sequence
                if cfg.save_humoto_sequence:
                    _save_humoto_sequence(
                        cfg.out_dir, sample_name, seq_data, texts[local_idx]
                    )

                # Export FBX
                if cfg.save_fbx and seq_data is not None:
                    _export_fbx(
                        cfg.out_dir,
                        sample_name,
                        seq_data,
                        cfg.object_model_path,
                        cfg,
                    )

                # Render video
                if cfg.visualize and vis_counter < cfg.visualize_max:
                    print(f"  Rendering video for {render_name}...")
                    _visualize_sequence(
                        cfg.out_dir,
                        render_name,
                        armature_pose_params,
                        object_pose_params,
                        cfg.object_model_path,
                        texts[local_idx],
                        cfg,
                    )
                    vis_counter += 1

    print(f"\nInference complete! Generated {batch_counter} batches.")
    print(f"Results saved to: {cfg.out_dir}")


@hydra.main(version_base=None, config_name="humoto_inference_cfg")
def main(cfg: HumotoInferenceConfig) -> None:
    run_inference(cfg)


if __name__ == "__main__":
    main()
