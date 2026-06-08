#!/usr/bin/env bash


set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

SAVE_DIR="outputs/testtraingrab"

PYTHON="${CONDA_PREFIX}/bin/python"
TORCHRUN="${CONDA_PREFIX}/bin/torchrun"

NPROC_PER_NODE="${NPROC_PER_NODE:-1}"

if [ "${NPROC_PER_NODE}" -gt 1 ]; then
    LAUNCHER="${TORCHRUN} --nproc_per_node=${NPROC_PER_NODE} --standalone"
else
    LAUNCHER="${PYTHON}"
fi

exec ${LAUNCHER} "model/hoi/hoi_train.py" \
    debug_mode=false \
    save_dir="${SAVE_DIR}" \
    overwrite=true \
    seed=42 \
    device=0 \
    train_platform_type=WandBPlatform \
    wandb_project=Dex2HOI \
    \
    batch_size=32 \
    num_steps=300000 \
    lr=0.0001 \
    adam_beta2=0.999 \
    save_interval=1000 \
    log_interval=500 \
    max_grad_norm=1.0 \
    use_ema=true \
    avg_model_beta=0.9999 \
    \
    feature_names=humoto \
    obj_encoder_type=bps \
    context_len=15 \
    pred_len=70 \
    layers=8 \
    diffusion_steps=8 \
    noise_schedule=cosine \
    sigma_small=true \
    cond_mask_prob=0.1 \
    mask_frames=true \
    guidance_param=2.5 \
    fps=20 \
    \
    grab_dataset_path=data/datasets/GRAB/grab_extracted/grab \
    augment_xy_plane_prob=0.5 \
    pcd_augment_rot_z=true \
    pcd_augment_jitter=true \
    pcd_n_points=512 \
    x0_as_condition=true \
    use_object_displacement=true \
    use_root_displacement=true \
    object_slot_size=18 \
    \
    fk_enabled=true \
    \
    lambda_fk_joint_velocity=0.5 \
    lambda_fk_joint_position=0.5 \
    lambda_fk_obj_velocity=0.5 \
    lambda_fk_obj_rot_velocity=0.5 \
    lambda_fk_root_velocity=0.5 \
    \
    lambda_fk_dist=2.0 \
    \
    lambda_fk_mixture_weight=1.0 \
    fk_mixture_weight_contact_radius=0.1 \
    lambda_fk_obj_trans_18d=1.0 \
    lambda_fk_wrist_offset=0.5
