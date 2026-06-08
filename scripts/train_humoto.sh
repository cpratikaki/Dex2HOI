#!/usr/bin/env bash
# set -euo pipefail


HUMOTO_TRAIN_TXT=${HUMOTO_TRAIN_TXT:-"data/train_humoto.txt"}
HUMOTO_OBJECT_DIR=${HUMOTO_OBJECT_DIR:-"humoto_objects_0805"}


REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

python -m model.hoi.humoto_train \
  humoto_seq_paths_file="$HUMOTO_TRAIN_TXT" \
  object_model_path="$HUMOTO_OBJECT_DIR" \
  save_dir="outputs/testhumoto2obj" \
  \
  model_type=twoobj \
  layers=8 \
  cross_attn_layers=8 \
  num_object_slots=2 \
  obj_slot_size=18 \
  obj_a_slot=0 \
  obj_b_slot=1 \
  obj_encoder_type=bps \
  bps_radius=0.8 \
  input_process_hidden_dim=1024 \
  fusion_type=transformer \
  batch_size=32 \
  context_len=10 \
  pred_len=60 \
  num_workers=4 \
  sequence_limit=null \
  guidance_param=2.5 \
  \
  use_object_displacement=true \
  use_root_displacement=true \
  x0_as_condition=true \
  data_y_up=true \
  \
  fk_enabled=true \
  fk_y_up=true \
  fk_object_point_scale=0.1 \
  lambda_fk_joint_velocity=1.0 \
  lambda_fk_joint_position=0.5 \
  lambda_fk_root_velocity=0.1 \
  lambda_fk_obj_velocity=1.5 \
  lambda_fk_obj_rot_velocity=0.0 \
  lambda_fk_dist=2.0 \
  \
  lambda_fk_mixture_weight=1.5 \
  lambda_fk_obj_trans_18d=1.0 \
  lambda_fk_wrist_offset=0.5 \
  \
  overwrite=true \
  diffusion_steps=10 \
  noise_schedule=cosine \
  sigma_small=true \
  lr=1e-4 \
  max_grad_norm=1.0 \
  lambda_obj_loss=10.0 \
  cond_mask_prob=0.1 \
  use_ema=true \
  log_interval=50 \
  save_interval=10000 \
  normalizer_sample_size=2000 \
  num_steps=300000 \
  seed=42 \
  freeze_text_encoder=true \
  train_platform_type=WandBPlatform \
  wandb_project=Dex2HOI
