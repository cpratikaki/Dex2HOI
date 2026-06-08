#!/usr/bin/env bash
set -euo pipefail
# Train the HuMoTo joints motion-text evaluator (CLIP + InfoNCE contrastive).
#
# Trains a Transformer motion encoder jointly with a frozen CLIP text encoder
# using symmetric InfoNCE.  The motion embeddings serve as features for FID /
# diversity / multimodality / mmdist / R-precision / MM_dist in run_eval_humoto.sh.
#
# Feature representation: FK Mixamo joint positions (65×3=195, root-centred) +
#   obj_a_trans(3) + obj_b_trans(3) = 201-dim.  Feature mean/std are saved
#   alongside the checkpoint for normalisation at eval time.
#
# Usage:
#   bash scripts/run_train_humoto_evaluator.sh
#   HUMOTO_DATASET_PATH=/custom/path SAVE_DIR=/custom/save bash scripts/run_train_humoto_evaluator.sh
#
# Optional env vars:
#   HUMOTO_DATASET_PATH  — dataset root (default: data/datasets/HUMOTO)
#   SAVE_DIR             — checkpoint directory (default: outputs/humoto_evaluator)
#   N_EPOCHS             — training epochs (default: 300)
#   BATCH_SIZE           — batch size (default: 64)
#   EXP_NAME             — wandb / logging name (default: humoto_joints_evaluator)

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

PYTHON="${CONDA_PREFIX}/bin/python"
HUMOTO_DATASET_PATH="${HUMOTO_DATASET_PATH:-data/datasets/HUMOTO}"
SAVE_DIR="${SAVE_DIR:-${REPO_ROOT}/outputs/humoto_evaluator}"
N_EPOCHS="${N_EPOCHS:-300}"
BATCH_SIZE="${BATCH_SIZE:-64}"
EXP_NAME="${EXP_NAME:-humoto_joints_evaluator}"


echo "[INFO] Dataset:   ${HUMOTO_DATASET_PATH}"
echo "[INFO] Save dir:  ${SAVE_DIR}"
echo "[INFO] N_epochs:  ${N_EPOCHS}"
echo "[INFO] Batch:     ${BATCH_SIZE}"

"${PYTHON}" -m eval.train_humoto_evaluator \
    --humoto_dataset_path "${HUMOTO_DATASET_PATH}" \
    --save_dir            "${SAVE_DIR}" \
    --exp_name            "${EXP_NAME}" \
    --seq_len             60 \
    --num_object_slots    2 \
    --batch_size          "${BATCH_SIZE}" \
    --n_epochs            "${N_EPOCHS}" \
    --lr                  1e-4 \
    --weight_decay        1e-4 \
    --hidden_dim          128 \
    --num_layers          4 \
    --nhead               4 \
    --dim_feedforward     256 \
    --projection_dim      64 \
    --shared_dim          128 \
    --dropout             0.3 \
    --temperature         0.07 \
    --noise_std           0.01 \
    --mm_loss_weight      1.0 \
    --normalize_features  \
    --save_interval       10 \
    --num_workers         4 \
    "$@"

echo "[DONE] Evaluator saved to ${SAVE_DIR}"
