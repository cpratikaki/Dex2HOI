#!/usr/bin/env bash
set -euo pipefail
# Train the GRAB motion evaluator (transformer classifier).
#
# Its penultimate activations are used for FID / diversity / multimodality /
# mmdist in run_eval_grab.sh.
#
# Usage:
#   bash scripts/run_train_grab_evaluator.sh
#   SAVE_DIR=outputs/grab_evaluator_body_obj bash scripts/run_train_grab_evaluator.sh --data_rep body_obj
#   SAVE_DIR=/custom/path bash scripts/run_train_grab_evaluator.sh

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

PYTHON="${CONDA_PREFIX}/bin/python"
GRAB_DATASET_PATH="${GRAB_DATASET_PATH:-data/datasets/GRAB/grab_extracted/grab}"
SAVE_DIR="${SAVE_DIR:-${REPO_ROOT}/outputs/grab_evaluator}"

"${PYTHON}" -m eval.train_grab_evaluator \
    --grab_dataset_path "${GRAB_DATASET_PATH}" \
    --save_dir          "${SAVE_DIR}" \
    --seq_len           60 \
    --batch_size        32 \
    --n_epochs          200 \
    --lr                1e-4 \
    --weight_decay      1e-4 \
    --hidden_dim        256 \
    --num_layers        4 \
    --nhead             4 \
    --dropout           0.1 \
    --data_rep          loc \
    --save_interval     10 \
    "$@"

echo "[DONE] Evaluator saved to ${SAVE_DIR}"
