#!/usr/bin/env bash
set -euo pipefail
# Evaluate a HUMOTO two-object model.
#
# Steps:
#   1. Run inference N_SEEDS times (different random seeds) saving per-sample .pt files.
#   2. Call eval_humoto_metrics.py with all seed directories to compute
#      FID, diversity, multimodality, mmdist, and precision_accuracy.
#
# Optional env vars (all have released-checkpoint defaults):
#   MODEL_PATH           — path to the .pt checkpoint  (default: checkpoints/humoto/model.pt)
#   EVALUATOR_DIR        — path to trained evaluator   (default: checkpoints/humoto_eval)
#   HUMOTO_DATASET_DIR   — HUMOTO test split directory
#   HUMOTO_OBJECT_DIR    — HUMOTO object model directory
#   N_SEEDS              — number of inference seeds (default: 5)
#   OUT_BASE             — base dir for inference seed dirs (default: {model_dir}/eval)
#   OUT_JSON             — path for metrics output (default: {OUT_BASE}/metrics.json)
#   CONTEXT_LEN          — prefix frames to skip when embedding generated sequences (default: 10)
#
# Usage:
#   bash scripts/run_eval_humoto.sh
#   MODEL_PATH=checkpoints/humoto/model.pt \
#   EVALUATOR_DIR=checkpoints/humoto_eval \
#   bash scripts/run_eval_humoto.sh

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

PYTHON="${CONDA_PREFIX}/bin/python"

MODEL_PATH="${MODEL_PATH:-checkpoints/humoto/model.pt}"
EVALUATOR_DIR="${EVALUATOR_DIR:-outputs/humoto_evaluator}"
TRAIN_RUN_DIR="${TRAIN_RUN_DIR:-$(dirname "$MODEL_PATH")}"

HUMOTO_DATASET_DIR="${HUMOTO_DATASET_DIR:-data/datasets/HUMOTO}"
HUMOTO_SEQ_PATHS_FILE="${HUMOTO_SEQ_PATHS_FILE:-${HUMOTO_DATASET_DIR}/test.txt}"
HUMOTO_OBJECT_DIR="${HUMOTO_OBJECT_DIR:-${REPO_ROOT}/humoto_objects_0805}"
OBJECT_MODEL_PATH="${OBJECT_MODEL_PATH:-$HUMOTO_OBJECT_DIR}"

OUT_BASE="${OUT_BASE:-${TRAIN_RUN_DIR}/eval}"
N_SEEDS="${N_SEEDS:-5}"
CONTEXT_LEN="${CONTEXT_LEN:-10}"
COMPUTE_PEN="${COMPUTE_PEN:-0}"
OUT_JSON="${OUT_JSON:-${OUT_BASE}/metrics.json}"

export HUMOTO_DATASET_DIR HUMOTO_OBJECT_DIR OBJECT_MODEL_PATH

echo "[INFO] Model:            ${MODEL_PATH}"
echo "[INFO] Train run dir:    ${TRAIN_RUN_DIR}"
echo "[INFO] Evaluator:        ${EVALUATOR_DIR}"
echo "[INFO] N_SEEDS:          ${N_SEEDS}"
echo "[INFO] CONTEXT_LEN:      ${CONTEXT_LEN}"
echo "[INFO] COMPUTE_PEN:      ${COMPUTE_PEN}"
echo "[INFO] Output base:      ${OUT_BASE}"

# ── Step 1: run inference N_SEEDS times ───────────────────────────────────────
INFER_DIRS=()
for i in $(seq 0 $((N_SEEDS - 1))); do
    SEED_DIR="${OUT_BASE}/seed_${i}"
    INFER_DIRS+=("$SEED_DIR")

    if [ -d "$SEED_DIR" ] && [ "$(ls -A "$SEED_DIR"/sample_*.pt 2>/dev/null | wc -l)" -gt 0 ]; then
        echo "[INFO] Seed ${i}: found existing results in ${SEED_DIR}, skipping inference."
        continue
    fi

    echo "[INFO] Seed ${i}: running inference → ${SEED_DIR}"
    "${PYTHON}" -m model.hoi.humoto_inference \
        model_path="$MODEL_PATH" \
        train_run_dir="$TRAIN_RUN_DIR" \
        humoto_seq_paths_file="${HUMOTO_SEQ_PATHS_FILE}" \
        object_model_path="$OBJECT_MODEL_PATH" \
        out_dir="$SEED_DIR" \
        context_len="${CONTEXT_LEN}" \
        limit_batches=100 \
        seed="${i}" \
        save_fbx=false \
        save_humoto_sequence=false
done

# ── Step 2: compute metrics ────────────────────────────────────────────────────
INFER_DIRS_STR="${INFER_DIRS[*]}"

PEN_FLAG=""
[ "${COMPUTE_PEN}" = "1" ] && PEN_FLAG="--compute_pen --object_model_path ${HUMOTO_OBJECT_DIR}"

echo "[INFO] Computing metrics across ${N_SEEDS} seeds …"
"${PYTHON}" -m eval.eval_humoto_metrics \
    --evaluator_dir       "${EVALUATOR_DIR}" \
    --infer_dirs          ${INFER_DIRS_STR} \
    --humoto_dataset_path "${HUMOTO_DATASET_DIR}" \
    --out_path            "${OUT_JSON}" \
    --seq_len             60 \
    --context_len         "${CONTEXT_LEN}" \
    ${PEN_FLAG}

echo "[DONE] Results: ${OUT_JSON}"
