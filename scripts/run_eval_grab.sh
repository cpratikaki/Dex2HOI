#!/usr/bin/env bash
set -euo pipefail
# Evaluate a GRAB inference model.
#
# Steps:
#   1. Run inference N_SEEDS times (different random seeds) with no rendering.
#   2. Call eval_grab_metrics.py with all seed directories to compute
#      FID, diversity, multimodality, mmdist, pen_depth (optional), precision_accuracy.
#
# Optional env vars (all have released-checkpoint defaults):
#   MODEL_PATH       — path to the .pt checkpoint (default: checkpoints/grab/model.pt)
#   EVALUATOR_DIR    — path to trained evaluator  (default: checkpoints/grab_eval)
#   GRAB_DATASET_PATH
#   N_SEEDS          — number of inference seeds (default: 10)
#   COMPUTE_PEN      — set to "1" to enable penetration depth (slow)
#   OUT_BASE         — base dir for inference seed dirs (default: {model_dir}/eval)
#   OUT_JSON         — path for metrics output (default: {OUT_BASE}/metrics.json)
#                      Override to re-score existing seeds with a different evaluator
#                      without re-running inference, e.g.:
#                        EVALUATOR_DIR=outputs/grab_evaluator_body_obj \
#                        OUT_JSON=outputs/.../eval/metrics_body_obj.json \
#                        bash scripts/run_eval_grab.sh
#
# Usage:
#   bash scripts/run_eval_grab.sh
#   MODEL_PATH=checkpoints/grab/model.pt \
#   EVALUATOR_DIR=checkpoints/grab_eval \
#   bash scripts/run_eval_grab.sh

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

PYTHON="${CONDA_PREFIX}/bin/python"
MODEL_PATH="${MODEL_PATH:-checkpoints/grab/model.pt}"
EVALUATOR_DIR="${EVALUATOR_DIR:-checkpoints/grab_eval}"
GRAB_DATASET_PATH="${GRAB_DATASET_PATH:-data/datasets/GRAB/grab_extracted/grab}"


OUT_BASE="${OUT_BASE:-$(dirname "$MODEL_PATH")/eval}"
N_SEEDS="${N_SEEDS:-10}"
COMPUTE_PEN="${COMPUTE_PEN:-1}"
OUT_JSON="${OUT_JSON:-${OUT_BASE}/metrics.json}"

echo "[INFO] Model:        ${MODEL_PATH}"
echo "[INFO] Evaluator:    ${EVALUATOR_DIR}"
echo "[INFO] N_SEEDS:      ${N_SEEDS}"
echo "[INFO] Output base:  ${OUT_BASE}"

# ── Step 1: run inference N_SEEDS times ──────────────────────────────────────
INFER_DIRS=()
for i in $(seq 0 $((N_SEEDS - 1))); do
    SEED_DIR="${OUT_BASE}/seed_${i}"
    INFER_DIRS+=("$SEED_DIR")

    if [ -d "$SEED_DIR" ] && [ "$(ls -A "$SEED_DIR"/sample_*.pt 2>/dev/null | wc -l)" -gt 0 ]; then
        echo "[INFO] Seed ${i}: found existing results in ${SEED_DIR}, skipping inference."
        continue
    fi

    echo "[INFO] Seed ${i}: running inference → ${SEED_DIR}"
    "${PYTHON}" -m model.hoi.grab_inference \
        model_path="$MODEL_PATH" \
        out_dir="$SEED_DIR" \
        grab_dataset_path="$GRAB_DATASET_PATH" \
        n_ar_rounds=1 \
        seed="${i}"
done

# ── Step 2: compute metrics ───────────────────────────────────────────────────
INFER_DIRS_STR="${INFER_DIRS[*]}"

PEN_FLAG=""
[ "${COMPUTE_PEN}" = "1" ] && PEN_FLAG="--compute_pen"

# context_len: prefix frames to skip when embedding generated sequences.
# Set this to the model's context_len (read from args.json) so only the
# predicted portion is embedded.  Defaults to 0 (embed whole sequence).
CONTEXT_LEN="${CONTEXT_LEN:-0}"

echo "[INFO] Computing metrics across ${N_SEEDS} seeds …"
"${PYTHON}" -m eval.eval_grab_metrics \
    --evaluator_dir     "${EVALUATOR_DIR}" \
    --infer_dirs        ${INFER_DIRS_STR} \
    --grab_dataset_path "${GRAB_DATASET_PATH}" \
    --out_path          "${OUT_JSON}" \
    --seq_len           60 \
    --context_len       "${CONTEXT_LEN}" \
    ${PEN_FLAG}

echo "[DONE] Results: ${OUT_JSON}"
