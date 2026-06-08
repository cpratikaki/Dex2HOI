#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

PYTHON="${CONDA_PREFIX}/bin/python"
BLENDER="${BLENDER:-blender}"

# ── Model / dataset paths ─────────────────────────────────────────────────────
MODEL_PATH="${MODEL_PATH:-checkpoints/humoto/model.pt}"
TRAIN_RUN_DIR="${TRAIN_RUN_DIR:-checkpoints/humoto}"
OUT_DIR="${OUT_DIR:-checkpoints/humoto/NEWSPLIT2}"

HUMOTO_SEQ_PATHS_FILE="${HUMOTO_SEQ_PATHS_FILE:-data/datasets/HUMOTO/test.txt}"
HUMOTO_OBJECT_DIR="${HUMOTO_OBJECT_DIR:-${REPO_ROOT}/humoto_objects_0805}"

# ── Inference ─────────────────────────────────────────────────────────────────
"${PYTHON}" -m model.hoi.humoto_inference \
    model_path="$MODEL_PATH" \
    train_run_dir="$TRAIN_RUN_DIR" \
    object_model_path="$HUMOTO_OBJECT_DIR" \
    humoto_seq_paths_file="$HUMOTO_SEQ_PATHS_FILE" \
    out_dir="$OUT_DIR"

# ── Optional Blender rendering ────────────────────────────────────────────────
if [ "${RENDER:-0}" = "1" ]; then
    RENDER_OUT_DIR="${OUT_DIR}/renders_humanmesh"
    mkdir -p "$RENDER_OUT_DIR"

    echo "[INFO] Rendering .fbx files in ${OUT_DIR} → ${RENDER_OUT_DIR}"
    for fbx_file in "${OUT_DIR}"/sample_*.fbx; do
        [ -f "$fbx_file" ] || continue
        "${BLENDER}" --background \
            --python "${REPO_ROOT}/scripts/render_humanmesh.py" -- \
            --mode humoto --fbx_path "$fbx_file" --out_dir "$RENDER_OUT_DIR" --resolution 1280 --fps 30 --skip_existing --skip_pngs
    done
    echo "[DONE] Renders in ${RENDER_OUT_DIR}"
fi
