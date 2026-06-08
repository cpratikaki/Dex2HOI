#!/usr/bin/env bash
set -euo pipefail
# Dex2HOI GRAB inference — run from repo root: bash scripts/run_infer_grab.sh
#
# Overrides (all optional):
#   MODEL_PATH  — path to checkpoint (.pt)
#   OUT_DIR     — output directory  (default: checkpoints/grab/inference)
#   RENDER=1    — render with Blender after inference
#   STICK=1     — stick-figure render (no SMPL mesh, faster)

PYTHON="${CONDA_PREFIX}/bin/python"
BLENDER="${BLENDER:-blender}"

MODEL_PATH="${MODEL_PATH:-checkpoints/grab/model.pt}"
OUT_DIR="${OUT_DIR:-checkpoints/grab/grabresults}"

# ── Inference ─────────────────────────────────────────────────────────────────
"${PYTHON}" -m model.hoi.grab_inference \
    model_path="$MODEL_PATH" \
    out_dir="$OUT_DIR"

# ── Optional Blender rendering ────────────────────────────────────────────────
if [ "${RENDER:-0}" = "1" ]; then
    [ "${STICK:-0}" = "1" ] && RENDER_OUT="${OUT_DIR}/renders_stick" && STICK_FLAG="--stick_figure" \
                             || RENDER_OUT="${OUT_DIR}/renders"       && STICK_FLAG=""
    mkdir -p "$RENDER_OUT"

    echo "[INFO] Rendering → ${RENDER_OUT}"
    for pt_file in "${OUT_DIR}"/sample_*.pt; do
        [ -f "$pt_file" ] || continue
        "${BLENDER}" --background --python scripts/render_humanmesh.py -- \
            --mode grab --pt_path "$pt_file" --out_dir "$RENDER_OUT" \
            --resolution 1280 --fps 30 \
            --skip_existing $STICK_FLAG   --skip_pngs
    done
    echo "[DONE] Renders → ${RENDER_OUT}"
fi
