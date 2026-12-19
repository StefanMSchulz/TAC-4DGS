#!/usr/bin/env bash
# Stage 1 (30k iterations, no rate-distortion optimisation). This stage is unchanged from
# RD4DGS. To reproduce the paper exactly, use the released pretrained checkpoints instead.
#
# Usage:  bash scripts/pretrain.sh n3v <scene>
# Env:    DATA_ROOT (required), OUT_ROOT (default: pretrained/<dataset>), GPU (default 0)
set -euo pipefail
DS=${1:?dataset: n3v}; SCENE=${2:?scene}
: "${DATA_ROOT:?set DATA_ROOT}"
OUT_ROOT=${OUT_ROOT:-pretrained/${DS}}
GPU=${GPU:-0}
case "$DS" in
  n3v)         CFG=configs/N3V/n3v_rdo_pretrain.json ;;
  *) echo "unknown dataset $DS (this release covers N3V only)"; exit 1 ;;
esac
CUDA_VISIBLE_DEVICES=$GPU python train.py \
    --configpath "$CFG" \
    --model_path "${OUT_ROOT}/${SCENE}" \
    --source_path "${DATA_ROOT}/${SCENE}" \
    --no_rdo
