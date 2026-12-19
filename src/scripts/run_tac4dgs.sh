#!/usr/bin/env bash
# RD fine-tuning (stage 2) of TAC-4DGS for one scene and one rate level, then evaluation.
#
# Usage:  bash scripts/run_tac4dgs.sh n3v <scene> <level>
# Env:    DATA_ROOT      dataset root (<root>/<scene>)
#         PRETRAIN_ROOT  folder with <scene>/chkpnt30000.pth   (default: pretrained/<dataset>)
#         OUT_ROOT       output folder                          (default: output/<dataset>)
#         GPU            CUDA device index                      (default: 0)
#
# The paper used levels 1, 2, 4, 6 on all six N3V scenes. The resolution is set in the
# config (2 = half resolution). Technicolor will be added in a later release.
set -euo pipefail
DS=${1:?dataset: n3v}; SCENE=${2:?scene}; LEV=${3:?level 1-6}
: "${DATA_ROOT:?set DATA_ROOT}"
PRETRAIN_ROOT=${PRETRAIN_ROOT:-pretrained/${DS}}
OUT_ROOT=${OUT_ROOT:-output/${DS}}
GPU=${GPU:-0}

case "$DS" in
  n3v)         CFG=configs/N3V/n3v_rdo_wv_lev${LEV}.json ;;
  *) echo "unknown dataset $DS (this release covers N3V only)"; exit 1 ;;
esac
OUT=${OUT_ROOT}/${SCENE}/lev${LEV}

CUDA_VISIBLE_DEVICES=$GPU python train.py \
    --configpath "$CFG" \
    --model_path "$OUT" \
    --source_path "${DATA_ROOT}/${SCENE}" \
    --start_checkpoint "${PRETRAIN_ROOT}/${SCENE}/chkpnt30000.pth"

# Evaluation decodes the model from ${OUT}/bitstream (not from the checkpoint).
CUDA_VISIBLE_DEVICES=$GPU python validation.py \
    --model_path "$OUT" \
    --source_path "${DATA_ROOT}/${SCENE}" \
    --iteration 40000 --skip_train --static_or_dynamic both

python tools/bitstream_size.py "$OUT/bitstream"
