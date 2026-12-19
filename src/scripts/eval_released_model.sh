#!/usr/bin/env bash
# Decode and evaluate a released TAC-4DGS model (bitstream only, no checkpoint needed).
#
# Usage:  bash scripts/eval_released_model.sh <model_dir> <dataset_scene_dir> [--save_img]
#   e.g.  bash scripts/eval_released_model.sh hf/models/n3v/coffee_martini/lev1 /data/n3v/coffee_martini
# <model_dir> must contain bitstream/ and cfg_args (as in the Hugging Face repository).
# validation.py writes mean_metrics.json / all_metrics.json into <model_dir>; work on a copy
# if you want to keep the released files untouched.
set -euo pipefail
MODEL=${1:?model dir}; SCENE_DIR=${2:?dataset scene dir}; shift 2
python validation.py --model_path "$MODEL" --source_path "$SCENE_DIR" \
    --iteration 40000 --skip_train --static_or_dynamic both "$@"
python tools/bitstream_size.py "$MODEL/bitstream"
