#!/usr/bin/env bash
# Server entry point; reuse completed federated runs and train pooled controls.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

unset PYTHONHOME PYTHONPATH
export REP_STORAGE="${REP_STORAGE:-/mnt/t7shield/dz2478/rep-learning}"
export TMPDIR=/tmp
export TORCH_HOME="$REP_STORAGE/torch-cache"
export MPLCONFIGDIR="$REP_STORAGE/matplotlib-cache"
mkdir -p "$TORCH_HOME" "$MPLCONFIGDIR"
rep_python="${REP_PYTHON:-$HOME/miniconda3/envs/fedrep/bin/python}"
if [[ ! -x "$rep_python" ]]; then
  echo "Python not found: $rep_python. Set REP_PYTHON to the working environment's Python." >&2
  exit 1
fi

"$rep_python" -u run_all_models.py \
  --public-results embedding-runs/public \
  --dinov3-results "$REP_STORAGE/dinov3-results" \
  --target-results "$REP_STORAGE/target-vit-results-v2" \
  --dinov3-repo external/dinov3 \
  --dinov3-checkpoint checkpoints/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
  --output "$REP_STORAGE/all-model-comparison" \
  --cache "$REP_STORAGE/all-model-cache" \
  --device cuda --workers 0 \
  --data-fraction 0.50 --epochs 100 --rounds 500 \
  --init-seeds 0 1 2 --timing-rounds 10 --timing-warmup 2 \
  --resume "$@" \
  2>&1 | tee -a "$REP_STORAGE/all-model-comparison.log"
