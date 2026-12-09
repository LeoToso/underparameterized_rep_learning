#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
unset PYTHONHOME PYTHONPATH
export REP_STORAGE="${REP_STORAGE:-/mnt/t7shield/dz2478/rep-learning}"
export TMPDIR=/tmp
export MPLCONFIGDIR="$REP_STORAGE/matplotlib-cache"
mkdir -p "$MPLCONFIGDIR"
rep_python="${REP_PYTHON:-$HOME/miniconda3/envs/fedrep/bin/python}"
"$rep_python" -u train_first_client.py \
  --suite "$REP_STORAGE/all-model-training" \
  --cache "$REP_STORAGE/all-model-cache" \
  --device cuda --resume "$@" \
  2>&1 | tee -a "$REP_STORAGE/first-client-training.log"
