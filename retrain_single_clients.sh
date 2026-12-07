#!/usr/bin/env bash
# Correct single-client baselines: one model per original client, not pooled data.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
unset PYTHONHOME PYTHONPATH
export REP_STORAGE="${REP_STORAGE:-/mnt/t7shield/dz2478/rep-learning}"
export TMPDIR=/tmp
export MPLCONFIGDIR="$REP_STORAGE/matplotlib-cache"
mkdir -p "$MPLCONFIGDIR"
rep_python="${REP_PYTHON:-$HOME/miniconda3/envs/fedrep/bin/python}"
if [[ ! -x "$rep_python" ]]; then
  echo "Python not found: $rep_python. Set REP_PYTHON to your Python 3.11 environment." >&2
  exit 1
fi
"$rep_python" -u run_single_client_baselines.py \
  --suite "$REP_STORAGE/all-model-training" \
  --device cuda \
  --client-batch-size 16 \
  --cache "$REP_STORAGE/all-model-cache" \
  "$@" \
  2>&1 | tee -a "$REP_STORAGE/single-client-training.log"
