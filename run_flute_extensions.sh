#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export REP_STORAGE="${REP_STORAGE:-/mnt/t7shield/dz2478/rep-learning}"
export TMPDIR=/tmp
export MPLCONFIGDIR="$REP_STORAGE/matplotlib-cache"
mkdir -p "$MPLCONFIGDIR"
unset PYTHONHOME PYTHONPATH
PYTHON="${REP_PYTHON:-/home/dz2478/miniconda3/envs/fedrep/bin/python}"
SUITE="${REP_SUITE:-$REP_STORAGE/all-model-training}"
OUTPUT="${REP_EXTENSION_OUTPUT:-$REP_STORAGE/flute-experiments}"
stage="${1:-pilot}"
if [ "$#" -gt 0 ]; then shift; fi
case "$stage" in
  example1)
    if [ -f "$OUTPUT/example1/complete.json" ]; then
      "$PYTHON" run_flute_example1.py --output "$OUTPUT/example1" --plot-only "$@"
    else
      "$PYTHON" run_flute_example1.py --output "$OUTPUT/example1" "$@"
    fi
    ;;
  pilot)
    "$PYTHON" run_encoder_extensions.py --suite "$SUITE" --output "$OUTPUT/pilot" \
      --device cuda --cache "$REP_STORAGE/all-model-cache" --encoders dinov2 \
      --datasets femnist --dimensions 32 64 --seeds 0 --rounds 50 \
      --methods flute-linear flute-general deep-linear-mse nonlinear-mse "$@"
    ;;
  encoders)
    "$PYTHON" run_encoder_extensions.py --suite "$SUITE" --output "$OUTPUT/encoders" \
      --device cuda --cache "$REP_STORAGE/all-model-cache" \
      --methods flute-linear flute-general "$@"
    ;;
  nonlinear)
    "$PYTHON" run_encoder_extensions.py --suite "$SUITE" --output "$OUTPUT/nonlinear-femnist" \
      --device cuda --cache "$REP_STORAGE/all-model-cache" --datasets femnist \
      --methods deep-linear-mse nonlinear-mse "$@"
    ;;
  *) echo "Usage: bash run_flute_extensions.sh {example1|pilot|encoders|nonlinear} [Python options]" >&2; exit 2 ;;
esac
