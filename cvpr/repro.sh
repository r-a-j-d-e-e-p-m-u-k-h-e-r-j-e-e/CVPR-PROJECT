#!/usr/bin/env bash
# Reproducibility script for EC-TSS experiments.
set -euo pipefail

DATASET=${1:-datasets/cvpr-matte-video}
MODEL=${2:-models/modnet.onnx}
OUTPUT_DIR=${3:-results}

export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}."

mkdir -p "${OUTPUT_DIR}"

python scripts/evaluate_video.py "${DATASET}" "${MODEL}" \
  --backend modnet \
  --use-stabilizer \
  --results-csv "${OUTPUT_DIR}/video_metrics.csv"

python scripts/ablate.py "${DATASET}" "${MODEL}" \
  --backend modnet \
  --results-csv "${OUTPUT_DIR}/ablations.csv"
