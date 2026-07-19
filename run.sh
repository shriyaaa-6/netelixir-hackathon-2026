#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${1:-./data}"
MODEL_PATH="${2:-./pickle/model.pkl}"
OUTPUT_PATH="${3:-./output/predictions.csv}"


python predict.py \
    "$DATA_DIR" \
    "$MODEL_PATH" \
    "$OUTPUT_PATH"