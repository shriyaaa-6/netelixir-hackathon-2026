#!/usr/bin/env bash
set -euo pipefail

# Positional args with local-run defaults
DATA_DIR="${1:-./data}"
MODEL_PATH="${2:-./pickle/model.pkl}"
OUTPUT_PATH="${3:-./output/predictions.csv}"

mkdir -p "$(dirname "$OUTPUT_PATH")"

# Feature generation + prediction in one invocation
python -m src.predict \
    --data-dir "$DATA_DIR" \
    --model "$MODEL_PATH" \
    --output "$OUTPUT_PATH"

echo "Done. Predictions written to $OUTPUT_PATH"