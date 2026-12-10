#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

SIF="<PATH_TO_CONTAINER_IMAGE>"
BIND="<HOST_DIRECTORY_TO_BIND>"
INPUT_DIR="<PATH_TO_INPUT_DIRECTORY>"
INPUT_PATTERN="<INPUT_FILE_GLOB>"
OUTPUT_MASK_PREFIX="mask_"

for input in "$INPUT_DIR"/$INPUT_PATTERN; do
  output="$(dirname "$input")/${OUTPUT_MASK_PREFIX}$(basename "$input")"

  apptainer run --nv --bind "$BIND:$BIND" \
    --app infer "$SIF" \
    --input-wsi "$input" \
    --output-mask "$output" \
    --channels 0 \
    --tissue-close-radius 50 \
    --min-distance 100 \
    --sigma 10
done
