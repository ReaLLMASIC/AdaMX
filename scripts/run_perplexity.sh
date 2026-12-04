#!/bin/bash
# Usage: bash scripts/run_perplexity.sh <model> <block size> [--quantize-kv]
python -m adamx.entry --model "$1" --block-size "$2" --task perplexity "${@:3}"
