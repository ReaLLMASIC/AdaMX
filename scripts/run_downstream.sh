#!/bin/bash
# Usage: bash scripts/run_downstream.sh <model> <block size> [--quantize-kv]
python -m adamx.entry --model "$1" --block-size "$2" --task commonsense "${@:3}"
python -m adamx.entry --model "$1" --block-size "$2" --task mmlu "${@:3}"
