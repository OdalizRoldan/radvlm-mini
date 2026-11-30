#!/usr/bin/env bash
# Full SFT with FSDP. Usage: NUM_GPUS=4 bash scripts/run_sft.sh [extra args for sft.py]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
NUM_GPUS=${NUM_GPUS:-$(nvidia-smi -L | wc -l)}

accelerate launch \
  --config_file configs/accelerate_fsdp.yaml \
  --num_processes "$NUM_GPUS" \
  src/train/sft.py \
  --model Qwen/Qwen2.5-VL-3B-Instruct \
  --run-name "sft-qwen2.5vl3b-${NUM_GPUS}gpu" \
  "$@" 2>&1 | tee "logs/sft_$(date +%Y%m%d_%H%M).log"
