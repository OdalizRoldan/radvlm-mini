#!/usr/bin/env bash
# GRPO from the SFT checkpoint. Usage: NUM_GPUS=4 bash scripts/run_grpo.sh [extra args for grpo.py]
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
NUM_GPUS=${NUM_GPUS:-$(nvidia-smi -L | wc -l)}

accelerate launch \
  --config_file configs/accelerate_fsdp.yaml \
  --num_processes "$NUM_GPUS" \
  src/train/grpo.py \
  --model checkpoints/sft \
  --run-name "grpo-${NUM_GPUS}gpu" \
  "$@" 2>&1 | tee "logs/grpo_$(date +%Y%m%d_%H%M).log"
