#!/usr/bin/env bash
# Run once on a rented Linux GPU machine (RunPod, Lambda, vast.ai, AWS).
# Set a spending limit in the provider before starting.
set -euo pipefail
cd "$(dirname "$0")/.."

nvidia-smi
python -m pip install --upgrade pip
pip install -r requirements.txt
# FlashAttention 2 compiles against the installed torch; can take a while.
pip install flash-attn --no-build-isolation || echo "flash-attn failed: use --attn sdpa and note it in docs/bitacora.md"

mkdir -p logs checkpoints results
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())"

echo "Next: log in to Hugging Face and W&B yourself (hf auth login, wandb login), then:"
echo "  python src/data/prepare_data.py"
echo "  python src/train/sft.py --max-samples 50 --epochs 1 --report-to none --gradient-checkpointing   # smoke test"
echo "  bash scripts/run_sft.sh"
