#!/usr/bin/env bash
# Run once on a rented Linux GPU machine (RunPod, Lambda, vast.ai, AWS).
# Set a spending limit in the provider before starting.
set -euo pipefail
cd "$(dirname "$0")/.."

nvidia-smi
# Triton (used by the training loss kernels) compiles a small C helper at runtime:
# it needs a C compiler and the Python headers.
PYINC=$(python -c "import sysconfig; print(sysconfig.get_paths()['include'])")
if ! command -v gcc >/dev/null || [ ! -f "$PYINC/Python.h" ]; then
  # A mirror mid sync can fail `apt-get update`; the cached index usually still installs.
  apt-get update -qq || echo "apt-get update failed, trying with the cached index"
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc libc6-dev "python$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')-dev"
fi
python -m pip install --upgrade pip
pip install -r requirements.txt
# FlashAttention 2: compiling flash-attn fails when no wheel matches torch/CUDA.
# With `kernels`, transformers loads a prebuilt kernel from the Hub
# (kernels-community/flash-attn2) when attn_implementation="flash_attention_2".
pip install "kernels>=0.18.2,<0.19" tensorboard

mkdir -p logs checkpoints results
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())"

echo "Next: log in to Hugging Face and W&B yourself (hf auth login, wandb login), then:"
echo "  python src/data/prepare_data.py"
echo "  python src/train/sft.py --max-samples 50 --epochs 1 --report-to none --gradient-checkpointing   # smoke test"
echo "  bash scripts/run_sft.sh"
