"""Upload the saved training curves and test metrics to Weights & Biases.

The GPU runs logged to TensorBoard, so this replays what the repo keeps
(results/*/curves.json and results/*/metrics_*_test.json) into one W&B run per model.
Log in first in your own terminal: `wandb login`.

  python scripts/log_to_wandb.py --project radvlm-mini
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = {
    "base": {"model": "Qwen/Qwen2.5-VL-3B-Instruct", "training": "none"},
    "blind": {"model": "none", "training": "most frequent train answer per question, no image"},
    "sft": {"model": "Qwen/Qwen2.5-VL-3B-Instruct", "training": "full SFT", "epochs": 2, "lr": 1e-5,
            "effective_batch": 32, "gpus": "2x H100", "fsdp": "full_shard", "precision": "bf16",
            "activation_checkpointing": True, "attention": "flash_attention_2"},
    "grpo": {"model": "checkpoints/sft", "training": "GRPO on closed VQA", "epochs": 1, "lr": 1e-6,
             "num_generations": 8, "beta": 0.0, "gpus": "2x H100", "fsdp": "full_shard"},
}


def flat_metrics(path: Path, prefix: str) -> dict:
    out = {}
    for group, vals in json.loads(path.read_text()).items():
        if group.startswith("_"):
            continue
        for k, v in vals.items():
            if isinstance(v, (int, float)):
                out[f"{prefix}/{group}/{k}"] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="radvlm-mini")
    ap.add_argument("--entity", help="W&B user or team; default is your login")
    args = ap.parse_args()

    import wandb

    for tag, config in CONFIGS.items():
        run = wandb.init(project=args.project, entity=args.entity, name=tag, config=config,
                         job_type="train" if tag in ("sft", "grpo") else "eval", reinit="finish_previous")
        run.define_metric("epoch")
        run.define_metric("train/*", step_metric="epoch")
        run.define_metric("eval/*", step_metric="epoch")

        curves = ROOT / "results" / tag / "curves.json"
        if curves.exists():
            data = json.loads(curves.read_text())
            points = [("train", p) for p in data.get("train", [])] + [("eval", p) for p in data.get("eval", [])]
            for split, p in sorted(points, key=lambda sp: sp[1]["epoch"]):
                run.log({"epoch": p["epoch"], **{f"{split}/{k}": v for k, v in p.items() if k != "epoch"}})

        summary = {}
        for task in ("vqa", "report"):
            m = ROOT / "results" / tag / f"metrics_{task}_test.json"
            if m.exists():
                summary.update(flat_metrics(m, f"test_{task}"))
        path, url = run.path, run.url
        run.finish()
        # Summary values set inside the run did not reach the server (wandb 0.31 on
        # CoreWeave); writing them through the public API after the run does.
        wandb.Api().run(path).summary.update(summary)
        print(tag, url)


if __name__ == "__main__":
    main()
