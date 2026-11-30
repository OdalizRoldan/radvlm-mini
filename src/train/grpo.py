"""GRPO post training on closed VQA questions, starting from the SFT checkpoint.

  bash scripts/run_grpo.sh

Constraint: (per device batch size x number of GPUs) should be divisible by
--num-generations, otherwise TRL raises an error when building groups.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR, ROOT, image_path, read_jsonl, user_message  # noqa: E402
from eval.evaluate import image_budget  # noqa: E402
from train.rewards import REWARDS  # noqa: E402


def build_dataset(path: Path, data_dir: Path, max_samples: int | None):
    from datasets import Dataset, Image

    rows = [r for r in read_jsonl(path) if r["answer_type"] == "closed"]
    if max_samples:
        rows = rows[:max_samples]
    ds = Dataset.from_list([{
        "prompt": user_message(r),
        "image": image_path(r, data_dir),
        "answer": r["answer"],
    } for r in rows])
    return ds.cast_column("image", Image())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "checkpoints" / "sft"))
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints" / "grpo")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--batch-size", type=int, default=4, help="per device")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-samples", type=int)
    ap.add_argument("--beta", type=float, default=0.0, help="KL coefficient; 0 skips the reference model")
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--max-pixels", type=int, default=512 * 28 * 28, help="visual token budget per image (Qwen)")
    ap.add_argument("--report-to", default="wandb")
    ap.add_argument("--run-name", default="grpo")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    train = build_dataset(args.data_dir / "vqa_train.jsonl", args.data_dir, args.max_samples)
    processor = AutoProcessor.from_pretrained(args.model, **image_budget(args.model, args.max_pixels))
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation=args.attn
    )

    config = GRPOConfig(
        output_dir=str(args.output_dir),
        run_name=args.run_name,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=16,
        max_prompt_length=None,  # do not truncate image tokens
        temperature=1.0,
        beta=args.beta,
        bf16=True,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=1,
        report_to=args.report_to,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=REWARDS,
        args=config,
        train_dataset=train,
        processing_class=processor,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    processor.save_pretrained(str(args.output_dir))


if __name__ == "__main__":
    main()
