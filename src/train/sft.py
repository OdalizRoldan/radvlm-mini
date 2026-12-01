"""Full supervised fine tuning (no LoRA) of a VLM on VQA + reports with TRL.

Launch through accelerate so FSDP shards the model across GPUs:
  bash scripts/run_sft.sh

Single GPU smoke test:
  python src/train/sft.py --max-samples 50 --epochs 1 --report-to none --gradient-checkpointing

Notes
  * Activation checkpointing: with FSDP it is enabled in configs/accelerate_fsdp.yaml
    (fsdp_activation_checkpointing). Without FSDP pass --gradient-checkpointing.
  * Mixed precision: bf16 weights and autocast.
  * Loss is computed only on the assistant answer (prompt/completion format).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR, ROOT, image_path, read_jsonl, user_message  # noqa: E402
from eval.evaluate import image_budget  # noqa: E402


def build_dataset(files: list[Path], data_dir: Path, max_samples: int | None):
    from datasets import Dataset, Image, Sequence

    rows = []
    for f in files:
        if f.exists():
            rows += read_jsonl(f)
    if max_samples:
        rows = rows[:max_samples]
    records = [{
        "prompt": user_message(r),
        "completion": [{"role": "assistant", "content": [{"type": "text", "text": r["answer"]}]}],
        "images": [image_path(r, data_dir)],
    } for r in rows]
    ds = Dataset.from_list(records)
    return ds.cast_column("images", Sequence(Image()))  # decoded lazily, keeps RAM low


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints" / "sft")
    ap.add_argument("--tasks", nargs="+", default=["vqa", "report"])
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=4, help="per device")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-samples", type=int)
    ap.add_argument("--attn", default="flash_attention_2", help="flash_attention_2 or sdpa")
    ap.add_argument("--max-pixels", type=int, default=512 * 28 * 28, help="visual token budget per image (Qwen)")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--freeze-vision", action="store_true", help="train only the language side")
    ap.add_argument("--report-to", default="wandb")
    ap.add_argument("--run-name", default="sft")
    ap.add_argument("--save-strategy", default="no",
                    help="'no' saves only the final model; 'epoch' also writes optimizer state (tens of GB)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import SFTConfig, SFTTrainer

    train = build_dataset([args.data_dir / f"{t}_train.jsonl" for t in args.tasks], args.data_dir, args.max_samples)
    val = build_dataset([args.data_dir / f"{t}_val.jsonl" for t in args.tasks], args.data_dir,
                        min(args.max_samples or 500, 500))

    processor = AutoProcessor.from_pretrained(args.model, **image_budget(args.model, args.max_pixels))
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation=args.attn
    )
    if args.freeze_vision:
        for name, p in model.named_parameters():
            if "visual" in name or "vision" in name:
                p.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params: {trainable / 1e9:.2f}B")

    config = SFTConfig(
        output_dir=str(args.output_dir),
        run_name=args.run_name,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # transformers 5: a float below 1 is a ratio of total steps
        weight_decay=0.0,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=args.gradient_checkpointing,
        bf16=True,
        max_length=None,  # do not truncate image tokens
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy=args.save_strategy,
        save_only_model=True,
        save_total_limit=1,
        report_to=args.report_to,
    )
    trainer = SFTTrainer(model=model, args=config, train_dataset=train, eval_dataset=val, processing_class=processor)
    trainer.train()
    trainer.save_model(str(args.output_dir))
    processor.save_pretrained(str(args.output_dir))


if __name__ == "__main__":
    main()
